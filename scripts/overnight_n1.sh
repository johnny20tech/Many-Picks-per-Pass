#!/usr/bin/env bash
# Task N1 (12/04 overnight, reviewer follow-ups): every stage on the RTX 5080 workstation, one after another.
#   0 build: fps_cpu, fps_gpu, fps_gpu_gemm (-DFPS_GEMM -lcublas), register counts of the certified and the pre-fix
#     pruning kernels, the adversarial cluster data, the triad bandwidth test
#   1 gemm:   GEMM (FP32 / TF32) flush vs the exact pool: time, covering radius, first differing pick
#   2 e3cert: GPU prune and pool+prune re-timed with the certified (final) code, full S5 grid
#   3 c3:     adaptive K against fixed K = 64, 128, 256, 512, 1024 (C3 rerun with 128 added)
#   4 smallm: GPU base and pool at M = 64, 256; CPU base and pool at M = 256
#   5 adv:    adversarial clusters (every round certifies about one pick): GPU and CPU base vs pool
#   6 triad:  memory bandwidth of the i7-14700 (1 thread, 8 P-cores, all 20 cores)
#   7 check:  crosscheck.sh (M=1024) on the new source, then CPU vs every GPU method on real data at M = 16384
#   8 e4b:    CPU base, prune, pool re-timed with the certified (final) code (sweep_cpu.sh)
# Everything goes to results/N1; each GPU or CPU timing takes the bench lock. A failing stage does not stop the rest.
#
# Usage (in tmux): scripts/overnight_n1.sh [stages, default "0 1 2 3 4 5 6 7 8"]
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
STAGES=${1:-0 1 2 3 4 5 6 7 8}
N1=$root/results/N1
LOG=$N1/logs
mkdir -p "$LOG" /tmp/pp
LOCK=/tmp/pp/bench.lock
touch "$LOCK" 2>/dev/null || true
GPU=$root/code/gpu/fps_gpu
GEMM=$root/code/gpu/fps_gpu_gemm
CPU=$root/code/cpu/fps_cpu
ADV=$root/data-n1/clusters.bin
PCORES=0,2,4,6,8,10,12,14
status() { echo "$(date '+%F %T') $*" | tee -a "$N1/STATUS"; }
lk() { flock "$LOCK" "$@"; }

stage0() {
  git rev-parse HEAD; git status --short; nvidia-smi; lscpu | head -20
  make -B -s -C code/cpu fps_cpu || return 1
  make -B -s -C code/gpu || return 1
  nvcc -O3 -std=c++17 -allow-unsupported-compiler -DFPS_GEMM code/gpu/fps_gpu.cu -o "$GEMM" -lcublas || return 1
  # registers of the pruning flush kernels: final (certified) source and the last commit before the pruning fix
  nvcc -O3 -std=c++17 -allow-unsupported-compiler -arch=sm_90 -Xptxas -v code/gpu/fps_gpu.cu -o /tmp/pp/regs_final \
    >"$N1/regs-final.txt" 2>&1
  local old=/tmp/pp/old && rm -rf $old && mkdir -p $old/code/gpu
  git show 4d17379~1:code/gpu/fps_gpu.cu >$old/code/gpu/fps_gpu.cu
  git show 4d17379~1:code/prune_prefix.h >$old/code/prune_prefix.h 2>/dev/null || true
  nvcc -O3 -std=c++17 -allow-unsupported-compiler -arch=sm_90 -Xptxas -v $old/code/gpu/fps_gpu.cu -o /tmp/pp/regs_old \
    >"$N1/regs-prefix.txt" 2>&1
  grep -A1 'updS' "$N1/regs-final.txt" | grep -i 'registers' ; echo ---; grep -A1 'updS' "$N1/regs-prefix.txt" | grep -i 'registers'
  mkdir -p data-n1
  [ -s "$ADV" ] || { g++ -O2 -std=c++17 code/tools/gen_clusters.cpp -o /tmp/pp/gen_clusters && /tmp/pp/gen_clusters "$ADV" 4096 300 128 1e-6 1; } || return 1
  gcc -O3 -fopenmp -march=native code/tools/triad.c -o /tmp/pp/triad || return 1
}

stage1() {
  local out=$N1/gemm seqd=$N1/gemm/seq
  mkdir -p "$seqd"
  for m in 1024 4096 16384; do
    for bin in data/*.bin; do
      local name; name=$(basename "$bin" .bin)
      local csv=$out/$name.csv
      lk "$GPU" --data "$bin" --M $m --method base --reps 1 --seq-out "$seqd/$name-M$m-base.seq" --no-phases >/dev/null 2>&1
      for k in 256 1024; do
        echo "== $name M=$m K=$k"
        lk "$GPU" --data "$bin" --M $m --method pool --K $k --BT 32 --reps 5 --radius --csv "$csv" \
          --seq-out "$seqd/$name-M$m-K$k-exact.seq"
        for f in gemm tf32; do
          lk "$GEMM" --data "$bin" --M $m --method pool --K $k --flush $f --reps 5 --radius --csv "$csv" \
            --seq-out "$seqd/$name-M$m-K$k-$f.seq"
        done
        for f in exact gemm tf32; do
          local d; d=$(cmp "$seqd/$name-M$m-base.seq" "$seqd/$name-M$m-K$k-$f.seq" 2>/dev/null | sed -n 's/.*line \([0-9]*\).*/\1/p')
          echo "firstdiff $name M=$m K=$k $f: ${d:-none}"
        done
      done
    done
  done
}

stage2() { METHODS="prune pool+prune" OUT=$N1/e3cert BATCH_OUT=/tmp/pp/n1batch scripts/sweep_gpu.sh; }
stage3() { OUT=$N1/c3 KS="64 128 256 512 1024" scripts/bench_c3.sh; }

stage4() {
  MS="64 256" METHODS="base pool" KS="64 256" OUT=$N1/smallm BATCH_OUT=$N1/smallm/batch scripts/sweep_gpu.sh || return 1
  for bin in data/*.bin; do
    local name; name=$(basename "$bin" .bin)
    OMP_NUM_THREADS=8 lk taskset -c $PCORES "$CPU" --data "$bin" --M 256 --methods base,pool --K 64,256 --reps 3 \
      --warmup 1 --device i7-14700-P --check --csv "$N1/smallm/cpu-$name.csv"
  done
}

stage5() {
  local d=/tmp/pp/advdata && mkdir -p $d && ln -sf "$ADV" $d/clusters.bin
  DATA_DIR=$d MS="1024 4096" METHODS="base pool" KS="64 256 1024" OUT=$N1/adv BATCH_OUT=$N1/adv/batch \
    scripts/sweep_gpu.sh || return 1
  OMP_NUM_THREADS=8 lk taskset -c $PCORES "$CPU" --data "$ADV" --M 1024 --methods base,pool --K 64,256,1024 --reps 3 \
    --warmup 1 --device i7-14700-P --check --csv "$N1/adv/cpu-clusters.csv"
}

stage6() {
  OMP_NUM_THREADS=1 lk taskset -c 0 /tmp/pp/triad
  OMP_NUM_THREADS=8 lk taskset -c $PCORES /tmp/pp/triad
  OMP_NUM_THREADS=20 lk /tmp/pp/triad
}

stage7() {
  scripts/crosscheck.sh || return 1
  local w=/tmp/pp/x16 && mkdir -p $w
  local fail=0 n=0
  for bin in data/*.bin; do
    local name; name=$(basename "$bin" .bin)
    OMP_NUM_THREADS=8 lk taskset -c $PCORES "$CPU" --data "$bin" --M 16384 --methods pool --K 1024 --ref none --reps 1 \
      --warmup 0 --seq-out $w/cpu.seq >/dev/null || { echo "FAIL cpu $name"; fail=$((fail + 1)); continue; }
    for spec in "base" "prune" "pool --K 256 --BT 16" "pool --K 256 --BT 32" "pool --K 256 --BT 64" \
                "pool --K 1024 --BT 32" "pool+prune --K 256 --BT 32"; do
      # shellcheck disable=SC2086
      lk "$GPU" --data "$bin" --M 16384 --method $spec --reps 1 --no-phases --seq-out $w/gpu.seq >/dev/null 2>&1 ||
        { echo "FAIL gpu $name $spec"; fail=$((fail + 1)); continue; }
      n=$((n + 1))
      if cmp -s $w/cpu.seq $w/gpu.seq; then echo "SAME $name M=16384 gpu $spec"; else echo "DIFF $name M=16384 gpu $spec"; fail=$((fail + 1)); fi
    done
  done
  echo "M=16384 CPU-GPU: $n comparisons, $fail problems"
  [ $fail = 0 ]
}

stage8() { OUT=$N1/e4b scripts/sweep_cpu.sh; }

status "start, stages: $STAGES"
for s in $STAGES; do
  status "stage $s begin"
  if "stage$s" >"$LOG/stage$s.log" 2>&1; then status "stage $s ok"; else status "stage $s FAILED (see logs/stage$s.log)"; fi
done
status "all done"
