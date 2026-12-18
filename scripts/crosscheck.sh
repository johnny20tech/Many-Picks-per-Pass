#!/usr/bin/env bash
# One-command correctness test (task C5). Every pick sequence must equal the sequential FPS reference.
#   1. CPU: random cases, base/prune/pool against the scalar serial oracle (code/cpu/test.sh).
#   2. GPU vs CPU on synthetic data built to stress ties: integer grids (many equal distances), exact duplicates,
#      clusters, uniform, sphere; odd N and D. Every fps_gpu method must reproduce the CPU serial oracle.
#   3. GPU vs CPU on every real data set in data/*.bin: every fps_gpu method against fps_cpu (pool and base,
#      which part 1 ties to the oracle).
#
# Usage: scripts/crosscheck.sh [cases=30] [seed=1]
# Environment: NVCC (default nvcc), GPU_FLAGS (default -allow-unsupported-compiler), DATA_DIR (default data),
#              M_REAL (default 1024), SKIP_REAL=1 to skip part 3, CPU_CASES (default 200) for part 1,
#              GPU_FLUSH (default "smem,16 smem,32 smem,64 gmem,16"): flush kernel and BT for the pool methods.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cases=${1:-30}
RANDOM=${2:-1}
NVCC=${NVCC:-nvcc}
GPU_FLAGS=${GPU_FLAGS:--allow-unsupported-compiler}
DATA_DIR=${DATA_DIR:-$root/data}
M_REAL=${M_REAL:-1024}
GPU_FLUSH=${GPU_FLUSH:-smem,16 smem,32 smem,64 gmem,16}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

echo "== build"
make -s -C "$root/code/cpu" fps_cpu
cpu=$root/code/cpu/fps_cpu
$NVCC -O3 -std=c++17 $GPU_FLAGS "$root/code/gpu/fps_gpu.cu" -o "$work/fps_gpu" 2>&1 | grep -v -i warning || true
gpu=$work/fps_gpu
[ -x "$gpu" ] || { echo "fps_gpu did not build"; exit 1; }
python3 "$root/scripts/test_prune.py" "$cpu" "$gpu"

fail=0
checked=0
compare() {  # compare <label> <reference seq> <seq>
  checked=$((checked + 1))
  if ! cmp -s "$2" "$3"; then
    fail=$((fail + 1))
    local line
    line=$(cmp "$2" "$3" 2>&1 | head -1 || true)
    echo "DIFF  $1  ($line)"
  fi
}
gpu_methods() {  # gpu_methods <label> <data.bin> <M> <reference seq> <K list>
  local label=$1 bin=$2 m=$3 ref=$4 ks=$5 k
  for meth in base prune; do
    "$gpu" --data "$bin" --M "$m" --method $meth --reps 1 --seq-out "$work/g.seq" >/dev/null 2>&1 ||
      { echo "FAIL  $label gpu $meth did not run"; fail=$((fail + 1)); continue; }
    compare "$label gpu $meth" "$ref" "$work/g.seq"
  done
  for k in $ks; do
    for meth in pool pool+prune; do
      for fl in $GPU_FLUSH; do  # "kernel,BT"
        "$gpu" --data "$bin" --M "$m" --method $meth --K "$k" --flush "${fl%,*}" --BT "${fl#*,}" --reps 1 \
          --seq-out "$work/g.seq" >/dev/null 2>&1 ||
          { echo "FAIL  $label gpu $meth K=$k $fl did not run"; fail=$((fail + 1)); continue; }
        compare "$label gpu $meth K=$k $fl" "$ref" "$work/g.seq"
      done
    done
  done
}

echo "== 1. CPU methods against the serial oracle"
"$root/code/cpu/test.sh" "${CPU_CASES:-200}" "$RANDOM" || fail=$((fail + 1))

echo "== 2. GPU methods against the CPU serial oracle, $cases synthetic cases"
kinds=(grid dup grid dup clu uni sphere)
dims=(1 2 3 5 8 13 16 31 64 100)
for ((c = 1; c <= cases; c++)); do
  kind=${kinds[RANDOM % ${#kinds[@]}]}
  d=${dims[RANDOM % ${#dims[@]}]}
  n=$((300 + RANDOM % 4700))
  m=$((1 + RANDOM % 400))
  seed=$RANDOM
  ks="1 $((2 + RANDOM % 64)) $((n - 1))"
  label="case $c ($kind N=$n D=$d M=$m seed=$seed)"
  "$cpu" --synth "$kind,$n,$d,$seed" --dump "$work/s.bin" >/dev/null
  OMP_NUM_THREADS=1 "$cpu" --synth "$kind,$n,$d,$seed" --M "$m" --methods serial --ref none --reps 1 --warmup 0 \
    --seq-out "$work/ref.seq" >/dev/null
  gpu_methods "$label" "$work/s.bin" "$m" "$work/ref.seq" "$ks"
done

if [ "${SKIP_REAL:-0}" != 1 ]; then
  echo "== 3. real data in $DATA_DIR, M=$M_REAL"
  shopt -s nullglob
  for bin in "$DATA_DIR"/*.bin; do
    name=$(basename "$bin" .bin)
    "$cpu" --data "$bin" --M "$M_REAL" --methods base,pool --K 256 --ref base --reps 1 --warmup 0 --check \
      --seq-out "$work/ref.seq" >/dev/null || { echo "DIFF  $name cpu pool vs cpu base"; fail=$((fail + 1)); }
    gpu_methods "$name" "$bin" "$M_REAL" "$work/ref.seq" "256"
    echo "      $name done"
  done
fi

echo
if ((fail)); then
  echo "FAILED: $fail problem(s) in $checked GPU sequence checks plus the CPU test"
  exit 1
fi
echo "PASSED: CPU test, and all $checked GPU pick sequences identical to the CPU reference"
