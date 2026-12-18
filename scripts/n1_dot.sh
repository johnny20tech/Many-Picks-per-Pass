#!/usr/bin/env bash
# Task N1, stage 9: exact tiled flush against the same kernel with norm expansion (--flush dot, NOT exact), run after
# overnight_n1.sh. Same session for both, five data sets x M in {1024, 4096, 16384} x K in {256, 1024} x BT in
# {16, 32, 64}; covering radius and first differing pick at BT = 32. Output: results/N1/dot.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
N1=$root/results/N1
out=$N1/dot seqd=$N1/dot/seq
mkdir -p "$seqd"
LOCK=/tmp/pp/bench.lock
GPU=$root/code/gpu/fps_gpu
GEMM=/tmp/pp/fps_gpu_dot
nvcc -O3 -std=c++17 -allow-unsupported-compiler -DFPS_GEMM code/gpu/fps_gpu.cu -o "$GEMM" -lcublas || exit 1
lk() { flock "$LOCK" "$@"; }
echo "$(date '+%F %T') stage 9 (dot) begin" >>"$N1/STATUS"
for m in 1024 4096 16384; do
  for bin in data/*.bin; do
    name=$(basename "$bin" .bin)
    csv=$out/$name.csv
    base=$N1/gemm/seq/$name-M$m-base.seq
    for k in 256 1024; do
      for bt in 16 32 64; do
        extra=() ; [ $bt = 32 ] && extra=(--radius)
        lk "$GPU" --data "$bin" --M $m --method pool --K $k --BT $bt --reps 5 --csv "$csv" "${extra[@]}" \
          --seq-out "$seqd/$name-M$m-K$k-BT$bt-exact.seq"
        lk "$GEMM" --data "$bin" --M $m --method pool --K $k --BT $bt --flush dot --reps 5 --csv "$csv" "${extra[@]}" \
          --seq-out "$seqd/$name-M$m-K$k-BT$bt-dot.seq"
      done
      d=$(cmp "$base" "$seqd/$name-M$m-K$k-BT32-dot.seq" 2>/dev/null | sed -n 's/.*line \([0-9]*\).*/\1/p')
      echo "firstdiff $name M=$m K=$k dot: ${d:-none}"
    done
  done
done
echo "$(date '+%F %T') stage 9 (dot) done" >>"$N1/STATUS"
