#!/usr/bin/env bash
# N3/J: base with the argmax fused into the update kernel (--fused) vs the default base (thrust max_element per
# pick), five data sets, M = 1024, 4096 (and 16384 with FULL=1); five timed runs each after a warm-up, --verify.
#   scripts/n3_fused.sh            (RTX 5080, under the bench lock)
# Environment: GPU (default code/gpu/fps_gpu), DATA_DIR, OUT (default results/N3/fused), DEVICE, LOCK (set LOCK=none
# to run without one, e.g. on a cluster node)
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
GPU=${GPU:-$root/code/gpu/fps_gpu}
DATA_DIR=${DATA_DIR:-$root/data}
OUT=${OUT:-$root/results/N3/fused}
DEVICE=${DEVICE:-rtx5080}
LOCK=${LOCK:-/tmp/pp/bench.lock}
Ms=${Ms:-"1024 4096"}
mkdir -p "$OUT"; stamp=$(date +%m%d-%H%M)
L=(); [ "$LOCK" != none ] && L=(flock "$LOCK")
for m in $Ms; do
  for bin in "$DATA_DIR"/*.bin; do
    name=$(basename "$bin" .bin)
    for f in "" --fused; do
      "${L[@]}" "$GPU" --data "$bin" --M "$m" --method base $f --reps 5 --verify --device "$DEVICE" --csv "$OUT/$name-$stamp.csv"
    done
  done
done
echo "n3 fused done: $OUT/*-$stamp.csv"
