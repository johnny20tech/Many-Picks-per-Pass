#!/usr/bin/env bash
# C9 benchmark: GPU pruning with and without reordering the points by (assigned center, d), on every data set in
# DATA_DIR and every M in MS: prune and prune --reorder (one center per pass), and pool+prune with and without
# --reorder at K, BT. Reorder runs use --verify and --stats (identical, evals_frac); the evals_frac of a method does
# not change with --reorder (same pruning decisions), only how they fall into warps and blocks.
# Each fps_gpu call takes the bench lock itself.
#
# Usage: scripts/bench_c9.sh
# Environment: GPU (default code/gpu/fps_gpu), DATA_DIR (default data), OUT (default results/C9),
#              MS (default "1024 4096 16384"), K (default 256), BT (default 32), REPS (default 3)
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
GPU=${GPU:-$root/code/gpu/fps_gpu}
DATA_DIR=${DATA_DIR:-$root/data}
OUT=${OUT:-$root/results/C9}
MS=${MS:-1024 4096 16384}
K=${K:-256}
BT=${BT:-32}
REPS=${REPS:-3}
LOCK=${LOCK:-/tmp/pp/bench.lock}
stamp=$(date +%m%d-%H%M)
mkdir -p "$OUT" "$(dirname "$LOCK")"
run() { flock "$LOCK" "$GPU" "$@"; }
for bin in "$DATA_DIR"/*.bin; do
  name=$(basename "$bin" .bin)
  csv=$OUT/$name-$stamp.csv
  for m in $MS; do
    run --data "$bin" --M "$m" --method base --reps "$REPS" --csv "$csv"
    run --data "$bin" --M "$m" --method prune --reps "$REPS" --csv "$csv"
    run --data "$bin" --M "$m" --method prune --reorder --reps "$REPS" --verify --stats --csv "$csv"
    run --data "$bin" --M "$m" --method pool+prune --K "$K" --BT "$BT" --reps "$REPS" --csv "$csv"
    run --data "$bin" --M "$m" --method pool+prune --K "$K" --BT "$BT" --reorder --reps "$REPS" --verify --stats --csv "$csv"
  done
done
