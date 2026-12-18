#!/usr/bin/env bash
# C3 benchmark: pool with --K auto against fixed K = 64, 256, 512, 1024, on every data set in DATA_DIR and every M
# in MS, at each BT in BTS. Auto runs use --verify (the identical column) and write the K and batch of every round
# to OUT/<data>-M<M>-BT<BT>.k / .batch. Fixed-K runs were verified in the S5 sweep and are not verified again.
# Each fps_gpu call takes the bench lock itself, so other jobs can interleave.
#
# Usage: scripts/bench_c3.sh
# Environment: GPU (default code/gpu/fps_gpu), DATA_DIR (default data), OUT (default results/C3),
#              MS (default "1024 4096 16384"), BTS (default "16 32"), KS (default "64 256 512 1024"; empty: auto only),
#              BASE (default 1; 0 skips the base runs), REPS (default 5)
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
GPU=${GPU:-$root/code/gpu/fps_gpu}
DATA_DIR=${DATA_DIR:-$root/data}
OUT=${OUT:-$root/results/C3}
MS=${MS:-1024 4096 16384}
BTS=${BTS:-16 32}
KS=${KS-64 256 512 1024}
REPS=${REPS:-5}
BASE=${BASE:-1}
LOCK=${LOCK:-/tmp/pp/bench.lock}
stamp=$(date +%m%d-%H%M)
mkdir -p "$OUT" "$(dirname "$LOCK")"
run() { flock "$LOCK" "$GPU" "$@"; }
for bin in "$DATA_DIR"/*.bin; do
  name=$(basename "$bin" .bin)
  csv=$OUT/$name-$stamp.csv
  for m in $MS; do
    [ "$BASE" = 1 ] && run --data "$bin" --M "$m" --method base --reps "$REPS" --csv "$csv"
    for bt in $BTS; do
      run --data "$bin" --M "$m" --method pool --K auto --BT "$bt" --reps "$REPS" --verify --csv "$csv" \
        --k-out "$OUT/$name-M$m-BT$bt.k" --batch-out "$OUT/$name-M$m-BT$bt.batch"
      for k in $KS; do
        run --data "$bin" --M "$m" --method pool --K "$k" --BT "$bt" --reps "$REPS" --csv "$csv"
      done
    done
  done
done
