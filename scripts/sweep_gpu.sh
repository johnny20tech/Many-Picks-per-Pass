#!/usr/bin/env bash
# Full GPU sweep of docs/EXPERIMENTS.md section 0.1 (S5), shared by E3, E4a and E7; also writes the E1/E10 batch files.
#   data sets in DATA_DIR × M ∈ {1024, 4096, 16384}
#   base, prune; pool and pool+prune for K ∈ {64, 256, 1024} × BT ∈ {16, 32, 64}
#   5 timed reps each, --verify everywhere, --stats on the prune methods.
# Small M first, so the cheap settings land early. Every fps_gpu call takes the bench lock on its own, so the other
# person's timings can queue in between (docs/EXPERIMENTS.md section 5).
#
# Usage: scripts/sweep_gpu.sh        (in tmux; takes 2-3 hours of lock time)
# Environment: GPU (default code/gpu/fps_gpu), DATA_DIR (default data), MS, KS, BTS, REPS, OUT (default results/E3),
#              BATCH_OUT (default results/E1), METHODS (default "base prune pool pool+prune"; e.g. METHODS="prune pool+prune"
#              re-times only the pruning methods)
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
GPU=${GPU:-$root/code/gpu/fps_gpu}
DATA_DIR=${DATA_DIR:-$root/data}
OUT=${OUT:-$root/results/E3}
BATCH_OUT=${BATCH_OUT:-$root/results/E1}
MS=${MS:-1024 4096 16384}
KS=${KS:-64 256 1024}
BTS=${BTS:-16 32 64}
REPS=${REPS:-5}
METHODS=" ${METHODS:-base prune pool pool+prune} "
LOCK=/tmp/pp/bench.lock
stamp=$(date +%m%d-%H%M)
mkdir -p "$OUT" "$BATCH_OUT" /tmp/pp
touch "$LOCK" 2>/dev/null || true

run() { flock "$LOCK" "$GPU" "$@" --reps "$REPS" --verify; }
want() { [[ "$METHODS" == *" $1 "* ]]; }

for m in $MS; do
  for bin in "$DATA_DIR"/*.bin; do
    name=$(basename "$bin" .bin)
    csv=$OUT/$name-$stamp.csv
    want base && run --data "$bin" --M "$m" --method base --csv "$csv"
    want prune && run --data "$bin" --M "$m" --method prune --stats --csv "$csv"
    for k in $KS; do
      for bt in $BTS; do
        extra=()
        # the batch sizes are exact, so one file per (data set, M, K) is enough
        [ "$bt" = 32 ] && extra=(--batch-out "$BATCH_OUT/$name-M$m-K$k-$stamp.batch")
        want pool && run --data "$bin" --M "$m" --method pool --K "$k" --BT "$bt" "${extra[@]}" --csv "$csv"
        want pool+prune && run --data "$bin" --M "$m" --method pool+prune --K "$k" --BT "$bt" --stats --csv "$csv"
      done
    done
  done
done
echo "sweep done: $OUT/*-$stamp.csv"
