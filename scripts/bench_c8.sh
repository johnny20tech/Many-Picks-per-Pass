#!/usr/bin/env bash
# C8 benchmark: the batched flush with tiles in shared memory (smem) at BT = 16, 32, 64, against the pre-C8
# global-memory kernel (gmem, BT = 16) and base, on every data set in DATA_DIR. Every pool run uses --verify, so
# the identical column shows that the pick sequence equals base. One CSV per data set in OUT.
#
# Usage: scripts/bench_c8.sh   (run it under the bench lock: flock /tmp/pp/bench.lock scripts/bench_c8.sh)
# Environment: GPU (default code/gpu/fps_gpu), DATA_DIR (default data), OUT (default results/C8),
#              M (default 4096), KS (default "256 1024"), REPS (default 5)
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
GPU=${GPU:-$root/code/gpu/fps_gpu}
DATA_DIR=${DATA_DIR:-$root/data}
OUT=${OUT:-$root/results/C8}
M=${M:-4096}
KS=${KS:-256 1024}
REPS=${REPS:-5}
stamp=$(date +%m%d-%H%M)
mkdir -p "$OUT"
for bin in "$DATA_DIR"/*.bin; do
  name=$(basename "$bin" .bin)
  csv=$OUT/$name-$stamp.csv
  "$GPU" --data "$bin" --M "$M" --method base --reps "$REPS" --csv "$csv"
  for k in $KS; do
    "$GPU" --data "$bin" --M "$M" --method pool --K "$k" --flush gmem --BT 16 --reps "$REPS" --verify --csv "$csv"
    for bt in 16 32 64; do
      "$GPU" --data "$bin" --M "$M" --method pool --K "$k" --flush smem --BT "$bt" --reps "$REPS" --verify --csv "$csv"
    done
  done
done
