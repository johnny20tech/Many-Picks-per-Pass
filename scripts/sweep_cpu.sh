#!/usr/bin/env bash
# E4b: CPU base vs prune vs pool on the 8 P-cores of the i7-14700 (docs/EXPERIMENTS.md section 0.1).
#   five data sets at M = 4096, plus fashion-mnist at M = 16384 (where pruning skipped the most on the GPU)
#   base, prune, pool with K in {64, 256, 1024} (fps_cpu default BT 4); 3 timed runs each, no warm-up;
#   every run is compared with base's first run (identical column), and --check marks a mismatch as a failure.
# One bench lock per (data set, M), smallest data first, so other timings can queue in between. gist comes last and
# holds the lock for about 30-45 min.
#
# Usage (on cmlab-pc, in tmux): scripts/sweep_cpu.sh
# Environment: CPU (default code/cpu/fps_cpu), DATA_DIR (default data), OUT (default results/E4b), REPS (default 3),
#              RUNS ("dataset:M" pairs, default below), PCORES (default 0,2,...,14), DEVICE (default i7-14700-P),
#              LOCK (default /tmp/pp/bench.lock)
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
CPU=${CPU:-$root/code/cpu/fps_cpu}
DATA_DIR=${DATA_DIR:-$root/data}
OUT=${OUT:-$root/results/E4b}
REPS=${REPS:-3}
RUNS=${RUNS:-fashion-mnist-784-euclidean:4096 nytimes-256-angular:4096 glove-100-angular:4096 sift-128-euclidean:4096 fashion-mnist-784-euclidean:16384 gist-960-euclidean:4096}
PCORES=${PCORES:-0,2,4,6,8,10,12,14}
DEVICE=${DEVICE:-i7-14700-P}
LOCK=${LOCK:-/tmp/pp/bench.lock}
threads=$(($(tr ',' '\n' <<<"$PCORES" | wc -l)))
stamp=$(date +%m%d-%H%M)
mkdir -p "$OUT" "$(dirname "$LOCK")"
touch "$LOCK" 2>/dev/null || true

fail=0
for r in $RUNS; do
  name=${r%:*} m=${r#*:}
  echo "== $(date +%T) $name M=$m: waiting for the lock"
  if ! OMP_NUM_THREADS=$threads flock "$LOCK" taskset -c "$PCORES" "$CPU" --data "$DATA_DIR/$name.bin" --M "$m" \
      --methods base,prune,pool --K 64,256,1024 --reps "$REPS" --warmup 0 --device "$DEVICE" --check \
      --csv "$OUT/$name-$stamp.csv"; then
    echo "FAIL  $name M=$m"; fail=$((fail + 1))
  fi
done
echo "== $(date +%T) done: $OUT/*-$stamp.csv, $fail failures"
[ "$fail" = 0 ]
