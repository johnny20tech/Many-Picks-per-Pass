#!/usr/bin/env bash
# E1: picks certified in each selection round, for every (dataset, M, K) of docs/EXPERIMENTS.md section 0.1.
#
# The picks are exact, so batch sizes do not depend on the GPU, the BT or the flush kernel: any GPU gives the
# paper's files. Each run writes results/E1/<dataset>-M<M>-K<K>-<MMDD-HHMM>.batch (one line per round), which
# make_figures.py reads for the E1 figure and table and for the E10 model. The script also checks, per (dataset, M),
# that every K returns the same pick sequence, that each batch file has one line per round reported in the CSV,
# and that its picks add up to M - 1 (pick 0 is point 0 and belongs to no round).
#
# Usage: scripts/e1_batches.sh [out_dir=results/E1]
# Env:   GPU (default code/gpu/fps_gpu), DATA_DIR (default data), DATASETS, MS, KS (space-separated lists),
#        DEVICE (CSV label, default rtx5080), CSV (default: a temporary file, since these timings are not the
#        paper's), VERIFY=1 adds --verify (one untimed base run per call; slow at M = 16384).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$root/results/E1}
GPU=${GPU:-$root/code/gpu/fps_gpu}
DATA_DIR=${DATA_DIR:-$root/data}
DATASETS=${DATASETS:-fashion-mnist-784-euclidean nytimes-256-angular glove-100-angular sift-128-euclidean gist-960-euclidean}
MS=${MS:-1024 4096 16384}
KS=${KS:-64 256 1024}
DEVICE=${DEVICE:-rtx5080}
stamp=$(date +%m%d-%H%M)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
CSV=${CSV:-$work/e1.csv}
extra=()
[ "${VERIFY:-0}" = 1 ] && extra=(--verify)
mkdir -p "$out"

fail=0 files=0
printf '%-28s %6s %5s %7s %8s %6s\n' dataset M K rounds mean max
for ds in $DATASETS; do
  for m in $MS; do
    ref=
    for k in $KS; do
      b=$out/$ds-M$m-K$k-$stamp.batch
      if ! "$GPU" --data "$DATA_DIR/$ds.bin" --M "$m" --method pool --K "$k" --BT 32 --reps 1 --no-phases \
          --device "$DEVICE" --batch-out "$b" --seq-out "$work/seq.$k" --csv "$CSV" "${extra[@]}" >"$work/log" 2>&1; then
        echo "FAIL  $ds M=$m K=$k: fps_gpu failed"; sed 's/^/      /' "$work/log"; fail=$((fail + 1)); continue
      fi
      files=$((files + 1))
      rounds=$(tail -n 1 "$CSV" | cut -d, -f12)
      lines=$(wc -l <"$b")
      read -r picks max < <(awk '{s += $1; if ($1 > m) m = $1} END {print s, m}' "$b")
      [ "$lines" = "$rounds" ] || { echo "FAIL  $ds M=$m K=$k: $lines batch lines, CSV says $rounds rounds"; fail=$((fail + 1)); }
      [ "$picks" = $((m - 1)) ] || { echo "FAIL  $ds M=$m K=$k: batches add up to $picks, not $((m - 1))"; fail=$((fail + 1)); }
      if [ -z "$ref" ]; then ref=$k
      elif ! cmp -s "$work/seq.$ref" "$work/seq.$k"; then
        echo "FAIL  $ds M=$m: K=$k picks differ from K=$ref"; fail=$((fail + 1))
      fi
      printf '%-28s %6d %5d %7d %8.1f %6d\n' "$ds" "$m" "$k" "$rounds" "$(awk -v p="$picks" -v r="$rounds" 'BEGIN {print p / r}')" "$max"
    done
  done
done
echo "$files batch files in $out (stamp $stamp), $fail failures"
[ "$fail" = 0 ]
