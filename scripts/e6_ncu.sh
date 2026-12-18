#!/usr/bin/env bash
# E6: Nsight Compute counters for the flush kernels. Needs root on cmlab-pc (the driver restricts profiling to
# admins), so run it with sudo, inside tmux, under the bench lock:
#   sudo NCU=~/tools/nsight_compute-.../ncu bash scripts/e6_ncu.sh
# For every data set: base (3 launches of upd1 from the middle of the run) and pool at its best K with the smem
# kernel at BT = 16, 32, 64 and the pre-C8 gmem kernel at BT = 16 (every flush launch of one M = 4096 run, so
# DRAM bytes can be summed and compared with the scan count from the batch sizes).
# Output: one ncu CSV per run in OUT, named .ncu so make_figures.py does not read it (default results/E6), owned by the sudo user.
set -euo pipefail
# ncu drops a metric it does not know without failing; e6_analyze.py stops if one is missing.
root=$(cd "$(dirname "$0")/.." && pwd)
NCU=${NCU:?set NCU to the ncu binary (2025.1 or newer for sm_120)}
GPU=${GPU:-$root/code/gpu/fps_gpu}
DATA_DIR=${DATA_DIR:-$root/data}
OUT=${OUT:-$root/results/E6}
M=${M:-4096}
SETS=${SETS:-fashion-mnist-784-euclidean:256 nytimes-256-angular:256 glove-100-angular:256 sift-128-euclidean:256 gist-960-euclidean:1024}
METRICS=gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,\
smsp__issue_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active,\
l1tex__t_bytes.sum,launch__registers_per_thread
stamp=$(date +%m%d-%H%M)
mkdir -p "$OUT"
LOCK=/tmp/pp/bench.lock
mkdir -p /tmp/pp; touch "$LOCK"

prof() {  # prof <csv name> <kernel regex> <launch-skip> <launch-count or 0 = all> -- fps_gpu args
  local name=$1 re=$2 skip=$3 cnt=$4; shift 5
  local c=(); [ "$cnt" != 0 ] && c=(--launch-count "$cnt")
  echo "== $name"
  flock "$LOCK" "$NCU" --metrics "$METRICS" -k "regex:$re" --launch-skip "$skip" "${c[@]}" --csv --page raw \
    "$GPU" "$@" --reps 1 --no-phases > "$OUT/$name-$stamp.ncu"
}

for s in $SETS; do
  name=${s%:*} k=${s#*:}
  bin=$DATA_DIR/$name.bin
  prof "$name-base" '^upd1$' 1000 3 -- --data "$bin" --M "$M" --method base
  # the warm-up run (M = 64) comes first; skip its flush launches
  warm=$("$GPU" --data "$bin" --M 64 --method pool --K "$k" --reps 1 --no-phases --batch-out /dev/stdout 2>/dev/null | wc -l)
  "$GPU" --data "$bin" --M "$M" --method pool --K "$k" --reps 1 --no-phases --batch-out "$OUT/$name-M$M-K$k.batch" 2>/dev/null
  for fl in smem,16 smem,32 smem,64 gmem,16; do
    prof "$name-K$k-${fl%,*}-BT${fl#*,}" '^upd[SB]' "$warm" 0 -- --data "$bin" --M "$M" --method pool --K "$k" \
      --flush "${fl%,*}" --BT "${fl#*,}"
  done
done
[ -n "${SUDO_UID:-}" ] && chown -R "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$OUT"
echo "e6 done: $OUT/*-$stamp.ncu"
