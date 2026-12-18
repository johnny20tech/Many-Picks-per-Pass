#!/usr/bin/env bash
# N3/G: why the flush stops short of DRAM peak. Nsight Compute stall reasons, issue/pipe utilization and occupancy
# for the smem flush (updS) at BT = 16 and 32 on GIST (K = 1024) and SIFT (K = 256), M = 4096, plus base (upd1).
# Needs root (driver restricts profiling); run inside tmux, under the bench lock:
#   sudo NCU=/path/to/ncu bash scripts/n3_ncu.sh
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
NCU=${NCU:?set NCU to ncu 2025.1 or newer}
GPU=${GPU:-$root/code/gpu/fps_gpu}
OUT=${OUT:-$root/results/N3/ncu}
M=4096
SECTIONS=(--section SpeedOfLight --section WarpStateStats --section SchedulerStats --section ComputeWorkloadAnalysis
          --section InstructionStats --section Occupancy --section MemoryWorkloadAnalysis --section LaunchStats)
mkdir -p "$OUT"; LOCK=/tmp/pp/bench.lock; mkdir -p /tmp/pp; touch "$LOCK"
prof() {  # prof <name> <kernel regex> <skip> <count> -- args
  local name=$1 re=$2 skip=$3 cnt=$4; shift 5
  echo "== $name"
  flock "$LOCK" "$NCU" "${SECTIONS[@]}" -k "regex:$re" --launch-skip "$skip" --launch-count "$cnt" --csv --page raw \
    "$GPU" "$@" --reps 1 --no-phases > "$OUT/$name.ncu"
}
for s in ${SETS:-gist-960-euclidean:1024 sift-128-euclidean:256}; do
  name=${s%:*} k=${s#*:}; bin=$root/data/$name.bin
  [ "${NOBASE:-0}" = 1 ] || prof "$name-base" '^upd1$' 1000 3 -- --data "$bin" --M $M --method base
  for bt in 16 32; do
    warm=$("$GPU" --data "$bin" --M 64 --method pool --K "$k" --BT "$bt" --reps 1 --no-phases --batch-out /dev/stdout 2>/dev/null | wc -l)
    prof "$name-K$k-BT$bt" '^updS$' $((warm + 3)) 10 -- --data "$bin" --M $M --method pool --K "$k" --BT "$bt"
  done
done
[ -n "${SUDO_UID:-}" ] && chown -R "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$OUT"
echo "n3 ncu done: $OUT"
