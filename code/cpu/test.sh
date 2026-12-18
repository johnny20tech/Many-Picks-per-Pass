#!/usr/bin/env bash
# Randomized exactness test for fps_cpu: base, prune and pool must reproduce the serial oracle's pick
# sequence on every case, for random thread counts and OpenMP schedules.
# Cases mix uniform, clustered, sphere, integer-grid (many exact ties) and duplicate-heavy data,
# odd dimensions (not multiples of 8), K from 1 to more than N, and M up to N.
# Usage: ./test.sh [cases=200] [seed=1]
set -euo pipefail
cd "$(dirname "$0")"
make -s fps_cpu

cases=${1:-200}
RANDOM=${2:-1}
kinds=(uni clu sphere grid dup)
dims=(1 2 3 5 7 8 9 16 17 31 64 100 130)
scheds=(static "static,1" "dynamic,1" "dynamic,64" guided)
bts=(1 2 4 8)
log=$(mktemp)
trap 'rm -f "$log"' EXIT
fail=0

for ((c = 1; c <= cases; c++)); do
  kind=${kinds[RANDOM % ${#kinds[@]}]}
  d=${dims[RANDOM % ${#dims[@]}]}
  if ((RANDOM % 10 == 0)); then  # pick every point: exhausts distinct points, all distances reach 0
    n=$((1 + RANDOM % 400)); m=$n
  else
    n=$((1 + RANDOM % 3000)); m=$((1 + RANDOM % (n < 300 ? n : 300)))
  fi
  ks="1,2,8,$((1 + RANDOM % 200)),$((n + 3))"
  thr=$((1 + RANDOM % 8))
  sched=${scheds[RANDOM % ${#scheds[@]}]}
  bt=${bts[RANDOM % ${#bts[@]}]}
  seed=$RANDOM
  cmd="OMP_NUM_THREADS=$thr OMP_SCHEDULE=$sched ./fps_cpu --synth $kind,$n,$d,$seed --M $m --methods base,prune,pool --K $ks --bt $bt --ref serial --reps 1 --warmup 0 --check"
  if ! eval "$cmd" >"$log" 2>&1; then
    echo "FAIL case $c: $cmd"
    cat "$log"
    fail=$((fail + 1))
  fi
done

if ((fail)); then
  echo "$fail of $cases cases FAILED"
  exit 1
fi
echo "all $cases cases IDENTICAL to the serial oracle"
