#!/bin/bash
# N4 on cml18 (2x Xeon Gold 6242R, 6 DDR4-2933 channels per socket). SIFT and GloVe, M=4096, base and pool K=1024,
# 8/16/20 threads pinned one per physical core of one socket (memory by first touch on that socket).
set -uo pipefail
NODE=${NODE:-0}
cd "$(dirname "$0")/.."; mkdir -p results/N4/cml18-cpu
if [ "$NODE" = 0 ]; then CORES=0-19; else CORES=20-39; fi
stamp=$(date +%m%d-%H%M); fail=0
lscpu | grep -E "Model name|NUMA node[01]"; uptime
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_SCHEDULE=dynamic,64
for name in sift-128-euclidean glove-100-angular; do
  for t in 8 16 20; do
    echo "== $(date +%T) $name M=4096, $t threads on cores $CORES"; uptime
    OMP_NUM_THREADS=$t taskset -c $CORES code/cpu/fps_cpu --data data/$name.bin --M 4096 --methods base,pool \
      --K 1024 --reps 3 --warmup 0 --device xeon6242r-cml18-$t --check --csv results/N4/cml18-cpu/$name-$stamp.csv \
      || { echo "FAIL $name $t"; fail=$((fail+1)); }
  done
done
echo "== $(date +%T) done, $fail failures"
