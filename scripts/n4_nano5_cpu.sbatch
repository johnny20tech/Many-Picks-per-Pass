#!/bin/bash
# N4: CPU results on a multi-channel server CPU (Nano5 H100 node, 2-socket Xeon), to answer the rebuttal question
# whether the single-channel workstation inflates the CPU speedups.
#   main:    five data sets, M = 4096, base, prune, pool K in {64, 256, 1024}, 8 threads (as Table 5 / E4b)
#   scaling: sift, M = 1024, K = 256, base and pool, 1, 2, 4, 8 threads (as Figure 5 / E5)
# Threads are pinned one per core with OMP_PLACES=cores, OMP_PROC_BIND=close inside the CPUs Slurm gives the job;
# memory is bound to the NUMA node of those cores. The node is shared with other jobs (one GPU is requested only
# because the partition requires it), so other jobs' memory traffic is not controlled: see the log's load line.
# Submit from the project directory on Nano5, with the account on the command line only:
#   sbatch -A <project> n4_nano5_cpu.sbatch
#SBATCH --job-name=n4-cpu
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=01:30:00
#SBATCH --output=n4-%x-%j.log
set -uo pipefail
module load gcc/12.5.0
OUT=results/N4/nano5-cpu
mkdir -p "$OUT"
stamp=$(date +%m%d-%H%M)
echo "== host $(hostname), job $SLURM_JOB_ID, CPUs $(taskset -pc $$ | sed 's/.*: //')"
lscpu | egrep -i "model name|socket|core\(s\)|numa node|L3"
numactl -H | head -4
uptime
make -C code/cpu -B fps_cpu >/dev/null && echo "built fps_cpu"
CPU=code/cpu/fps_cpu
first=$(taskset -pc $$ | sed 's/.*: //' | cut -d, -f1 | cut -d- -f1)
node=$(numactl -H | awk -v c="$first" '/cpus:/{for(i=4;i<=NF;i++) if($i==c) print $2}')
echo "first CPU $first on NUMA node $node"
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_SCHEDULE=dynamic,64
fail=0
for name in fashion-mnist-784-euclidean nytimes-256-angular glove-100-angular sift-128-euclidean gist-960-euclidean; do
  echo "== $(date +%T) $name M=4096, 8 threads"; uptime
  OMP_NUM_THREADS=8 numactl --membind="$node" "$CPU" --data data/$name.bin --M 4096 --methods base,prune,pool \
    --K 64,256,1024 --reps 3 --warmup 0 --device xeon-nano5-8 --check --csv "$OUT/$name-main-$stamp.csv" \
    || { echo "FAIL $name"; fail=$((fail+1)); }
done
for t in 1 2 4 8; do
  echo "== $(date +%T) sift M=1024 scaling, $t threads"; uptime
  OMP_NUM_THREADS=$t numactl --membind="$node" "$CPU" --data data/sift-128-euclidean.bin --M 1024 --methods base,pool \
    --K 256 --reps 3 --warmup 0 --device xeon-nano5-$t --check --csv "$OUT/sift-strong-$stamp.csv" \
    || { echo "FAIL scaling $t"; fail=$((fail+1)); }
done
echo "== $(date +%T) done, $fail failures"
