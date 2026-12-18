#!/bin/bash -l
# C10: H100 validation on Nano5. One H100, the same sweep as E3 without pool+prune.
#   Probe (small job to measure the SU charge first):  sbatch -A <project> --time=00:10:00 --export=ALL,PROBE=1 c10_h100.sbatch
#   Full run:                                         sbatch -A <project> c10_h100.sbatch
# Paths: code in $PP/code/gpu (PP=/work/$USER/pp/final-project; built with: module load cuda/12.4 gcc/12.5.0; nvcc -O3 -std=c++17 -arch=sm_90),
# data in $PP/data, results in $PP/results/C10.
#SBATCH --job-name=c10-h100
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=c10-%j.log
set -euo pipefail
module load cuda/12.4 gcc/12.5.0 >/dev/null 2>&1 || true
PP=${PP:-/work/$USER/pp/final-project}
GPU=$PP/code/gpu/fps_gpu
OUT=$PP/results/C10
mkdir -p "$OUT"
stamp=$(date +%m%d-%H%M)
nvidia-smi --query-gpu=name,memory.total,clocks.max.memory,driver_version --format=csv
REPS=5

run() { "$GPU" "$@" --reps "$REPS" --verify --device H100; }

if [ "${PROBE:-0}" = 1 ]; then
  bin=$PP/data/fashion-mnist-784-euclidean.bin
  csv=$OUT/probe-$stamp.csv
  run --data "$bin" --M 1024 --method base --csv "$csv"
  run --data "$bin" --M 1024 --method pool --K 256 --BT 32 --csv "$csv"
  echo "probe done: $csv"
  exit 0
fi

for m in 1024 4096 16384; do
  for bin in "$PP"/data/*.bin; do
    name=$(basename "$bin" .bin)
    csv=$OUT/$name-$stamp.csv
    run --data "$bin" --M "$m" --method base --csv "$csv"
    run --data "$bin" --M "$m" --method prune --stats --csv "$csv"
    for k in 64 256 1024; do
      for bt in 16 32 64; do
        run --data "$bin" --M "$m" --method pool --K "$k" --BT "$bt" --csv "$csv"
      done
    done
  done
done
echo "C10 done: $OUT/*-$stamp.csv"
