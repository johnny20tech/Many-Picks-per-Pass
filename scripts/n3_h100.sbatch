#!/bin/bash -l
# N3 on one H100 (Nano5), two parts, one job each:
#   PART=J  base with the argmax fused into the update kernel (--fused) vs the default base, five data sets,
#           M = 1024, 4096, 16384, five runs each, --verify
#   PART=K  at M = 4096, K = 256 (and 1024 on GIST): the exact pool at BT = 16, 32, 64 with 1, 2, 4 points per
#           thread (--ppt), and the non-exact flushes (FP32 SGEMM, TF32 tensor cores, norm-expansion dot) at
#           BT = 32, with the covering radius and the pick sequence
#   sbatch -A <project> --export=ALL,PART=J n3_h100.sbatch
# Build (login node): module load cuda/12.4 gcc/12.5.0; cd $PP/code/gpu
#   nvcc -O3 -std=c++17 -arch=sm_90 fps_gpu.cu -o fps_gpu
#   nvcc -O3 -std=c++17 -arch=sm_90 -DFPS_GEMM fps_gpu.cu -o fps_gpu_gemm -lcublas
#SBATCH --job-name=n3-h100
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=n3-%x-%j.log
set -uo pipefail
module load cuda/12.4 gcc/12.5.0 >/dev/null 2>&1 || true
PP=${PP:-/work/$USER/pp/final-project}
GPU=$PP/code/gpu/fps_gpu
GEMM=$PP/code/gpu/fps_gpu_gemm
nvidia-smi --query-gpu=name,memory.total,clocks.max.memory,driver_version --format=csv
stamp=$(date +%m%d-%H%M)
case "${PART:?set PART=J or K}" in
J)
  OUT=$PP/results/N3/fused; mkdir -p "$OUT"
  for m in 1024 4096 16384; do
    for bin in "$PP"/data/*.bin; do
      name=$(basename "$bin" .bin)
      for f in "" --fused; do
        "$GPU" --data "$bin" --M "$m" --method base $f --reps 5 --verify --device H100 --csv "$OUT/$name-$stamp.csv"
      done
    done
  done ;;
K)
  OUT=$PP/results/N3/h100k; S=$OUT/seq; mkdir -p "$S"
  for bin in "$PP"/data/*.bin; do
    name=$(basename "$bin" .bin); csv=$OUT/$name-$stamp.csv
    "$GPU" --data "$bin" --M 4096 --method base --fused --reps 1 --device H100 --seq-out "$S/$name-base.seq" --radius
    ks="256"; [ "$name" = gist-960-euclidean ] && ks="256 1024"
    for k in $ks; do
      for bt in 16 32 64; do for p in 1 2 4; do
        x=(); [ $bt = 32 ] && [ $p = 1 ] && x=(--radius --seq-out "$S/$name-K$k-exact.seq")
        "$GPU" --data "$bin" --M 4096 --method pool --K $k --BT $bt --ppt $p --reps 5 --device H100 --csv "$csv" "${x[@]}"
      done; done
      for fl in gemm tf32 dot; do
        "$GEMM" --data "$bin" --M 4096 --method pool --K $k --BT 32 --flush $fl --reps 5 --device H100 --csv "$csv" \
          --radius --seq-out "$S/$name-K$k-$fl.seq"
      done
      for fl in exact gemm tf32 dot; do
        d=$(cmp "$S/$name-base.seq" "$S/$name-K$k-$fl.seq" 2>/dev/null | sed -n 's/.*line \([0-9]*\).*/\1/p')
        echo "firstdiff $name K=$k $fl: ${d:-none}"
      done
    done
  done ;;
esac
echo "N3 part $PART done ($stamp)"
