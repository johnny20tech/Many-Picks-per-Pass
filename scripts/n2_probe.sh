#!/usr/bin/env bash
# N2 E: adaptive K with the stall probe (--Kprobe 16, the new default): the 30 C3 settings and the adversarial clusters.
# Fixed-K timings for comparison are in results/N1/c3 and results/N1/adv.
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=/tmp/pp/fps_gpu_n2e OUT=results/N2/c3probe KS="" BASE=0 bash scripts/bench_c3.sh
GPU=/tmp/pp/fps_gpu_n2e OUT=results/N2/advprobe KS="" BASE=0 DATA_DIR=/tmp/pp/advdata MS="1024 4096" bash scripts/bench_c3.sh
echo N2E DONE
