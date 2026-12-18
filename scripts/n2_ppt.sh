#!/usr/bin/env bash
# N2 F: register-blocked flush (--ppt 2, 4) against the one-point-per-thread flush (--ppt 1), pool at M=4096.
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/N2/ppt; mkdir -p $O
for bin in data/*.bin; do
  name=$(basename $bin .bin)
  ks="256"; [ $name = gist-960-euclidean ] && ks="256 1024"
  for k in $ks; do for bt in 16 32 64; do for p in 1 2 4; do
    flock /tmp/pp/bench.lock /tmp/pp/fps_gpu_n2f --data $bin --M 4096 --method pool --K $k --BT $bt --ppt $p --reps 5 --csv $O/$name.csv
  done; done; done
done
echo N2F DONE
