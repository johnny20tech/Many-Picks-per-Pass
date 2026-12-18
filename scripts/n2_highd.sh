#!/usr/bin/env bash
# N2 C: high-D synthetic data (gen_clusters with wide clusters, so rounds are like real data), base vs pool on the RTX 5080
set -uo pipefail
cd "$(dirname "$0")/.."
O=results/N2/highd; mkdir -p $O data-n1
g++ -O2 -std=c++17 code/tools/gen_clusters.cpp -o /tmp/pp/gen_clusters
[ -s data-n1/hd1536.bin ] || /tmp/pp/gen_clusters data-n1/hd1536.bin 100 10000 1536 0.1 7
[ -s data-n1/hd4096.bin ] || /tmp/pp/gen_clusters data-n1/hd4096.bin 100 2500 4096 0.1 7
for d in hd1536 hd4096; do
  flock /tmp/pp/bench.lock code/gpu/fps_gpu --data data-n1/$d.bin --M 4096 --method base --reps 5 --csv $O/$d.csv --seq-out /tmp/pp/$d.base.seq
  for k in 256 1024; do for bt in 16 32; do
    flock /tmp/pp/bench.lock code/gpu/fps_gpu --data data-n1/$d.bin --M 4096 --method pool --K $k --BT $bt --reps 5 --csv $O/$d.csv --seq-out /tmp/pp/$d.pool.seq
    cmp -s /tmp/pp/$d.base.seq /tmp/pp/$d.pool.seq && echo "SAME $d K=$k BT=$bt" || echo "DIFF $d K=$k BT=$bt"
  done; done
done
echo N2C DONE
