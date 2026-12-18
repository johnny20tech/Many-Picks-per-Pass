#!/usr/bin/env bash
# N2 D: start-point sensitivity. GPU base and pool (K=256, BT=32) at M=4096 from three other start points per dataset;
# pool is checked against base from the same start (--verify).
set -uo pipefail
cd "$(dirname "$0")/.."
BIN=/tmp/pp/fps_gpu_n2d; O=results/N2/start; mkdir -p $O
for bin in data/*.bin; do
  name=$(basename $bin .bin)
  N=$(python3 -c "import struct;print(struct.unpack('i',open('$bin','rb').read(4))[0])")
  for s in $((N/3)) $((2*N/3)) $(( (N*7919/10007) % N )); do
    flock /tmp/pp/bench.lock $BIN --data $bin --M 4096 --start $s --method base --reps 5 --csv $O/$name-s$s.csv
    flock /tmp/pp/bench.lock $BIN --data $bin --M 4096 --start $s --method pool --K 256 --BT 32 --reps 5 --verify --csv $O/$name-s$s.csv
  done
done
echo N2D DONE
