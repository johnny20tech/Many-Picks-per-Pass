#!/usr/bin/env bash
# E5: CPU strong and weak scaling of fps_cpu on the i7-14700 (docs/EXPERIMENTS.md section 0.1).
#   strong: sift, M = 1024, K = 256, base and pool; 1, 2, 4, 8 P-cores (device i7-14700-P), then 8 P + 12 E cores
#           = 20 threads (device i7-14700-PE)
#   weak:   synthetic clustered data (--synth clu,N,128,1, dataset synth-clu-s1), N = 125000 per P-core,
#           t = 1, 2, 4, 8; same M and K. Batch sizes change with N, so report rounds too (CSV column).
# 3 timed runs, no warm-up; pool is compared with base's first run (identical column), --check marks a mismatch.
# One bench lock per thread count, so other timings can queue in between. About 10-15 min of lock in all.
#
# Usage (on cmlab-pc, in tmux): bash scripts/sweep_cpu_scaling.sh
# Environment: CPU (default code/cpu/fps_cpu), DATA_DIR (default data), OUT (default results/E5), REPS (default 3),
#              M (default 1024), K (default 256), PARTS ("strong weak" by default), LOCK (default /tmp/pp/bench.lock),
#              PCORES (default 0,2,...,14), ECORES (default 16-27), ETHREADS (CPUs in ECORES, default 12),
#              STRONG_DATA (default sift-128-euclidean)
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
CPU=${CPU:-$root/code/cpu/fps_cpu}
DATA_DIR=${DATA_DIR:-$root/data}
OUT=${OUT:-$root/results/E5}
REPS=${REPS:-3}
M=${M:-1024}
K=${K:-256}
PARTS=${PARTS:-strong weak}
LOCK=${LOCK:-/tmp/pp/bench.lock}
PCORES=${PCORES:-0,2,4,6,8,10,12,14}
ECORES=${ECORES:-16-27}
ETHREADS=${ETHREADS:-12}
STRONG_DATA=${STRONG_DATA:-sift-128-euclidean}
stamp=$(date +%m%d-%H%M)
mkdir -p "$OUT" "$(dirname "$LOCK")"
touch "$LOCK" 2>/dev/null || true
IFS=, read -ra P <<<"$PCORES"

fail=0
run() {  # run <label> <cpu list> <threads> <device> <csv> <input args...>
  local label=$1 cpus=$2 t=$3 dev=$4 csv=$5
  shift 5
  echo "== $(date +%T) $label: $t threads on CPUs $cpus, waiting for the lock"
  if ! OMP_NUM_THREADS=$t flock "$LOCK" taskset -c "$cpus" "$CPU" "$@" --M "$M" --methods base,pool --K "$K" \
      --reps "$REPS" --warmup 0 --device "$dev" --check --csv "$csv"; then
    echo "FAIL  $label t=$t"; fail=$((fail + 1))
  fi
}
first() { local IFS=,; echo "${P[*]:0:$1}"; }  # the first n P-cores, comma-separated
counts=""; for t in 1 2 4 8; do [ "$t" -le "${#P[@]}" ] && counts="$counts $t"; done

for part in $PARTS; do
  case $part in
    strong)
      csv=$OUT/$STRONG_DATA-strong-$stamp.csv
      for t in $counts; do
        run "strong $STRONG_DATA" "$(first "$t")" "$t" i7-14700-P "$csv" --data "$DATA_DIR/$STRONG_DATA.bin"
      done
      run "strong $STRONG_DATA" "$PCORES,$ECORES" $((${#P[@]} + ETHREADS)) i7-14700-PE "$csv" --data "$DATA_DIR/$STRONG_DATA.bin"
      ;;
    weak)
      csv=$OUT/synth-clu-weak-$stamp.csv
      for t in $counts; do
        run "weak clu N=$((125000 * t))" "$(first "$t")" "$t" i7-14700-P "$csv" --synth "clu,$((125000 * t)),128,1"
      done
      ;;
    *) echo "unknown part $part"; exit 2 ;;
  esac
done
echo "== $(date +%T) done: $OUT/*-$stamp.csv, $fail failures"
[ "$fail" = 0 ]
