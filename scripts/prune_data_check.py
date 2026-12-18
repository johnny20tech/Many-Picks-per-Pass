# Exact check that the certified pruning rule (code/prune_prefix.h) makes the same decisions as the plain Voronoi
# test on a data set: no two points may have a reference squared distance s in (0, 2^-100), and D <= 4096.
#
# s(x, c): s_0 = 0, s_k = fmaf(t_k, t_k, s_{k-1}), t_k = fl(x_k - c_k). Round-to-nearest is monotone and s_{k-1} >= 0,
# so s >= RN(t_k^2) for every k. If s < 2^-100 then every |t_k| < 2^-50, hence |x_k - c_k| < 2^-50. Floats with
# |v| >= 2^-26 are multiples of 2^-49, and the largest float below 2^-26 is 2^-26 - 2^-50, so x_k != c_k with
# |x_k - c_k| < 2^-50 forces |x_k|, |c_k| < 2^-26. So zeroing every |v| < 2^-26 makes x and c equal. If zeroing merges
# no two distinct rows, every s between two points is 0 or >= 2^-100. Every d_i is such an s (to the point's assigned
# center, itself a data point) or +inf, so with D <= 4096 the rule either skips by the error bound (d_i >= 2^-100),
# probes at d_i = 0 and succeeds at once (as the plain test would skip), or makes no skip at all (d_i = +inf).
#
# Usage: ~/.venvs/pp/bin/python scripts/prune_data_check.py data/*.bin
import sys

import numpy as np

TINY = np.float32(2.0**-26)

for path in sys.argv[1:]:
    N, D = (int(v) for v in np.fromfile(path, dtype=np.int32, count=2))
    X = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(D, N))  # column-major: X[k, i]
    finite, tiny, min_nz = True, 0, np.inf
    for k0 in range(0, D, 32):
        a = np.abs(np.asarray(X[k0:k0 + 32]))
        finite &= bool(np.isfinite(a).all())
        tiny += int(((a > 0) & (a < TINY)).sum())
        nz = a[a > 0]
        if nz.size:
            min_nz = min(min_nz, float(nz.min()))
    if tiny == 0:
        merged = 0  # zeroing changes nothing
    else:
        rows = np.ascontiguousarray(np.asarray(X).T) + np.float32(0)  # -0 -> +0
        zeroed = np.where(np.abs(rows) < TINY, np.float32(0), rows) + np.float32(0)
        void = lambda A: A.view(np.dtype((np.void, 4 * D))).ravel()
        merged = np.unique(void(rows)).size - np.unique(void(zeroed)).size
    ok = finite and D <= 4096 and merged == 0
    print(f"{path.split('/')[-1]:30s} N={N} D={D} finite={finite} min|x|>0={min_nz:.3g} (2^{np.log2(min_nz):.1f}) "
          f"coords below 2^-26: {tiny}, rows merged by zeroing them: {merged} -> "
          f"{'OK: no distance in (0, 2^-100)' if ok else 'NOT SHOWN'}")
    if not ok:
        sys.exit(1)
