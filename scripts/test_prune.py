"""Check the FP32 pruning regression. Usage: python3 scripts/test_prune.py CPU [GPU]"""
import argparse
from fractions import Fraction
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

HEADER = Path(__file__).resolve().parent.parent / "code" / "prune_prefix.h"


def check_bound(header=HEADER):
    """Check, in exact rational arithmetic, the error bound that lets prune_prefix.h skip without a probe.

    Claim (proof in code/cpu/README.md): x, c_a, c finite FP32 vectors of dimension D <= PRUNE_MAX_DIMS;
    d = s(x, c_a) >= PRUNE_MIN_DISTANCE, where s is the reference sum (fmaf over k = 0..D-1); q = the computed
    |c_a - c|^2 in any summation order (at most D + 18 roundings on any term's path, at most D + 24 operations);
    q > fl(fl(4 d) * PRUNE_MARGIN). Then s(x, c) >= d, so the reference would not update d.
    With u = 2^-24, lam = 2^-149 (no flush-to-zero), and real distances A = |x - c_a|, B = |x - c|, C = |c_a - c|:
      d >= g A^2 - eA,  q <= h C^2 + eC,  fl(4 d m) >= 4 d m (1 - u),  s(x, c) >= g B^2 - eB,  B >= C - A,
    with g = (1-u)^(D+2), h = (1+u)^(D+18), eA = eB = D lam / 2, eC = 2 (D + 16) lam. Dividing by d >= T:
      A^2 <= d Q, C^2 > d P, and s(x, c) >= d (g (sqrt P - sqrt Q)^2 - eB / T) >= d
    iff sqrt P >= sqrt Q + sqrt R, R = (1 + eB / T) / g; squared: P - Q - R >= 0 and (P - Q - R)^2 >= 4 Q R.
    Every term only gets worse as D grows, so D = PRUNE_MAX_DIMS covers all smaller D.
    """
    text = header.read_text()
    margin = re.search(r"#define PRUNE_MARGIN ([0-9.]+)f", text).group(1)
    min_dist = re.search(r"#define PRUNE_MIN_DISTANCE (0x[0-9a-fp+-]+)f", text).group(1)
    dims = int(re.search(r"#define PRUNE_MAX_DIMS (\d+)", text).group(1))
    m = Fraction(struct.unpack("f", struct.pack("f", float(margin)))[0])
    T = Fraction(float.fromhex(min_dist))
    assert T >= Fraction(1, 2 ** 124), "4 d must stay a normal number"
    u, lam = Fraction(1, 2 ** 24), Fraction(1, 2 ** 149)
    g, h = (1 - u) ** (dims + 2), (1 + u) ** (dims + 18)
    e_ab, e_c = dims * lam / 2, 2 * (dims + 16) * lam
    P = (4 * m * (1 - u) - e_c / T) / h
    Q = (1 + e_ab / T) / g
    R = (1 + e_ab / T) / g
    slack = P - Q - R
    if not (slack >= 0 and slack * slack >= 4 * Q * R):
        raise AssertionError(f"error bound fails for D = {dims}, margin {margin}, d >= {min_dist}")
    return dims, float(slack * slack / (4 * Q * R)) - 1


def check_case(work, cpu, gpu, extra_centers):
    # s*s is exactly halfway between 0 and the smallest positive FP32 value.
    s = 2.0 ** -75
    dims = 5 + extra_centers
    rows = [[0.0] * dims]
    for j in range(extra_centers):
        point = [0.0] * dims
        point[5 + j] = 32 * s
        rows.append(point)
    rows.extend([head + [0.0] * extra_centers for head in (
        [2 * s] * 5, [s, s, s, s, 2 * s], [0, 0, 0, 0, -2 * s])])
    # The middle of the final three points must update to zero. Its rival wins.
    expected = [*range(extra_centers + 2), extra_centers + 3]
    data = work / "points.bin"
    seq = work / "picks"
    with data.open("wb") as f:
        f.write(struct.pack("=ii", len(rows), dims))
        for col in zip(*rows):
            f.write(struct.pack(f"={len(rows)}f", *col))

    def check(exe, args):
        seq.unlink(missing_ok=True)
        cmd = [exe, "--data", str(data), "--M", str(len(expected)), "--reps", "1",
               "--seq-out", str(seq), *args]
        res = subprocess.run(cmd, capture_output=True, text=True,
                             env=dict(os.environ, OMP_NUM_THREADS="2"))
        if res.returncode:
            raise RuntimeError(f"{cmd}: {res.stderr}")
        picks = list(map(int, seq.read_text().split()))
        if picks != expected:
            raise AssertionError(f"{cmd}: expected {expected}, got {picks}")

    for method in ("serial", "prune"):
        check(cpu, ["--methods", method, "--ref", "none", "--warmup", "0"])
    if gpu:
        for reorder in ([], ["--reorder", "1"]):
            check(gpu, ["--method", "prune", *reorder])
            for kernel in ("smem", "gmem"):
                for bt in (16, 32, 64):
                    check(gpu, ["--method", "pool+prune", "--K", str(extra_centers + 1),
                                "--BT", str(bt), "--flush", kernel, *reorder])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu")
    parser.add_argument("gpu", nargs="?")
    args = parser.parse_args()
    dims, rel = check_bound()
    print(f"Pruning error bound holds for D <= {dims} (relative slack {rel:.2e}).")
    with tempfile.TemporaryDirectory() as tmp:
        check_case(Path(tmp), args.cpu, args.gpu, 0)
        # The 66-center batch ends in a two-center tile at every supported BT.
        check_case(Path(tmp), args.cpu, args.gpu, 65)
    print("Pruning underflow and partial-tile regression cases passed.")
