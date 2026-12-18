# usage: conv.py in.hdf5 out.bin [angular]; writes int32 N, int32 D, then float32 column-major (X[k*N+i])
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r") as f:
    X = np.asarray(f["train"], dtype=np.float32)
if len(sys.argv) > 3:
    n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1; X /= n
N, D = X.shape
with open(sys.argv[2], "wb") as o:
    np.array([N, D], dtype=np.int32).tofile(o)
    for k0 in range(0, D, 16):
        np.ascontiguousarray(X[:, k0:k0+16].T).tofile(o)
print(sys.argv[2], N, D, "distinct rows:", len(np.unique(X[:200000], axis=0)), "of first", min(N, 200000))
