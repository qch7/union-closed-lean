"""PSD certificates checkable by exact rational arithmetic (for the Lean kernel):
   M = L D L^T + N,  L unit lower triangular (dyadic, rounded), D >= 0 diagonal (dyadic), N := M - L D L^T exact,
   N symmetric with N_ii >= sum_{j != i} |N_ij|  (diagonally dominant => PSD via a sum of squares).
   Then x^T M x = sum_k D_k (L^T x)_k^2 + x^T N x >= 0."""
import os as _os
import numpy as np
from fractions import Fraction as Fr
import sys, json
d = np.load(_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "certificates", "cp19_clean_certs_0383180.npz"))
BITS = int(sys.argv[1]) if len(sys.argv) > 1 else 64


def rnd(x):  # round a float to a dyadic with BITS fractional bits
    return Fr(round(x * 2 ** BITS), 2 ** BITS)


def cert(Mf, shrink):
    n = Mf.shape[0]
    M = [[Fr(float(Mf[i, j])) for j in range(n)] for i in range(n)]
    assert all(M[i][j] == M[j][i] for i in range(n) for j in range(n))
    # float LDL^T of the slightly shrunk matrix (to leave room on the diagonal)
    A = Mf.astype(float).copy() - shrink * np.diag(np.diag(Mf))
    L = np.eye(n); D = np.zeros(n)
    for k in range(n):
        D[k] = A[k, k] - sum(L[k, m] ** 2 * D[m] for m in range(k))
        if D[k] <= 1e-30:
            D[k] = 0.0
        for i in range(k + 1, n):
            if D[k] > 0:
                L[i, k] = (A[i, k] - sum(L[i, m] * L[k, m] * D[m] for m in range(k))) / D[k]
    Lq = [[(Fr(1) if i == j else (rnd(L[i, j]) if j < i else Fr(0))) for j in range(n)] for i in range(n)]
    Dq = [max(Fr(0), rnd(D[k])) for k in range(n)]
    N = [[M[i][j] - sum(Lq[i][k] * Dq[k] * Lq[j][k] for k in range(n)) for j in range(n)] for i in range(n)]
    slack = [N[i][i] - sum(abs(N[i][j]) for j in range(n) if j != i) for i in range(n)]
    zero_rows = [i for i in range(n) if all(M[i][j] == 0 for j in range(n))]
    return min(slack), min(float(D[k]) for k in range(n) if D[k] > 0), zero_rows


for nm in ["Lfl", "cs", "gt", "chi"]:
    for key in ["P", "S"]:
        Mf = d[f"{nm}_{key}"]
        best = None
        for shrink in [1e-6, 1e-8, 1e-10, 1e-12, 0.0]:
            s, dmin, zr = cert(Mf, shrink)
            if best is None or s > best[0]:
                best = (s, shrink, dmin, zr)
            if s >= 0:
                break
        print(f"{nm}_{key}: min slack {float(best[0]):.3e} (shrink {best[1]}), min pivot {best[2]:.3e}, zero rows {best[3]}", flush=True)
