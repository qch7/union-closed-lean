"""Arb rigorous check: P_r, S_r are positive semidefinite (as stored in cp19_clean_certs_0383180.npz) and
the vectors w_r, v_r are >= 0.   Method: the stored floats are exact dyadic rationals -> exact arb matrices.
Zero rows/columns are removed (a PSD matrix with a zero diagonal entry has a zero row/column); the remaining
principal submatrix is certified positive definite by a Cholesky factorisation in ball arithmetic (all pivots > 0
rigorously).  Symmetry is checked exactly.
"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
CERTS = _os.path.join(_os.path.dirname(_HERE), "certificates", "cp19_clean_certs_0383180.npz")
import numpy as np
from flint import arb, arb_mat, ctx

ctx.prec = 200
d = np.load(CERTS)


def to_arb(x):
    return arb(float(x))      # exact conversion of a double


def chol_pd(M):
    """rigorous Cholesky of an arb matrix given as a list of lists; returns min pivot lower bound (>0) or None."""
    n = len(M)
    Lm = [[arb(0)] * n for _ in range(n)]
    minpiv = None
    for i in range(n):
        for j in range(i + 1):
            s = M[i][j]
            for k in range(j):
                s -= Lm[i][k] * Lm[j][k]
            if i == j:
                if not (s.lower() > 0):
                    return None
                Lm[i][i] = s.sqrt()
                lb = s.lower()
                minpiv = lb if minpiv is None or lb < minpiv else minpiv
            else:
                Lm[i][j] = s / Lm[j][j]
    return minpiv


all_ok = True
for r in ("Lfl", "cs", "gt", "chi"):
    for nm in ("P", "S"):
        M = d[f"{r}_{nm}"]
        sym = np.array_equal(M, M.T)
        nz = [i for i in range(M.shape[0]) if np.any(M[i] != 0)]
        zero_ok = all(M[i, i] == 0 and not np.any(M[i]) and not np.any(M[:, i]) for i in range(M.shape[0]) if i not in nz)
        sub = [[to_arb(M[i, j]) for j in nz] for i in nz]
        piv = chol_pd(sub)
        ok = sym and zero_ok and piv is not None
        all_ok &= ok
        print(f"{r:>3}_{nm}: symmetric={sym}  zero-rows removed={M.shape[0]-len(nz)}  "
              f"Cholesky min pivot (rigorous lower bound) = {piv.str(5) if piv is not None else 'FAILED'}   -> PSD {'OK' if ok else 'NOT CERTIFIED'}")
    for vn in ("w", "v"):
        key = f"{r}_{vn}"
        if key in d.files:
            vec = d[key]
            okv = bool(np.all(vec >= 0))
            all_ok &= okv
            print(f"{r:>3}_{vn}: all entries >= 0 : {okv}   (min = {vec.min():.3e})")
print("\nALL PSD / SIGN CHECKS CERTIFIED:", all_ok)
