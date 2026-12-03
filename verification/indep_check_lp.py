"""Independent LP check of the constraint system P_N (Blueprint section 3.4), built from the table, not from the
original verifier.  For each N we solve   min t   s.t. all constraints, with  sumA <= t, sumB <= t.
If the true system (t = 0) is infeasible then the optimum t* must be strictly > 0.
(We use tight HiGHS tolerances; margins are ~1e-7..1e-4 so this is evidence, not a proof.)
For large N we only use a sub-grid of the nwf constraints (fewer constraints => relaxation; if t* > 0 still, fine).
"""
import sys
import numpy as np
from fractions import Fraction
from scipy.optimize import linprog

c42 = 0.382885259; t0 = 0.332; delta = 0.30; Hc = 0.84
Lfl = 0.00066166; cs = 0.0473455; gt = 0.0152303; chi = 0.0180305
Hmax = 480129 / 500000


def solve(N, nsub=40):
    nv = 3 * N + 2
    iq, ir, iB, it = N, 2 * N, 3 * N, 3 * N + 1
    A, b = [], []
    for k in range(N - 1):                      # mono
        r = np.zeros(nv); r[k + 1] = 1; r[k] = -1; A.append(r); b.append(0.0)
    r = np.zeros(nv); r[:N] = -1.0 / N; A.append(r); b.append(-delta)   # delta
    if N >= 2:
        if N <= 60:
            ms = ks = list(range(1, N))
        else:
            ms = ks = sorted(set(np.round(np.linspace(1, N - 1, nsub)).astype(int).tolist()))
        for m in ms:
            for k in ks:
                cN = 1 - (1 - k / N) ** (N / m)
                r = np.zeros(nv); r[:N] = -1.0 / N; r[:m] += cN / N
                A.append(r); b.append(-(1 - k / N) * delta)
    for k in range(N):                          # thm47
        r = np.zeros(nv); r[k:N] = (c42 - t0) / (N - k); r[iq + k] = -1; r[iB] = -(1 - c42) * N / (N - k)
        A.append(r); b.append(0.0)
    for k in range(N):                          # chi
        r = np.zeros(nv); r[k] = 1; r[ir + k] = -1; A.append(r); b.append(Hc)
    r = np.zeros(nv); r[:N] = -Lfl / N; r[iq:iq + N] = cs / N; r[iB] = gt; r[it] = -1; A.append(r); b.append(0.0)   # sumA
    r = np.zeros(nv); r[:N] = -Lfl / N; r[ir:ir + N] = chi / N; r[iB] = gt; r[it] = -1; A.append(r); b.append(0.0)  # sumB
    c = np.zeros(nv); c[it] = 1
    bounds = [(0, Hmax)] * N + [(0, None)] * (2 * N + 1) + [(None, None)]
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    return res


if __name__ == "__main__":
    Ns = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 80, 100, 120, 149, 200, 300, 400, 600, 800, 1000, 1299, 1300, 1500]
    bad = []
    for N in Ns:
        res = solve(N)
        ok = res.success and res.fun > 0
        print(f"N={N:5d}  status={res.status}  t* = {res.fun if res.success else float('nan'):+.4e}   {'OK (infeasible at t=0)' if ok else '<-- NOT CONFIRMED'}")
        sys.stdout.flush()
        if not ok:
            bad.append(N)
    print("not confirmed:", bad)
