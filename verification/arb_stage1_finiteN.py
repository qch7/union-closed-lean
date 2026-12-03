"""Arb (python-flint) re-verification, stage 1: Lemma L4.1 dual certificates D_N for the finite-N constraint system.

* Inputs are EXACT rationals (Fractions); every check is done in rigorous ball arithmetic (arb, 300 bits).
* A certificate D_N is accepted only if  C_B(N) >= 0  and  Margin(N) = Const(N) + Hmax * M(N) > 0
  with *rigorous lower bounds* (the arb lower endpoint is > 0).
* Witness source 1: the explicit analytic dual of Blueprint 4.3 instantiated at N.
* Witness source 2 (fallback): LP duals from HiGHS, rationalised; HiGHS is NOT trusted, only its output is re-checked.
Run with the venv python:  python arb_stage1_finiteN.py   (needs python-flint) [Nmax] [spot-check list]
"""
import sys, math, time
from fractions import Fraction as Fr
import numpy as np
from flint import arb, ctx

ctx.prec = 300

# ---- exact rational constants (Blueprint 0.2) ---------------------------------------------------
c42 = Fr(382885259, 10**9); t0 = Fr(83, 250); delta = Fr(3, 10); Hc = Fr(21, 25)
Lfl = Fr(33083, 50_000_000); cs = Fr(94691, 2_000_000); gt = Fr(152303, 10_000_000); chi = Fr(36061, 2_000_000)
Hmax = Fr(480129, 500000)
p_lim = Fr(19159, 50000)

aA0 = Fr(964636, 10**6); aB0 = Fr(35364, 10**6)
tA = Fr(4174739, 10**7); tB1 = Fr(666112, 10**7); tB2 = Fr(2905759, 10**7)
Cbase = Fr(-797830, 10**9)
kappaA = (c42 - t0) * aA0 * cs
NWF = [(Fr(138322, 10**9), Fr(221, 600), Fr(184, 600)), (Fr(53195, 10**9), Fr(233, 600), Fr(196, 600)),
       (Fr(114711, 10**9), Fr(245, 600), Fr(208, 600)), (Fr(87027, 10**9), Fr(245, 600), Fr(221, 600)),
       (Fr(111819, 10**9), Fr(257, 600), Fr(233, 600)), (Fr(89106, 10**9), Fr(269, 600), Fr(245, 600))]


def A(q):
    q = Fr(q)
    return arb(q.numerator) / arb(q.denominator)


def lo_fr(x, grid=10**15):
    """rational lower bound of an arb ball, rounded DOWN to a 1/grid lattice (exact Fraction)."""
    m, e = x.lower().mid().man_exp()
    v = Fr(int(m)) * (Fr(2) ** int(e))
    return Fr(math.floor(v * grid), grid)


def c_lower(N, m, k):
    """rational lower bound for 1-(1-k/N)^(N/m)  (rigorous via arb)."""
    base = A(Fr(N - k, N))
    c = 1 - (base.log() * A(Fr(N, m))).exp()
    return max(Fr(0), lo_fr(c))


# ---- Lemma L4.1 checker -------------------------------------------------------------------------
def check_dual(N, aA, aB, nu0, nwf, uA, uB):
    """nwf: list of (nu, m, k, c_lo) with exact Fractions; uA,uB: lists of N Fractions.
    returns (C_B_lower_bound, margin_lower_bound) as python floats (lower endpoints) and a bool 'accepted'."""
    assert all(x >= 0 for x in (aA, aB, nu0))
    capA = aA * cs; capB = aB * chi
    assert all(0 <= u <= capA for u in uA) and all(0 <= u <= capB for u in uB)
    for (nu, m, k, cl) in nwf:
        assert nu >= 0 and 1 <= m <= N - 1 and 1 <= k <= N - 1 and cl >= 0
    asum = A(aA + aB)
    # C_B
    s = arb(0)
    for k in range(N):
        if uA[k] != 0:
            s += A(uA[k]) / (N - k)
    CB = asum * A(gt) - A(1 - c42) * s
    # Const
    sumuB = arb(0)
    for u in uB:
        if u != 0:
            sumuB += A(u)
    const = A(nu0 * delta)
    for (nu, m, k, cl) in nwf:
        const += A(nu) * A(Fr(N - k, N)) * A(delta)
    const -= A(Hc) * sumuB / N
    # W_j and prefix sums
    nusum = A(nu0) + sum((A(nu) for (nu, _, _, _) in nwf), arb(0))
    base = -asum * A(Lfl) - nusum
    add_at = [arb(0)] * N
    # c_lo * nu added for j < m  -> build with difference array
    diff = [arb(0)] * (N + 1)
    for (nu, m, k, cl) in nwf:
        v = A(nu) * A(cl)
        diff[0] += v
        diff[m] -= v
    run = arb(0); runA = arb(0); pref = arb(0); minpref = arb(0)
    for j in range(N):
        run += diff[j]
        if uA[j] != 0:
            runA += A(uA[j]) / (N - j)
        W = base + run + A(c42 - t0) * runA + A(uB[j])
        pref += W
        # keep the *lowest* possible prefix (lower endpoint) for a rigorous M bound
        if pref.lower() < minpref.lower():
            minpref = pref
    M = minpref / N                       # <= 0
    margin = const + A(Hmax) * M
    CBlo = float(CB.lower()); mlo = float(margin.lower())
    return CBlo, mlo, (CBlo >= 0 and mlo > 0)


# ---- witness 1: analytic dual of Blueprint 4.3 --------------------------------------------------
def analytic_witness(N):
    KA = (tA * N).__floor__(); theta = tA * N - KA
    capA = aA0 * cs; capB = aB0 * chi
    uA = [capA if k < KA else (theta * capA if k == KA else Fr(0)) for k in range(N)]
    uB = []
    for k in range(N):
        t = Fr(k + 1, N)
        if t <= tB1:
            val = capB
        elif t < tB2:
            tt = A(t)
            val = lo_fr(A(-Cbase) - A(kappaA) * (-(1 - tt).log()))
            val = min(max(val, Fr(0)), capB)
        else:
            val = Fr(0)
        uB.append(val)
    nwf = []
    for (nu, x, y) in NWF:
        m = (y * N).__floor__(); k = (x * N).__floor__()
        if 1 <= m <= N - 1 and 1 <= k <= N - 1:
            nwf.append((nu, m, k, c_lower(N, m, k)))
    return aA0, aB0, Fr(0), nwf, uA, uB


# ---- witness 2: LP duals (not trusted) ----------------------------------------------------------
def lp_witness(N, nsub=50):
    from scipy.optimize import linprog
    c42f, t0f, df, Hcf = float(c42), float(t0), float(delta), float(Hc)
    nv = 3 * N + 2; iq, ir, iB, it = N, 2 * N, 3 * N, 3 * N + 1
    rows, b, tags = [], [], []
    for k in range(N - 1):
        r = np.zeros(nv); r[k + 1] = 1; r[k] = -1; rows.append(r); b.append(0); tags.append(("mono",))
    r = np.zeros(nv); r[:N] = -1 / N; rows.append(r); b.append(-df); tags.append(("delta",))
    if N >= 2:
        ks = list(range(1, N)) if N <= 60 else sorted(set(np.round(np.linspace(1, N - 1, nsub)).astype(int).tolist()))
        for m in ks:
            for k in ks:
                cN = 1 - (1 - k / N) ** (N / m)
                r = np.zeros(nv); r[:N] = -1 / N; r[:m] += cN / N
                rows.append(r); b.append(-(1 - k / N) * df); tags.append(("nwf", m, k))
    for k in range(N):
        r = np.zeros(nv); r[k:N] = (c42f - t0f) / (N - k); r[iq + k] = -1; r[iB] = -(1 - c42f) * N / (N - k)
        rows.append(r); b.append(0); tags.append(("thm47", k))
    for k in range(N):
        r = np.zeros(nv); r[k] = 1; r[ir + k] = -1; rows.append(r); b.append(Hcf); tags.append(("chi", k))
    r = np.zeros(nv); r[:N] = -float(Lfl) / N; r[iq:iq + N] = float(cs) / N; r[iB] = float(gt); r[it] = -1
    rows.append(r); b.append(0); tags.append(("sumA",))
    r = np.zeros(nv); r[:N] = -float(Lfl) / N; r[ir:ir + N] = float(chi) / N; r[iB] = float(gt); r[it] = -1
    rows.append(r); b.append(0); tags.append(("sumB",))
    c = np.zeros(nv); c[it] = 1
    bounds = [(0, float(Hmax))] * N + [(0, None)] * (2 * N + 1) + [(None, None)]
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(b), bounds=bounds, method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    assert res.success
    du = np.maximum(-res.ineqlin.marginals, 0.0)

    def rat(x, den=10**13):
        return Fr(float(x)).limit_denominator(den)
    get = lambda name: [du[i] for i, t in enumerate(tags) if t[0] == name]
    aA = rat(get("sumA")[0]); aB = rat(get("sumB")[0]); nu0 = rat(get("delta")[0])
    nwf = []
    for i, t in enumerate(tags):
        if t[0] == "nwf" and du[i] > 1e-13:
            nwf.append((rat(du[i]), t[1], t[2], c_lower(N, t[1], t[2])))
    capA = aA * cs; capB = aB * chi
    uA = [min(max(rat(du[i] * N * (1 - 1e-9), 10**15), Fr(0)), capA) for i, t in enumerate(tags) if t[0] == "thm47"]
    uB = [min(max(rat(du[i] * N * (1 - 1e-9), 10**15), Fr(0)), capB) for i, t in enumerate(tags) if t[0] == "chi"]
    return aA, aB, nu0, nwf, uA, uB


def verify_N(N):
    if N >= 2:
        w = analytic_witness(N)
        cb, mg, ok = check_dual(N, *w)
        if ok:
            return "analytic", cb, mg
    w = lp_witness(N)
    cb, mg, ok = check_dual(N, *w)
    return ("lp" if ok else "FAIL"), cb, mg


if __name__ == "__main__":
    # single-point bound of Lemma L3.1:  h(p_lim) < Hmax
    pl = A(p_lim)
    hp = -(pl * pl.log() + (1 - pl) * (1 - pl).log()) / arb(2).log()
    print("h(p_lim) =", hp.str(20), "  Hmax - h(p_lim) lower bound =", (A(Hmax) - hp).lower().str(5), flush=True)
    assert (A(Hmax) - hp).lower() > 0

    Nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 1299
    spots = [int(x) for x in sys.argv[2:]]
    t_start = time.time(); worst = (1e9, None); fails = []; src = {"analytic": 0, "lp": 0}
    for N in range(1, Nmax + 1):
        how, cb, mg = verify_N(N)
        if how == "FAIL":
            fails.append(N); print(f"N={N}: FAIL  C_B={cb:+.3e} margin={mg:+.3e}", flush=True)
        else:
            src[how] += 1
            if mg < worst[0]:
                worst = (mg, N)
        if N % 100 == 0 or N < 5:
            print(f"N={N:5d} via {how:8s} C_B>={cb:+.3e}  margin>={mg:+.3e}   [{time.time()-t_start:.0f}s]", flush=True)
    print(f"\nN=1..{Nmax}: failures={fails}  witnesses {src}  smallest certified margin = {worst[0]:+.4e} at N={worst[1]}", flush=True)
    for N in spots:
        how, cb, mg = verify_N(N)
        print(f"spot N={N}: via {how}  C_B>={cb:+.3e}  margin>={mg:+.3e}", flush=True)
