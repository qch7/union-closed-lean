"""Numerical stress tests (counterexample search, NOT proofs) for every hand-derived elementary inequality used in
arb_stage5/6/7 (see AUDIT_LEMMAS.md).  mpmath, 40 digits; random + adversarial (tiny / near-boundary) inputs."""
import random, sys, importlib.util
from mpmath import mp, mpf, log, sqrt
mp.dps = 40
random.seed(7)
ln2 = log(2)
h = lambda t: mpf(0) if (t <= 0 or t >= 1) else -(t * log(t, 2) + (1 - t) * log(1 - t, 2))
eta = lambda t: mpf(0) if (t <= 0 or t >= 1) else -(t * log(t) + (1 - t) * log(1 - t))
u_ = lambda t: (1 - t) * log(1 / (1 - t))

def rr(lo=0.0, hi=1.0, tiny=0.3):
    r = random.random()
    if r < tiny:
        return mpf(10) ** (-random.uniform(1, 12)) * (hi - lo) + lo
    if r < 2 * tiny:
        return hi - mpf(10) ** (-random.uniform(1, 12)) * (hi - lo)
    return mpf(lo) + (hi - lo) * mpf(random.random())

results = []
def check(name, gen, pred, n=20000, tol=mpf(10) ** -30):
    worst = None; bad = 0
    for _ in range(n):
        args = gen()
        m = pred(*args)          # margin: must be >= -tol
        if worst is None or m < worst[0]: worst = (m, args)
        if m < -tol: bad += 1
    results.append((name, bad, float(worst[0])))
    print(f"{name:<62} counterexamples: {bad:>5}   min margin {float(worst[0]):+.3e}")

g1 = mpf(2) / 1000; g43 = mpf(999) / 1000; theta = mpf(4) / 25; t0 = mpf(83) / 250
L1 = log(1 / g1, 2); L0 = log(1000, 2)

# --- L1..L5 : generic entropy facts (strip bound, stage 6) -------------------------------------------------
check("L1  h(c v) >= c h(v)   (0<=c,v<=1)", lambda: (rr(), rr()), lambda c, v: h(c * v) - c * h(v))
check("L2  h(c v) <= h(v)     (v<=1/2, 0<=c<=1)", lambda: (rr(), rr(0, 0.5)), lambda c, v: h(v) - h(c * v))
v1s = lambda: rr(0, 0.5)
check("L3  v <= h(v)/log2(1/v1)  (0<=v<=v1<1/2)", lambda: (lambda a, b: (min(a, b), max(a, b)))(rr(0, .5), rr(0, .5)),
      lambda v, vv1: h(v) / log(1 / vv1, 2) - v)
check("L4  h increasing on [0,1/2]", lambda: (lambda a, b: (min(a, b), max(a, b)))(rr(0, .5), rr(0, .5)), lambda a, b: h(b) - h(a))
# --- L6 : stage-6 strip bound as a whole -----------------------------------------------------------------------
def strip_formula(c, aH, av, avH, aK, aU, v1, ulo):
    kap_lo = theta + (1 - theta) * ulo
    LL1 = log(1 / v1, 2)
    B = aH
    B += aK * kap_lo if aK >= 0 else aK
    B += aU * ulo if aU >= 0 else aU
    if av < 0: B += av / LL1
    if avH < 0: B += avH * v1
    return c if B >= 0 else c + B * h(v1)
def gen_strip():
    c = mpf(random.uniform(-1, 1)) * mpf(10) ** -random.uniform(0, 8)
    co = lambda: mpf(random.uniform(-1, 1)) * mpf(10) ** -random.uniform(0, 4)
    v1 = rr(1e-6, 0.49, 0.1); ulo = rr(0.05, 1.0, 0.0)
    v = v1 * mpf(random.random()) ** random.choice([1, 3, 8]); u = ulo + (1 - ulo) * mpf(random.random())
    kappa = theta + (1 - theta) * u
    return c, co(), co(), co(), co(), co(), v1, ulo, v, u, kappa
def strip_pred(c, aH, av, avH, aK, aU, v1, ulo, v, u, kappa):
    true = c + aH * h(v) + av * v + avH * v * h(v) + aK * h(kappa * v) + aU * h(u * v)
    return true - strip_formula(c, aH, av, avH, aK, aU, v1, ulo)
check("L6  strip_bound formula <= true singular expression (stage 6)", gen_strip, strip_pred, n=60000)
# --- L7..: stage 7 (0,0) corner entropy bound ---------------------------------------------------------------------
def gen_ab():
    a = rr(0, 0.45, 0.2); b = rr(0, 0.45, 0.2)
    return a, b
check("L7  identity eta(a+b)=eta(a)+eta(b)-z eta(a/z)-[u(a)+u(b)-u(a+b)]", gen_ab,
      lambda a, b: -abs(eta(a + b) - (eta(a) + eta(b) - (a + b) * eta(a / (a + b)) - (u_(a) + u_(b) - u_(a + b)))) if a + b > 0 else mpf(0))
check("L8  0 <= u(a)+u(b)-u(a+b) <= ab/(1-a-b)", gen_ab,
      lambda a, b: min(u_(a) + u_(b) - u_(a + b), a * b / (1 - a - b) - (u_(a) + u_(b) - u_(a + b))), tol=mpf(10) ** -35)
check("L9  corrected: h(a+b) >= h(a)+h(b)-z h(a/z)-ab/((1-z)ln2)", gen_ab,
      lambda a, b: h(a + b) - (h(a) + h(b) - (a + b) * h(a / (a + b)) - a * b / ((1 - a - b) * ln2)) if a + b > 0 else mpf(0))
a_, b_ = mpf('0.01'), mpf('0.01')
viol = h(a_) + h(b_) - (a_ + b_) * h(a_ / (a_ + b_)) - h(a_ + b_)
print(f"L9' ORIGINAL (false) lemma violated at a=b=0.01 by {float(viol):.3e}  (expected ~ab/ln2 = {float(a_*b_/ln2):.3e})")
def gen_xy():
    y = rr(1e-9, float(g1), 0.3); x = y * mpf(random.random()) ** random.choice([1, 2, 5]); return x, y
check("L10 r >= y+(1-theta)(1-g1)x ; s >= y+(1-g1)x  (x<=y<=g1)", gen_xy,
      lambda x, y: min(theta * y + (1 - theta) * (x + y - x * y) - (y + (1 - theta) * (1 - g1) * x),
                       (x + y - x * y) - (y + (1 - g1) * x)))
check("L11 x/y <= h(x)/h(y)   (0<x<=y<=1/2)", lambda: (lambda x, y: (x, y))(*gen_xy()), lambda x, y: h(x) / h(y) - x / y if x > 0 else mpf(0))
check("L12 y <= h(y)/L1 (y<=g1);  u <= h(u)/L0 (u<=1-g43)", lambda: (rr(1e-12, float(g1), .3), rr(1e-12, float(1 - g43), .3)),
      lambda y, uu: min(h(y) / L1 - y, h(uu) / L0 - uu))
check("L13 phi(q)=(1+kq)h(1/(1+kq)) increasing in q on [0,1]", lambda: (lambda a, b: (min(a, b), max(a, b), rr(0.01, 1.0, 0)))(rr(), rr()),
      lambda q1, q2, k: (1 + k * q2) * h(1 / (1 + k * q2)) - (1 + k * q1) * h(1 / (1 + k * q1)))
# --- full chain for the (0,0) corner: pointwise lower bounds for h(s), h(r) ---------------------------------------
HG1 = h(g1)
def chain(x, y, kap, which):
    tx = sqrt(h(x) / HG1); ty = sqrt(h(y) / HG1); t = tx / ty; s = ty
    E = kap * HG1 ** 2 / (L1 ** 2 * (1 - 2 * g1) * ln2)
    kk = lambda q: (1 + kap * q) * h(1 / (1 + kap * q))
    lb = h(y) + kap * h(x) - h(y) / L1 * kk(t * t) - E * t * t * s ** 4
    return lb
def chain_pred(x, y):
    s_ = x + y - x * y; r_ = theta * y + (1 - theta) * s_
    kr = (1 - theta) * (1 - g1); ks = 1 - g1
    return min(h(r_) - chain(x, y, kr, 1), h(s_) - chain(x, y, ks, 2))
check("L14 (0,0) chain: h(r)>=LB_r, h(s)>=LB_s with both losses", gen_xy, lambda x, y: chain_pred(x, y) if x > 0 else mpf(0), n=30000)
# --- (43,43) corner replacements -----------------------------------------------------------------------------------
check("L15 h(kappa v) >= theta h(v)  (kappa=theta+(1-theta)u >= theta)", lambda: (rr(0, 1), rr(1e-12, 0.001, .3)),
      lambda uu, v: h((theta + (1 - theta) * uu) * v) - theta * h(v))
check("L16 psi(x)=(x-t0)h(x) <= (1-t0)h(x)   (t0<=x<=1)", lambda: (rr(float(t0), 1.0),), lambda x: (1 - t0) * h(x) - (x - t0) * h(x))
print()
tot_bad = sum(r[1] for r in results)
print("TOTAL counterexamples over all numerically-testable lemmas:", tot_bad)
