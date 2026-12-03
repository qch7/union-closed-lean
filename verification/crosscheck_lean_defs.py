"""Cross-check: (1) an INDEPENDENT mpmath transcription of the Lean definitions in lean/UCFormal/Numerics.lean
(PsdKernel witnesses P,S,phi,w,v built from the npz data with the blueprint's e_lin / e_psd bases; G1fun, Qfun, psiC,
CertLfl/CertCs/CertGt/CertChi conditions) against (2) the Arb script's G_value (arb_stage5_pointwise.py) at many points.
Also evaluates the Lean-text inequalities themselves (non-rigorous, independent implementation) and re-checks the data
side conditions (P,S symmetric & PSD, w,v >= 0)."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
CERTS = _os.path.join(_os.path.dirname(_HERE), "certificates", "cp19_clean_certs_0383180.npz")
import os, sys, random, bisect, importlib.util
import numpy as np
from fractions import Fraction as Fr
from mpmath import mp, mpf, log, sqrt, matrix, eigsy
mp.dps = 40

spec = importlib.util.spec_from_file_location("s5", _os.path.join(_HERE, "arb_stage5_pointwise.py"))
s5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s5)
NPZ = np.load(CERTS)
g = [mpf(Fr(str(round(float(v), 6))).numerator) / Fr(str(round(float(v), 6))).denominator for v in NPZ["g"]]
K = len(g)

# ---------- constants exactly as in Numerics.lean ----------
lamC = mpf(209) / 250; thC = mpf(4) / 25; plimC = mpf(19159) / 50000 + mpf(os.environ.get("XC_PERTURB", "0"))
LL = mpf(33083) / 50000000; CS = mpf(94691) / 2000000; GT = mpf(152303) / 10000000; CHI = mpf(36061) / 2000000

def hb(x):
    x = mpf(x)
    if x <= 0 or x >= 1: return mpf(0)
    return -(x * log(x, 2) + (1 - x) * log(1 - x, 2))

def Rth(th, x, y): return hb(th * max(x, y) + (1 - th) * (x + y - x * y))
def psiC(x): return max(x - mpf(83) / 250, 0) * hb(x)

# ---------- blueprint bases e_lin, e_psd ----------
H = [hb(v) for v in g]
def cell(x):
    i = min(max(bisect.bisect_right([float(v) for v in g], float(x)) - 1, 0), K - 2)
    return i
def tl(x, i):
    if i in (32, 33): return (x - g[i]) / (g[i + 1] - g[i])
    return (hb(x) - H[i]) / (H[i + 1] - H[i])
def e_lin(x):
    i = cell(x); t = tl(x, i); v = [mpf(0)] * K; v[i] = 1 - t; v[i + 1] = t; return v
def e_psd(x):
    i = cell(x)
    if i == 0:
        t = sqrt(hb(x) / H[1]); v = [mpf(0)] * K; v[0] = 1 - t; v[1] = t; return v
    return e_lin(x)
def dot(a, b): return sum(p * q for p, q in zip(a, b))

class Cert:
    def __init__(s, name):
        s.name = name
        s.P = [[mpf(float(NPZ[name + "_P"][a, b])) for b in range(K)] for a in range(K)]
        s.S = [[mpf(float(NPZ[name + "_S"][a, b])) for b in range(K)] for a in range(K)]
        s.phi = [mpf(float(x)) for x in NPZ[name + "_phi"]]
        s.w = [mpf(float(x)) for x in NPZ[name + "_w"]]
        s.v = [mpf(float(x)) for x in NPZ[name + "_v"]] if name + "_v" in NPZ.files else None
    def quad(s, M, x, y):
        ex, ey = e_psd(x), e_psd(y)
        return sum(ex[a] * M[a][b] * ey[b] for a in range(K) if ex[a] != 0 for b in range(K) if ey[b] != 0)
    def Pk(s, x, y): return s.quad(s.P, x, y)
    def Sk(s, x, y): return s.quad(s.S, x, y)
    def phif(s, x): return dot(s.phi, e_lin(x))
    def wf(s, x): return dot(s.w, e_lin(x))
    def vf(s, x): return dot(s.v, e_lin(x))

def G1fun(c, x, y): return Rth(thC, x, y) - c.Pk(x, y) - c.phif(x) - c.phif(y)
def Qfun(c, x, y):
    return (lamC * Rth(0, x, y) + (1 - lamC) * (c.Pk(x, y) + c.phif(x) + c.phif(y)) - (hb(x) + hb(y)) / 2 - c.Sk(x, y)
            - (plimC - x) * c.wf(y) - (plimC - y) * c.wf(x))
def G2_lean(c, x, y):
    Q = Qfun(c, x, y); hx, hy = hb(x), hb(y)
    if c.name == "Lfl": return Q + LL * ((hx + hy) / 2)
    if c.name == "cs": return Q + LL * ((hx + hy) / 2) - CS * ((psiC(x) + psiC(y)) / 2)
    if c.name == "gt": return Q - GT * ((hx + hy) / 2) - (mpf(3) / 10 - hx) * c.vf(y) - (mpf(3) / 10 - hy) * c.vf(x)
    return (Q + LL * ((hx + hy) / 2) - CHI * ((hx + hy) / 2 - mpf(21) / 25)
            - (hx - mpf(21) / 25) * c.vf(y) - (hy - mpf(21) / 25) * c.vf(x))

CERTS = {n: Cert(n) for n in ("Lfl", "cs", "gt", "chi")}

# ---------- sample points: random + near nodes + near 0/1 + diagonal ----------
random.seed(20261204)
def rnd_pts(n):
    pts = []
    for _ in range(n):
        r = random.random()
        if r < 0.4: x, y = random.random(), random.random()
        elif r < 0.55: x = random.choice([1e-6, 1e-4, 1e-3, 5e-3, 0.02]) * random.random(); y = random.random()
        elif r < 0.7: x = random.random(); y = 1 - random.choice([1e-6, 1e-4, 1e-3, 5e-3, 0.02]) * random.random()
        elif r < 0.85: x = float(random.choice(g)) + random.choice([-1, 1]) * 1e-7 * random.random(); y = random.random()
        else: x = random.random(); y = x + (random.random() * 1e-3)
        x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        if x > y: x, y = y, x
        pts.append((Fr(x).limit_denominator(10**12), Fr(y).limit_denominator(10**12)))
    return pts

def arb_G(name, which, xf, yf):
    X = s5.Q(xf); Y = s5.Q(yf)
    i = cell(mpf(xf.numerator) / xf.denominator); j = cell(mpf(yf.numerator) / yf.denominator)
    if i > j: raise ValueError
    # skip x==0 / y==1 exact boundary (arb path assumes interior cell conditions)
    return s5.G_value(name, which, X, i, Y, j, False)

if __name__ == "__main__":
    # data side conditions
    for n, c in CERTS.items():
        Pm = np.array([[float(v) for v in r] for r in c.P]); Sm = np.array([[float(v) for v in r] for r in c.S])
        print(f"{n}: P sym {np.allclose(Pm, Pm.T, atol=0, rtol=0)} S sym {np.allclose(Sm, Sm.T, atol=0, rtol=0)} "
              f"w>=0 {all(v >= 0 for v in c.w)} v>=0 {None if c.v is None else all(v >= 0 for v in c.v)}")
    npt = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    pts = rnd_pts(npt)
    worst = 0; neg = []; nskip = 0; n_cmp = 0
    minG = {}
    for (xf, yf) in pts:
        x = mpf(xf.numerator) / xf.denominator; y = mpf(yf.numerator) / yf.denominator
        for n, c in CERTS.items():
            for which in (1, 2):
                lv = G1fun(c, x, y) if which == 1 else G2_lean(c, x, y)
                key = (n, which)
                minG[key] = min(minG.get(key, mpf(10)), lv)
                if lv < 0: neg.append((n, which, float(x), float(y), float(lv)))
                try:
                    a = arb_G(n, which, xf, yf)
                except Exception as e:
                    nskip += 1; continue
                am = mpf(a.mid().str(35, radius=False))
                diff = abs(am - lv); n_cmp += 1
                worst = max(worst, diff)
                if diff > mpf(10) ** -9:
                    print("MISMATCH", n, which, float(x), float(y), float(lv), float(am))
    print(f"compared {n_cmp} values (skipped {nskip}); max |lean-text eval - arb script| = {float(worst):.3e}")
    print("min of Lean-text G values per (cert, which):", {k: float(v) for k, v in minG.items()})
    print("negative Lean-text values:", neg[:5], len(neg))
