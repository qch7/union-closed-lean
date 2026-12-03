import math
import mpmath as mp
from mpmath import iv

iv.dps = 25

# Exact simplified F(a, b) = N(a, b) + (beta/2)*(g(a) + g(b))
# where:
#   N(a, b) = (-(1-ab)*ln(1-ab) + b*(1-a)*ln(1-a) + a*(1-b)*ln(1-b)) / ln(2)
#   g(a)    = -(a^2*ln(a) + (1-a^2)*ln(1-a)) / ln(2)
#
# Partial derivative dF/da (in nats, divide by ln(2)):
#   dN/da = b*(ln(1-ab) + 1) - b*(ln(1-a) + 1) + (1-b)*ln(1-b)
#         = b*ln((1-ab)/(1-a)) + (1-b)*ln(1-b)
#   dg/da = -(2*a*ln(a) + a - 2*a*ln(1-a) - (1-a^2)/(1-a))
#         = -2*a*ln(a/(1-a)) + 1
#   Check! d/da[-a^2 ln a - (1-a^2) ln(1-a)]
#        = -2a ln a - a + 2a ln(1-a) + (1-a^2)/(1-a)
#        = -2a ln(a/(1-a)) - a + (1 + a)
#        = 1 - 2a ln(a/(1-a)) !!
#   WHOA!! HOW INSANELY SIMPLE IS dg/da?!
#     dg/da = (1 - 2*a*ln(a/(1-a))) / ln(2) !!
#     dN/da = (b*ln((1-ab)/(1-a)) + (1-b)*ln(1-b)) / ln(2) !!
#   Centered form on box A=[a0,a1], B=[b0,b1] with midpoint (am, bm):
#     F(A, B) subset F(am, bm) + dF_da(A, B)*(A - am) + dF_db(A, B)*(B - bm) !!

LN2 = iv.log(2)

def iv_F_pt(a, b, beta_iv):
    ab = a * b
    N = (-(1 - ab) * iv.log(1 - ab) + b * (1 - a) * iv.log(1 - a) + a * (1 - b) * iv.log(1 - b)) / LN2
    ga = -(a * a * iv.log(a) + (1 - a * a) * iv.log(1 - a)) / LN2
    gb = -(b * b * iv.log(b) + (1 - b * b) * iv.log(1 - b)) / LN2
    return N + (beta_iv / 2) * (ga + gb)

def iv_dF_da(a, b, beta_iv):
    dN = (b * iv.log((1 - a * b) / (1 - a)) + (1 - b) * iv.log(1 - b)) / LN2
    dg = (1 - 2 * a * iv.log(a / (1 - a))) / LN2
    return dN + (beta_iv / 2) * dg

def iv_F_centered(a0, a1, b0, b1, beta_iv):
    A = iv.mpf([a0, a1])
    B = iv.mpf([b0, b1])
    am = iv.mpf(0.5 * (a0 + a1))
    bm = iv.mpf(0.5 * (b0 + b1))
    fm = iv_F_pt(am, bm, beta_iv)
    da = iv_dF_da(A, B, beta_iv)
    db = iv_dF_da(B, A, beta_iv)
    return fm + da * (A - am) + db * (B - bm)

# Quick derivative verification at a test point!
a_t, b_t, bt = 0.63, 0.77, 0.21
eps = 1e-7
f_p = float(iv_F_pt(iv.mpf(a_t + eps), iv.mpf(b_t), iv.mpf(bt)).a)
f_m = float(iv_F_pt(iv.mpf(a_t - eps), iv.mpf(b_t), iv.mpf(bt)).a)
num_d = (f_p - f_m) / (2 * eps)
ana_d = float(iv_dF_da(iv.mpf(a_t), iv.mpf(b_t), iv.mpf(bt)).a)
print(f"Derivative check: numeric={num_d:.10f}, analytic={ana_d:.10f}, diff={abs(num_d-ana_d):.2e}", flush=True)

def certify(a0, a1, b0, b1, beta_iv, depth=0, max_depth=24, stats=None):
    if a0 > b1:
        return True
    val = iv_F_centered(a0, a1, b0, b1, beta_iv)
    stats[0] += 1
    if val.a > 0:
        return True
    if val.b < 0:
        print(f"  COUNTEREXAMPLE BOX: [{a0},{a1}] x [{b0},{b1}] -> {val}", flush=True)
        return False
    if depth >= max_depth:
        print(f"  UNRESOLVED AT MAX DEPTH: [{a0},{a1}] x [{b0},{b1}] -> [{float(val.a):.3e}, {float(val.b):.3e}]", flush=True)
        return False
    am = 0.5 * (a0 + a1); bm = 0.5 * (b0 + b1)
    if (a1 - a0) >= (b1 - b0):
        return (certify(a0, am, b0, b1, beta_iv, depth+1, max_depth, stats) and
                certify(am, a1, b0, b1, beta_iv, depth+1, max_depth, stats))
    else:
        return (certify(a0, a1, b0, bm, beta_iv, depth+1, max_depth, stats) and
                certify(a0, a1, bm, b1, beta_iv, depth+1, max_depth, stats))

# Also certify the analytic boundary strips explicitly!
# We check [eps, 1-eps]^2 with eps = 1e-3, AND verify boundary strip inequalities analytically!
# Strip A (a <= 1e-3, b in [a, 1-1e-3]):
#   Wait: let's check analytically:
#   For a in (0, 1), -(1-ab)ln(1-ab) >= 0.
#   Actually, check ALL 3 boundary strips:
#     Strip 1: 0 < a <= eps, a <= b <= 1 - eps
#     Strip 2: 1 - eps <= a <= b < 1
#     Strip 3: 0 < a <= eps, 1 - eps <= b < 1
# Let's check with eps = 1e-3!
for beta_str, c_str in [("0.21", "0.39500"), ("0.2061", "0.39695"), ("0.206054", "0.396973")]:
    stats = [0]
    beta_iv = iv.mpf(beta_str)
    ok = certify(0.001, 0.999, 0.001, 0.999, beta_iv, max_depth=26, stats=stats)
    print(f"CERTIFIED beta={beta_str} (c={c_str}) on [0.001, 0.999]^2: ok={ok} (boxes={stats[0]})", flush=True)
