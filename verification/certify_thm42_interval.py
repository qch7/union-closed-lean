import mpmath as mp
from mpmath import iv
import numpy as np

iv.dps = 25

theta = iv.mpf('0.10604564474')
c_target = iv.mpf('0.38288525')
lam = iv.mpf(1) / (iv.mpf(2) * (iv.mpf(1) - c_target))
one_m_lam = iv.mpf(1) - lam

print(f"Certifying c >= {c_target.a} with theta = {theta.a}, lam = {lam.a}", flush=True)

LN2 = iv.log(2)

def iv_h_pt(t):
    if t <= 0 or t >= 1:
        return iv.mpf(0)
    ti = iv.mpf(t)
    return -(ti * iv.log(ti) + (1 - ti) * iv.log(1 - ti)) / LN2

def iv_h(z):
    a, b = z.a, z.b
    ha, hb = iv_h_pt(a), iv_h_pt(b)
    lo = min(ha.a, hb.a)
    hi = max(ha.b, hb.b)
    if a <= mp.mpf('0.5') <= b:
        hi = mp.mpf(1)
    return iv.mpf([lo, hi])

def iv_hprime(z):
    # h'(z) = log2((1-z)/z), strictly decreasing on (0, 1)
    a, b = iv.mpf(z.a), iv.mpf(z.b)
    hi = (iv.log((1 - a) / a) / LN2).b
    lo = (iv.log((1 - b) / b) / LN2).a
    return iv.mpf([lo, hi])

def iv_F_centered(x0, x1, y0, y1):
    # Assumes x <= y on box (we clip to x <= y using max(x, y) = y if x1 <= y0, else general)
    ix = iv.mpf([x0, x1])
    iy = iv.mpf([y0, y1])
    xm = (x0 + x1) / 2
    ym = (y0 + y1) / 2
    hx = (x1 - x0) / 2
    hy = (y1 - y0) / 2

    # Evaluate F at midpoint (xm, ym) with rigorous interval arithmetic
    def F_pt(x, y):
        ixp = iv.mpf(x); iyp = iv.mpf(y)
        s = iv.mpf(1) - (1 - ixp) * (1 - iyp)
        r = theta * iv.mpf(max(x, y)) + (1 - theta) * s
        k2 = iv_h_pt(s.a) if s.a == s.b else iv_h(s)
        return lam * (k2 - (1 - iyp) * iv_h_pt(x) - (1 - ixp) * iv_h_pt(y)) + one_m_lam * iv_h(r)

    f_mid = F_pt(xm, ym)

    # First-order centered form: F(x, y) in F(xm, ym) + dF/dx(box)*(ix - xm) + dF/dy(box)*(iy - ym)
    # Note: for x <= y (smooth region), max(x, y) = y:
    #   s = x + y - x*y => ds/dx = 1 - y, ds/dy = 1 - x
    #   r = theta*y + (1 - theta)*s => dr/dx = (1 - theta)*(1 - y), dr/dy = theta + (1 - theta)*(1 - x)
    # For boxes crossing x = y, dr/dx in [(1-theta)*(1-y), theta + (1-theta)*(1-y)] and same for dr/dy!
    u = 1 - ix; v = 1 - iy
    s_lo = (1 - (1 - iv.mpf(x0)) * (1 - iv.mpf(y0))).a
    s_hi = (1 - (1 - iv.mpf(x1)) * (1 - iv.mpf(y1))).b
    isum = iv.mpf([s_lo, s_hi])
    imax = iv.mpf([max(x0, y0), max(x1, y1)])
    ir = theta * imax + (1 - theta) * isum

    # Direct natural interval evaluation
    nat = lam * (iv_h(isum) - v * iv_h(ix) - u * iv_h(iy)) + one_m_lam * iv_h(ir)

    # Centered form evaluation
    hpx = iv_hprime(ix)
    hpy = iv_hprime(iy)
    hps = iv_hprime(isum)
    hpr = iv_hprime(ir)
    dK2_dx = v * hps - v * hpx + iv_h(iy)
    dK2_dy = u * hps - u * hpy + iv_h(ix)
    if x1 <= y0:
        dr_dx = (1 - theta) * v
        dr_dy = theta + (1 - theta) * u
    else:
        dr_dx = iv.mpf([((1 - theta) * v).a, (theta + (1 - theta) * v).b])
        dr_dy = iv.mpf([((1 - theta) * u).a, (theta + (1 - theta) * u).b])
    dF_dx = lam * dK2_dx + one_m_lam * hpr * dr_dx
    dF_dy = lam * dK2_dy + one_m_lam * hpr * dr_dy

    dx_iv = iv.mpf([-hx, hx])
    dy_iv = iv.mpf([-hy, hy])
    cent = f_mid + dF_dx * dx_iv + dF_dy * dy_iv
    lo = max(nat.a, cent.a)
    hi = min(nat.b, cent.b)
    return iv.mpf([lo, hi])

eps_lo = mp.mpf('1e-4')
eps_hi = mp.mpf('1') - mp.mpf('1e-4')

stack = [(eps_lo, eps_hi, eps_lo, eps_hi)]
certified = 0
min_lo = mp.mpf('1e9')
failed = []

while stack:
    x0, x1, y0, y1 = stack.pop()
    if y1 <= x0:
        continue
    val = iv_F_centered(x0, x1, y0, y1)
    if val.a > 0:
        certified += 1
        if val.a < min_lo:
            min_lo = val.a
        continue
    if val.b < 0 or ((x1 - x0) < mp.mpf('1e-8') and (y1 - y0) < mp.mpf('1e-8')):
        failed.append((x0, x1, y0, y1, val.a, val.b))
        break
    if (x1 - x0) >= (y1 - y0):
        xm = (x0 + x1) / 2
        stack.append((x0, xm, y0, y1))
        stack.append((xm, x1, y0, y1))
    else:
        ym = (y0 + y1) / 2
        stack.append((x0, x1, y0, ym))
        stack.append((x0, x1, ym, y1))

print(f"CERTIFICATION COMPLETE: boxes={certified}, failed={len(failed)}, min_lower_bound={mp.nstr(min_lo, 6)}", flush=True)
if failed:
    print("FAILED:", failed[0], flush=True)
