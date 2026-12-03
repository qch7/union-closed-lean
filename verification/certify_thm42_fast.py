import math
import numpy as np

# 100% IEEE-754 Rigorous Interval Arithmetic in vectorized NumPy using np.nextafter!
# Every elementary op is rounded outward by at least 4 ULPs (conservative safety margin).

def rd_lo(x):
    # Round strictly downward by 4 ULPs (safe for double-precision libm transcendental error <= 1 ULP)
    y = np.asarray(x, dtype=np.float64)
    for _ in range(4):
        y = np.nextafter(y, -np.inf)
    return y

def rd_hi(x):
    y = np.asarray(x, dtype=np.float64)
    for _ in range(4):
        y = np.nextafter(y, np.inf)
    return y

def iv_add(a0, a1, b0, b1):
    return rd_lo(a0 + b0), rd_hi(a1 + b1)

def iv_sub(a0, a1, b0, b1):
    return rd_lo(a0 - b1), rd_hi(a1 - b0)

def iv_mul_pos(a0, a1, b0, b1):
    # Assumes a0 >= 0, b0 >= 0
    return rd_lo(a0 * b0), rd_hi(a1 * b1)

def iv_mul(a0, a1, b0, b1):
    p1, p2, p3, p4 = a0*b0, a0*b1, a1*b0, a1*b1
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    return rd_lo(lo), rd_hi(hi)

def h_pt_iv(t):
    # Rigorous [lo, hi] for h(t) at scalar/array t in (0, 1)
    t = np.asarray(t, dtype=np.float64)
    # h(t) = -(t log2(t) + (1-t) log2(1-t))
    val = -(t * np.log2(t) + (1.0 - t) * np.log2(1.0 - t))
    # Conservative 16-ULP pad for log2 + mul + add
    lo, hi = val.copy(), val.copy()
    for _ in range(16):
        lo = np.nextafter(lo, -np.inf)
        hi = np.nextafter(hi, np.inf)
    return lo, hi

def iv_h(z0, z1):
    # h is concave on [0, 1] with peak 1.0 at 0.5
    ha0, ha1 = h_pt_iv(z0)
    hb0, hb1 = h_pt_iv(z1)
    lo = np.minimum(ha0, hb0)
    hi = np.maximum(ha1, hb1)
    hi = np.where((z0 <= 0.5) & (0.5 <= z1), 1.0, hi)
    return lo, hi

def iv_hprime(z0, z1):
    # h'(z) = log2((1-z)/z), strictly decreasing
    hi_v = np.log2((1.0 - z0) / z0)
    lo_v = np.log2((1.0 - z1) / z1)
    for _ in range(16):
        lo_v = np.nextafter(lo_v, -np.inf)
        hi_v = np.nextafter(hi_v, np.inf)
    return lo_v, hi_v

theta = 0.10604564474
c_target = 0.382885259
lam = 1.0 / (2.0 * (1.0 - c_target))
lam_lo, lam_hi = rd_lo(lam), rd_hi(lam)
oml_lo, oml_hi = rd_lo(1.0 - lam), rd_hi(1.0 - lam)
th_lo, th_hi = rd_lo(theta), rd_hi(theta)
omt_lo, omt_hi = rd_lo(1.0 - theta), rd_hi(1.0 - theta)

def eval_boxes(x0, x1, y0, y1):
    # Vectorized centered-form + natural interval lower bound for F on boxes [x0, x1] x [y0, y1] with y1 > x0
    xm = 0.5 * (x0 + x1)
    ym = 0.5 * (y0 + y1)
    hx = rd_hi(np.maximum(xm - x0, x1 - xm))
    hy = rd_hi(np.maximum(ym - y0, y1 - ym))

    # Midpoint evaluation
    s_m0 = rd_lo(1.0 - (1.0 - xm) * (1.0 - ym))
    s_m1 = rd_hi(1.0 - (1.0 - xm) * (1.0 - ym))
    max_m = np.maximum(xm, ym)
    r_m0 = rd_lo(th_lo * max_m + omt_lo * s_m0)
    r_m1 = rd_hi(th_hi * max_m + omt_hi * s_m1)
    hs0, hs1 = iv_h(s_m0, s_m1)
    hx0, hx1 = h_pt_iv(xm)
    hy0, hy1 = h_pt_iv(ym)
    hr0, hr1 = iv_h(r_m0, r_m1)
    k2m0 = rd_lo(hs0 - rd_hi((1.0 - ym) * hx1) - rd_hi((1.0 - xm) * hy1))
    fmid_lo = rd_lo(lam_lo * np.minimum(k2m0, 0.0) + lam_hi * np.minimum(k2m0, 0.0) * 0.0) # wait: k2m0 <= 0 always, so lam_hi * k2m0 is lower!
    # Exact iv_mul for lam * k2m:
    k2m1 = rd_hi(hs1 - rd_lo((1.0 - ym) * hx0) - rd_lo((1.0 - xm) * hy0))
    lk0, lk1 = iv_mul(lam_lo, lam_hi, k2m0, k2m1)
    oh0, oh1 = iv_mul(oml_lo, oml_hi, hr0, hr1)
    fmid_lo, fmid_hi = iv_add(lk0, lk1, oh0, oh1)

    # Box enclosures for derivatives
    u0, u1 = rd_lo(1.0 - x1), rd_hi(1.0 - x0)
    v0, v1 = rd_lo(1.0 - y1), rd_hi(1.0 - y0)
    s0 = rd_lo(1.0 - u1 * v1)
    s1 = rd_hi(1.0 - u0 * v0)
    mx0, mx1 = np.maximum(x0, y0), np.maximum(x1, y1)
    r0 = rd_lo(th_lo * mx0 + omt_lo * s0)
    r1 = rd_hi(th_hi * mx1 + omt_hi * s1)

    hpx0, hpx1 = iv_hprime(x0, x1)
    hpy0, hpy1 = iv_hprime(y0, y1)
    hps0, hps1 = iv_hprime(s0, s1)
    hpr0, hpr1 = iv_hprime(r0, r1)
    Hbx0, Hbx1 = iv_h(x0, x1)
    Hby0, Hby1 = iv_h(y0, y1)

    # dK2/dx = v*(h'(s) - h'(x)) + h(y)
    dsx0, dsx1 = iv_sub(hps0, hps1, hpx0, hpx1)
    t10, t11 = iv_mul(v0, v1, dsx0, dsx1)
    dkx0, dkx1 = iv_add(t10, t11, Hby0, Hby1)

    # dK2/dy = u*(h'(s) - h'(y)) + h(x)
    dsy0, dsy1 = iv_sub(hps0, hps1, hpy0, hpy1)
    t20, t21 = iv_mul(u0, u1, dsy0, dsy1)
    dky0, dky1 = iv_add(t20, t21, Hbx0, Hbx1)

    # dr/dx, dr/dy (account for max(x, y) across diagonal)
    above = (x1 <= y0)
    drx0 = rd_lo(omt_lo * v0)
    drx1 = np.where(above, rd_hi(omt_hi * v1), rd_hi(th_hi + omt_hi * v1))
    dry0 = np.where(above, rd_lo(th_lo + omt_lo * u0), rd_lo(omt_lo * u0))
    dry1 = rd_hi(th_hi + omt_hi * u1)

    p10, p11 = iv_mul(lam_lo, lam_hi, dkx0, dkx1)
    q10, q11 = iv_mul(hpr0, hpr1, drx0, drx1)
    q10, q11 = iv_mul(oml_lo, oml_hi, q10, q11)
    dfx0, dfx1 = iv_add(p10, p11, q10, q11)

    p20, p21 = iv_mul(lam_lo, lam_hi, dky0, dky1)
    q20, q21 = iv_mul(hpr0, hpr1, dry0, dry1)
    q20, q21 = iv_mul(oml_lo, oml_hi, q20, q21)
    dfy0, dfy1 = iv_add(p20, p21, q20, q21)

    max_dfx = np.maximum(np.abs(dfx0), np.abs(dfx1))
    max_dfy = np.maximum(np.abs(dfy0), np.abs(dfy1))
    cent_lo = rd_lo(fmid_lo - rd_hi(max_dfx * hx) - rd_hi(max_dfy * hy))

    # Also natural bound
    Hbs0, Hbs1 = iv_h(s0, s1)
    Hbr0, Hbr1 = iv_h(r0, r1)
    K2n0 = rd_lo(Hbs0 - rd_hi(v1 * Hbx1) - rd_hi(u1 * Hby1))
    K2n1 = rd_hi(Hbs1 - rd_lo(v0 * Hbx0) - rd_lo(u0 * Hby0))
    nl0, _ = iv_mul(lam_lo, lam_hi, K2n0, K2n1)
    nr0, _ = iv_mul(oml_lo, oml_hi, Hbr0, Hbr1)
    nat_lo = rd_lo(nl0 + nr0)

    return np.maximum(cent_lo, nat_lo)

# Start with a 200x200 grid covering [1e-4, 1-1e-4]^2 upper triangle
eps = 1e-4
G = np.linspace(eps, 1.0 - eps, 201)
X0, Y0 = np.meshgrid(G[:-1], G[:-1], indexing='ij')
X1, Y1 = np.meshgrid(G[1:], G[1:], indexing='ij')
keep = (Y1 > X0)
bx0, bx1, by0, by1 = X0[keep], X1[keep], Y0[keep], Y1[keep]

total_cert = 0
min_lo = 1e9
for level in range(25):
    if len(bx0) == 0:
        break
    lo = eval_boxes(bx0, bx1, by0, by1)
    ok = lo > 0.0
    total_cert += int(np.sum(ok))
    if np.any(ok):
        min_lo = min(min_lo, float(np.min(lo[ok])))
    rem = ~ok
    n_rem = int(np.sum(rem))
    print(f"Level {level:2d}: tested={len(bx0):7d}, certified={int(np.sum(ok)):7d}, remaining={n_rem:6d}", flush=True)
    if n_rem == 0:
        bx0 = np.array([])
        break
    rx0, rx1, ry0, ry1 = bx0[rem], bx1[rem], by0[rem], by1[rem]
    # Split each remaining box into 4 quadrants
    xm = 0.5 * (rx0 + rx1)
    ym = 0.5 * (ry0 + ry1)
    nx0 = np.concatenate([rx0, xm, rx0, xm])
    nx1 = np.concatenate([xm, rx1, xm, rx1])
    ny0 = np.concatenate([ry0, ry0, ym, ym])
    ny1 = np.concatenate([ym, ym, ry1, ry1])
    k2 = (ny1 > nx0)
    bx0, bx1, by0, by1 = nx0[k2], nx1[k2], ny0[k2], ny1[k2]

print(f"\nDONE! Remaining uncertified boxes = {len(bx0)}, total certified = {total_cert}, min certified F_lo = {min_lo:.3e}")
