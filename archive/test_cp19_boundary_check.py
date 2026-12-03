import numpy as np
from cp19_cert_engine import h

d = np.load(r'cp19_clean_certs_0383180.npz')
p_lim = float(d['p_lim']); lam = float(d['lam']); th = float(d['th'])
t0 = float(d['t0']); delta = float(d['delta']); Hc = float(d['Hc']); g = d['g']
Lfl_cert = float(d['Lfl_cert']); cs_cert = float(d['cs_cert'])
gt_cert = float(d['gt_cert']); chi_cert = float(d['chi_cert'])
g1 = float(g[1]); hg1 = float(h(g1))
gm2 = float(g[-2]); hgm2 = float(h(gm2))

# Check LeftCorner [0, g1]^2 coefficients for all 4 certs!
print(f"g1={g1}, h(g1)={hg1:.6f} | gm2={gm2}, h(gm2)={hgm2:.6f}")
print(f"At y=g1, x=g1: R0/hg1 = {h(2*g1-g1*g1)/hg1:.6f}, Rth/hg1 = {h(g1+(1-th)*(1-g1)*g1)/hg1:.6f}")

# Check elementary lower bound on h(y + gamma*(1-y)*x) / h(y) for 0 <= x <= y <= g1:
# Notice: for 0 <= b <= a <= g1, h(a+b) = h(a) + h(b) - (a+b)h(b/(a+b)) + [f(a+b)-f(a)-f(b)]
# Wait: check how sharp the SIMPLE LINEAR-IN-kappa lower bound:
#   h(y + gamma*(1-y)*x) >= h(y) + c_gamma * h(x)
# is! Specifically: is h(y + gamma*(1-y)*x) >= h(y) + (R_gamma(g1,g1)/h(g1) - 1) * h(x) TRUE for ALL 0 <= x <= y <= g1?!
# Let's check numerically first!
for gamma_name, gamma in [("R0 (gamma=1)", 1.0), ("Rth (gamma=1-th)", 1.0 - th)]:
    c_end = (float(h(g1 + gamma * (1.0 - g1) * g1)) - hg1) / hg1
    ys = np.geomspace(1e-12, g1, 200)
    worst = 1e9; worst_pt = None
    for y in ys:
        xs = np.linspace(0.0, y, 200)
        lhs = h(y + gamma * (1.0 - y) * xs)
        rhs = h(y) + c_end * h(xs)
        diff = (lhs - rhs) / h(y)
        idx = np.argmin(diff)
        if diff[idx] < worst:
            worst = float(diff[idx]); worst_pt = (float(xs[idx]), float(y))
    print(f"  {gamma_name}: c_end={c_end:.6f}, min[(lhs - (h(y)+c_end*h(x)))/h(y)] = {worst:+.6e} @ {worst_pt}")

# Now test if that SIMPLE bound h(y) + c_end*h(x) ALREADY proves G1 >= 0 and G2 >= 0 on [0, g1]^2!!
c0 = (float(h(2*g1 - g1*g1)) - hg1) / hg1
cth = (float(h(g1 + (1-th)*(1-g1)*g1)) - hg1) / hg1

certs = [
    ('Lfl',   Lfl_cert, d['Lfl_P'], d['Lfl_S'], d['Lfl_phi'], d['Lfl_w'], np.zeros(len(g))),
    ('cs',    cs_cert,  d['cs_P'],  d['cs_S'],  d['cs_phi'],  d['cs_w'],  np.zeros(len(g))),
    ('gt',    gt_cert,  d['gt_P'],  d['gt_S'],  d['gt_phi'],  d['gt_w'],  d['gt_v']),
    ('chi84', chi_cert, d['chi_P'], d['chi_S'], d['chi_phi'], d['chi_w'], d['chi_v']),
]

for name, z, P, S, phi, w, v in certs:
    # G1 / h(y) >= 1 + cth*kappa - (P11/hg1)*sqrt(kappa) - (phi1/hg1)*(1+kappa)
    a1 = 1.0 - phi[1]/hg1
    b1 = -P[1,1]/hg1
    c1 = cth - phi[1]/hg1
    # Min of a1 + b1*u + c1*u^2 on u = sqrt(kappa) in [0, 1]:
    u_star = np.clip(-b1/(2*c1), 0.0, 1.0) if c1 > 0 else 0.0
    m_G1 = min(a1, a1+b1+c1, a1 + b1*u_star + c1*u_star**2)
    print(f"\n[{name}] LeftCorner G1 quadratic: {a1:.5f} {b1:+.5f}*u {c1:+.5f}*u^2 -> min = {m_G1:+.6f} (u*={u_star:.3f})")
    if name != 'chi84':
        # G2 / h(y) >= lam*(1 + c0*kappa) + ((1-lam)*P11 - S11)/hg1 * u + ((1-lam)*phi1 - p_lim*w1 - ...)/hg1 * (1+kappa)
        lin_extra = (1-lam)*phi[1]/hg1 - p_lim*w[1]/hg1 - 0.5
        if name == 'Lfl': lin_extra += 0.5 * Lfl_cert
        elif name == 'cs': lin_extra += 0.5 * Lfl_cert
        elif name == 'gt': lin_extra += -0.5 * gt_cert - delta * v[1]/hg1
        a2 = lam + lin_extra
        b2 = ((1-lam)*P[1,1] - S[1,1]) / hg1
        c2 = lam * c0 + lin_extra
        u2 = np.clip(-b2/(2*c2), 0.0, 1.0) if c2 > 0 else 0.0
        m_G2 = min(a2, a2+b2+c2, a2 + b2*u2 + c2*u2**2)
        print(f"  LeftCorner G2 quadratic: {a2:.5f} {b2:+.5f}*u {c2:+.5f}*u^2 -> min = {m_G2:+.6f}")
