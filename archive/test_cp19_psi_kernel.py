import numpy as np

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def K2(x, y):
    return h(x + y - x*y) - (1.0 - y)*h(x) - (1.0 - x)*h(y)

c42 = 0.382885259
th42 = 0.10604564474
lam42 = 1.0 / (2.0 * (1.0 - c42))

# Check F(x, y) = lam * K2(x, y) + (1 - lam) * h(r_th(x, y)) on a dense grid of [0, 1]^2!
xs = np.linspace(0.0, 1.0, 401)
X, Y = np.meshgrid(xs, xs, indexing='ij')

for name, th, lam in [
    ('Thm42 (th=0.106, lam=0.8102)', th42, lam42),
    ('th=0.25, lam=0.80', 0.25, 0.80),
    ('th=0.50, lam=0.75', 0.50, 0.75),
    ('th=0.50, lam=0.70', 0.50, 0.70),
    ('th=0.50, lam=0.65', 0.50, 0.65),
]:
    r = th * np.maximum(X, Y) + (1.0 - th) * (X + Y - X*Y)
    F = lam * K2(X, Y) + (1.0 - lam) * h(r)
    fmin = float(np.min(F))
    # Find largest psi(x) supported on [0.35, 1.0) with psi(x)*psi(y) <= F(x, y) on [0.35, 1.0)^2!
    # Wait: if psi(x) = 0 outside [0.35, 1.0), we ONLY need psi(x)*psi(y) <= F(x, y) for x, y in [0.35, 1.0)!
    # Take psi(x) = c_psi * (1 - x) * h(x)? Or optimal sqrt(min_y F(x,y)/...)?
    # Even simpler: check on [0.35, 1.0]^2 the ratio F(x, y) / ((1 - x)*(1 - y)) or F(x, y) / (h(x)*h(y))!
    mask = (xs >= 0.36) & (xs <= 0.995)
    xm = xs[mask]
    Fm = F[np.ix_(mask, mask)]
    # Check psi_a(x) = sqrt(alpha) * h(x)  => alpha = min Fm / (h(x) h(y))
    hm = h(xm)
    HH = hm[:, None] * hm[None, :]
    alpha_h = float(np.min(Fm / np.maximum(HH, 1e-15)))
    # Check psi_b(x) = sqrt(alpha) * (1 - x)
    om = 1.0 - xm
    OO = om[:, None] * om[None, :]
    alpha_o = float(np.min(Fm / np.maximum(OO, 1e-15)))
    print(f'{name:30s}: min F on [0,1]^2 = {fmin:+.6e} | on [0.36, 1]^2: min F/(h*h) = {alpha_h:+.6f}, min F/((1-x)(1-y)) = {alpha_o:+.6f}')
    # Print diagonal values at x = 0.383, 0.40, 0.50, 0.70, 0.90
    pts = [0.383, 0.40, 0.50, 0.70, 0.90]
    vals = [float(F[np.argmin(np.abs(xs - pt)), np.argmin(np.abs(xs - pt))]) for pt in pts]
    print('   diag F at [0.383, 0.40, 0.50, 0.70, 0.90]:', [round(v, 5) for v in vals])
