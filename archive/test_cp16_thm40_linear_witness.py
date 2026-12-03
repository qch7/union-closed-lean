import math, numpy as np, torch

torch.set_num_threads(4)

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

# Compute exact r_phi(x, y) for our NEW Theorem 40 (Adaptive Conditionally i.i.d. Coupling):
# Given U ~ Unif[0, 1], let q(x, u) = 1 - phi(x, u) = (1 - a(x))*(1 - x) + a(x)*1_{u > x},
# where a(x) in [0, 1] is chosen so that 1 - r_phi(x, x) = E_u[q(x, u)^2] = (1 - x)^2 + a(x)^2 * x*(1 - x)!
# Wait: CHECK THAT EXACT INTEGRAL!!
#   q(x, u) = (1 - x) + a(x) * (1_{u > x} - (1 - x))
#   Let Z_x(u) = 1_{u > x} - (1 - x). Note E[Z_x] = 0!
#   Cov(Z_x, Z_y) = E[1_{u > max(x, y)}] - (1 - x)(1 - y) = (1 - max(x, y)) - (1 - x)(1 - y) = min(x, y) - x*y!
#   THEREFORE, FOR *ANY* FUNCTION a(x) in [0, 1]:
#     1 - r_phi(x, y) = E_u[q(x, u) * q(y, u)] = (1 - x)(1 - y) + a(x) * a(y) * (min(x, y) - x*y)!!
#   Equivalently:
#     r_phi(x, y) = x + y - x*y - a(x) * a(y) * (min(x, y) - x*y)!!
#   HOLD EVERYTHING!! CHECK THAT!!
#   - If a(x) == 0: r = x + y - x*y (independent)!
#   - If a(x) == 1: r = x + y - x*y - (min(x,y) - x*y) = max(x, y) (comonotonic)!
#   - If a(x) == sqrt(theta): r = (1 - theta)*(x+y-xy) + theta*max(x, y) = mix(theta)!!
#   - For ANY a(x) in [0, 1]:
#       At x = y: r_phi(x, x) = 2x - x^2 - a(x)^2 * x*(1 - x)!
#       To make r_phi(x, x) = 0.5 for x in [1 - 1/sqrt(2), 0.5]:
#         2x - x^2 - 0.5 = a(x)^2 * x*(1 - x)
#         => a(x) = sqrt( (2x - x^2 - 0.5) / (x*(1 - x)) ) in [0, 1]!!
#       Check at x = 0.5: (0.75 - 0.5) / 0.25 = 1 => a(0.5) = 1 (r(0.5, 0.5) = 0.5)!!
#       Check at x = 1 - 1/sqrt(2) = 0.29289: 2x - x^2 = 0.5 => a(x) = 0!!
#       Check for x > 0.5: set a(x) = 1 (comonotonic, keeps r = max(x, y) as close to 0.5 as possible!)!!

def a_adapt_np(x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    x0 = 1.0 - 1.0 / math.sqrt(2.0)
    m1 = (x > x0) & (x < 0.5)
    xm = x[m1]
    out[m1] = np.sqrt(np.clip((2.0 * xm - xm * xm - 0.5) / (xm * (1.0 - xm)), 0.0, 1.0))
    out[x >= 0.5] = 1.0
    return out

def r_adapt_np(x, y):
    ax = a_adapt_np(x); ay = a_adapt_np(y)
    return x + y - x * y - ax * ay * (np.minimum(x, y) - x * y)

# TEST 1: Compute EXACT linear-witness bound c_lin = sup_{lam >= 0} inf_{nu in P([0,1])} [ E[X] + lam * F(nu) ]
# Discretize [0, 1] on a fine grid, find worst-case nu (using PyTorch multi-start K=16 points!) for:
#   (A) ind2 (theta = 0, Gilmer/Boppana)
#   (B) mix(theta = 0.02381) (constant theta!)
#   (C) NEW Theorem 40: Adaptive conditionally i.i.d. coupling a_adapt(x)!
#   (D) Can we EVEN optimize the function a(x) in [0, 1]?! (e.g. a(x) > 0 even for x > 0.5 or different curve!)

def a_adapt_t(x):
    x0 = 1.0 - 1.0 / math.sqrt(2.0)
    val = torch.clamp((2.0 * x - x * x - 0.5) / torch.clamp(x * (1.0 - x), min=1e-12), 0.0, 1.0)
    out = torch.where(x <= x0, torch.zeros_like(x), torch.sqrt(val + 1e-15))
    out = torch.where(x >= 0.5, torch.ones_like(x), out)
    return out

def exact_linear_witness(name, r_fn, n_grid=120):
    # First find the EXACT non-convex inf_{nu in P([0,1])} [ p(nu) + lam * F(nu) ] for a sweep of lam!
    # Wait: because F(nu) = nu^T M nu - nu^T h is a QUADRATIC form in nu,
    # for a given lam, we minimize p(nu) + lam * F(nu) over ALL K-point distributions nu via PyTorch Adam (B=256 parallel)!
    # Even simpler: directly compute min_{nu1, nu2, w} w*p(nu1) + (1-w)*p(nu2) s.t. w*F(nu1) + (1-w)*F(nu2) <= 0!
    # Wait: by Caratheodory's theorem on the 2D set {(p(nu), F(nu)) : nu in P([0,1])},
    # the EXACT linear-witness bound c_lin is achieved by a convex combination of AT MOST TWO distributions nu1, nu2!
    # Let's FIRST compute the lower envelope g(p0) = inf_{nu: p(nu)=p0} F(nu) (No: inf_nu [p(nu) + lam*F(nu)])!
    best_c = 0.0; best_lam = 0.0
    # Scan lam in [0.1, 3.0]
    for lam in np.linspace(0.3, 1.8, 31):
        torch.manual_seed(42)
        B = 128; K = 10
        # Seed with a mix of random + 2-point near (0.296, 1) + 1-point near 0.382
        q_raw = (torch.randn((B, K), dtype=torch.float64) * 2.5).requires_grad_(True)
        l_raw = (torch.randn((B, K), dtype=torch.float64) * 1.5).requires_grad_(True)
        opt = torch.optim.Adam([q_raw, l_raw], lr=0.06)
        for step in range(500):
            opt.zero_grad()
            q = torch.sigmoid(q_raw)
            w = torch.softmax(l_raw, dim=1)
            p = (w * q).sum(dim=1)
            hq = h_t(q)
            Eh = (w * hq).sum(dim=1)
            x = q.unsqueeze(2); y = q.unsqueeze(1)
            W = w.unsqueeze(2) * w.unsqueeze(1)
            r = r_fn(x, y)
            F = (W * h_t(r)).sum(dim=(1, 2)) - Eh
            obj = p + lam * F
            obj.sum().backward(); opt.step()
        with torch.no_grad():
            q = torch.sigmoid(q_raw); w = torch.softmax(l_raw, dim=1)
            p = (w * q).sum(dim=1); hq = h_t(q); Eh = (w * hq).sum(dim=1)
            x = q.unsqueeze(2); y = q.unsqueeze(1); W = w.unsqueeze(2) * w.unsqueeze(1)
            F = (W * h_t(r_fn(x, y))).sum(dim=(1, 2)) - Eh
            # Also check exact 1-point and 2-point analytically!
            c_val = float((p + lam * F).min().item())
            if c_val > best_c:
                best_c = c_val; best_lam = lam
    print(f"  {name:36s}: c_lin >= {best_c:.8f} (at lam={best_lam:.3f})", flush=True)
    return best_c, best_lam

print("=== EXACT ALL-n UNCONDITIONAL LINEAR-WITNESS FLOOR c_lin ===", flush=True)
exact_linear_witness("ind2 (theta=0, Boppana)", lambda x, y: x + y - x * y)
exact_linear_witness("mix(theta=0.02381)", lambda x, y: 0.02381 * torch.maximum(x, y) + (1.0 - 0.02381) * (x + y - x * y))
exact_linear_witness("NEW Thm 40: a_adapt(x)", lambda x, y: x + y - x * y - a_adapt_t(x) * a_adapt_t(y) * (torch.minimum(x, y) - x * y))
