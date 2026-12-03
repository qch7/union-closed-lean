import math, numpy as np, torch

torch.set_num_threads(4)
phi = (1.0 + math.sqrt(5.0)) / 2.0
c0 = (3.0 - math.sqrt(5.0)) / 2.0

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

def dkl_np(r, p):
    rc = np.clip(r, 1e-15, 1.0 - 1e-15)
    pc = np.clip(p, 1e-15, 1.0 - 1e-15)
    return rc * np.log2(rc / pc) + (1.0 - rc) * np.log2((1.0 - rc) / (1.0 - pc))

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def dkl_t(r, p):
    rc = torch.clamp(r, 1e-12, 1.0 - 1e-12)
    pc = torch.clamp(p, 1e-12, 1.0 - 1e-12)
    return rc * torch.log2(rc / pc) + (1.0 - rc) * torch.log2((1.0 - rc) / (1.0 - pc))

def K_t(a, b):
    return h_t(a * b) - 0.5 * phi * (a * h_t(b) + b * h_t(a))

# ==============================================================================
# PART 1: EXACT FINE-GRID CHECK OF THEOREM 26 + 23 ACROSS ALL theta in (0, 1]
#   Notice: write w_eff = w * (1 - theta) so the limit theta -> 1^- is smooth!
#     I_theta(p, r) / (1 - theta)  -->  D_KL(r || p)  as theta -> 1^- !!
#   So in terms of w_eff >= 0:
#     G(W) = [Lam*(p - c) - phi*(p - c0)]*E[h(W)] + E[K(1-W, 1-W')]
#            + w_eff * ( I_theta(p, r)/(1-theta) - phi * E[(W - c0)_+ h(W)] )  >=  0 !
# ==============================================================================
print("=== PART 1: FINE-GRID 1-POINT & RANDOM-W CEILING OF THEOREM 26 + 23 ===", flush=True)
qs = np.concatenate([np.geomspace(1e-9, 1e-3, 120), np.linspace(1e-3, 1.0-1e-3, 2500), 1.0 - np.geomspace(1e-9, 1e-3, 120)[::-1]])
hq = h_np(qs)
Kq = h_np((1.0 - qs)**2) - phi * (1.0 - qs) * hq
rq = 2.0 * qs - qs**2
penq = phi * np.maximum(qs - c0, 0.0) * hq

for th in [0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0]:
    if th < 1.0:
        Iq_norm = (h_np(th * qs + (1.0 - th) * rq) - th * hq - (1.0 - th) * h_np(rq)) / (1.0 - th)
    else:
        Iq_norm = dkl_np(rq, qs)
    best_c = c0; best_lw = (phi, 0.0)
    for w_eff in np.concatenate([np.linspace(0.001, 0.05, 50), np.linspace(0.055, 0.5, 45)]):
        # Optimal Lam for fixed w_eff is near phi + w_eff*...
        for Lam in np.linspace(phi, phi + 0.35, 80):
            c_b = np.min(qs + (-phi*(qs - c0)*hq + Kq + w_eff*(Iq_norm - penq)) / (Lam * hq))
            if c_b > best_c:
                best_c = c_b; best_lw = (Lam, w_eff)
    # Now verify against FULL random W (K=5 points)!
    Lam, w_eff = best_lw
    torch.manual_seed(42)
    B = 256; K_pts = 5
    q_raw = (torch.randn((B, K_pts), dtype=torch.float64) * 2.5).requires_grad_(True)
    p_raw = (torch.randn((B, K_pts), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([q_raw, p_raw], lr=0.05)
    c_rand = 99.0; wit = None
    for step in range(400):
        opt.zero_grad()
        W = torch.sigmoid(q_raw); prob = torch.softmax(p_raw, 1)
        hW = h_t(W); Eh = (prob * hW).sum(dim=1)
        p = (prob * W).sum(dim=1); r = p + (prob * W * (1.0 - W)).sum(dim=1)
        a = 1.0 - W
        EK = ((prob.unsqueeze(2) * prob.unsqueeze(1)) * K_t(a.unsqueeze(2), a.unsqueeze(1))).sum(dim=(1, 2))
        if th < 1.0:
            I_n = (h_t(th * p + (1.0 - th) * r) - th * h_t(p) - (1.0 - th) * h_t(r)) / (1.0 - th)
        else:
            I_n = dkl_t(r, p)
        pen = phi * (prob * torch.relu(W - c0) * hW).sum(dim=1)
        cv = p + (-phi*(p - c0)*Eh + EK + w_eff*(I_n - pen)) / torch.clamp(Lam * Eh, min=1e-6)
        loss = (cv + 10.0 * torch.relu(1e-4 - Eh)).sum()
        loss.backward(); opt.step()
        if step == 399 or step % 100 == 0:
            with torch.no_grad():
                ok = Eh > 1e-4
                if ok.any():
                    cv2 = torch.where(ok, cv, torch.full_like(cv, 99.0))
                    bi = int(torch.argmin(cv2).item())
                    if cv2[bi].item() < c_rand:
                        c_rand = cv2[bi].item()
                        wit = (W[bi].numpy().copy(), prob[bi].numpy().copy(), p[bi].item())
    print(f"  theta={th:.2f}: 1pt c={best_c:.8f} -> RAND-W c={c_rand:.8f} (Lam={Lam:.4f}, w_eff={w_eff:.4f}) | wit p={wit[2]:.4f}", flush=True)

# ==============================================================================
# PART 2: EXACT 12-DIGIT DETERMINATION OF beta* IN THEOREM 24 + STRUCTURE CHECK
#   F(a, b) = h(a*b) + 0.5*beta*(g(a) + g(b)) - b*h(a) - a*h(b) >= 0
#   where g(a) = -a^2 log2(a) - (1 - a^2) log2(1 - a).
#   Let's check exact supremum of R(a, b) = 2*(b*h(a) + a*h(b) - h(a*b)) / (g(a) + g(b))!
# ==============================================================================
print("\n=== PART 2: EXACT SUPREMUM beta* OF THEOREM 24 & LEVEL-SET GEOMETRY ===", flush=True)
from scipy.optimize import minimize

def g_s(a):
    if a <= 1e-15 or a >= 1.0 - 1e-15: return 0.0
    return -(a*a * math.log2(a) + (1.0 - a*a) * math.log2(1.0 - a))

def h_s(a):
    if a <= 1e-15 or a >= 1.0 - 1e-15: return 0.0
    return -(a * math.log2(a) + (1.0 - a) * math.log2(1.0 - a))

def R_ab(xy):
    a, b = xy
    if a <= 1e-12 or a >= 1.0 - 1e-12 or b <= 1e-12 or b >= 1.0 - 1e-12:
        return 0.0
    return -2.0 * (b * h_s(a) + a * h_s(b) - h_s(a * b)) / (g_s(a) + g_s(b))

res = minimize(R_ab, [0.73, 0.73], method='Nelder-Mead', options={'xatol': 1e-13, 'fatol': 1e-14, 'maxiter': 2000})
a_opt, b_opt = res.x
beta_exact = -res.fun
c_exact = 0.5 * (1.0 - beta_exact)
print(f"Exact interior maximizer: a* = {a_opt:.12f}, b* = {b_opt:.12f} (x* = {1-a_opt:.12f})")
print(f"Exact beta* = {beta_exact:.12f}")
print(f"Exact c*    = {c_exact:.12f}")

# Check multi-start across all of (0,1)^2 to confirm NO OTHER local maximum exceeds beta_exact!
max_R = beta_exact; max_pt = (a_opt, b_opt)
for a0 in np.linspace(0.05, 0.95, 10):
    for b0 in np.linspace(a0, 0.95, 10):
        r2 = minimize(R_ab, [a0, b0], method='Nelder-Mead', options={'xatol': 1e-11, 'fatol': 1e-12})
        if -r2.fun > max_R + 1e-12:
            max_R = -r2.fun; max_pt = tuple(r2.x)
print(f"Global multi-start max R(a,b) = {max_R:.12f} at ({max_pt[0]:.8f}, {max_pt[1]:.8f})")
# Check corner limits!
for eps in [1e-4, 1e-7, 1e-10]:
    print(f"  Corner (1-eps, 1-eps) eps={eps:.0e}: R = {-R_ab((1-eps, 1-eps)):.10f}")
    print(f"  Corner (eps, eps)     eps={eps:.0e}: R = {-R_ab((eps, eps)):.10f}")
    print(f"  Corner (eps, 1-eps)   eps={eps:.0e}: R = {-R_ab((eps, 1-eps)):.10f}")
