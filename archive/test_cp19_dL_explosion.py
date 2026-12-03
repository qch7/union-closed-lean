import numpy as np

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.382885259

def eval_L_2at(xs, p_lim, lam, th):
    w = (1.0 - p_lim) / (1.0 - xs)
    hx = h(xs); H = w * hx
    ux = 2.0 * xs - xs * xs
    E0 = (w * w) * h(ux) - H
    rxx = th * xs + (1.0 - th) * ux
    Eth = (w * w) * h(rxx) - H
    return lam * E0 + (1.0 - lam) * Eth, H, w

p_test = 0.38325
xs = np.linspace(0.05, p_test, 600)
hx = h(xs)

print(f"=== TESTING dL > 0 PARABOLA-TANGENT EXPLOSION AT p = {p_test:.5f} ===", flush=True)
best_dL0 = []
best_dLpos = []
for lam in np.linspace(0.815, 0.90, 18):
    for th in np.linspace(0.08, 0.30, 23):
        val, H, w = eval_L_2at(xs, p_test, lam, th)
        fl_corner = lam * (1.0 - 2.0 * p_test) - (1.0 - lam)
        Lfl_min = max(0.0, -min(fl_corner, float(np.min(val / H)))) + 1e-7
        for mult in [1.0, 1.15, 1.35, 1.6, 2.0, 2.6, 3.5]:
            Lfl = Lfl_min * mult
            for t0 in np.linspace(0.24, 0.355, 24):
                cs_c = (fl_corner + Lfl) / (1.0 - t0)
                mask = xs > t0 + 1e-4
                wt = w[mask] * (xs[mask] - t0) * hx[mask]
                cs_2 = float(np.min((val[mask] + Lfl * H[mask]) / wt))
                cs = min(cs_c, cs_2)
                if cs <= 0: continue
                score = cs * (c42 - t0) / Lfl
                if mult == 1.0:
                    best_dL0.append((score, lam, th, t0, Lfl, cs, mult))
                else:
                    best_dLpos.append((score, lam, th, t0, Lfl, cs, mult))

best_dL0.sort(reverse=True)
best_dLpos.sort(reverse=True)
print("Best with dL = 0 (mult=1.0):")
for x in best_dL0[:5]:
    print(f"  score={x[0]:.4f} | lam={x[1]:.3f}, th={x[2]:.3f}, t0={x[3]:.3f}, Lfl={x[4]:.6f}, cs={x[5]:.5f}")
print("\nBest with dL > 0 (mult > 1.0):")
seen = set()
cnt = 0
for x in best_dLpos:
    key = (round(x[1], 2), round(x[2], 2))
    if key in seen: continue
    seen.add(key)
    print(f"  score={x[0]:.4f} | lam={x[1]:.3f}, th={x[2]:.3f}, t0={x[3]:.3f}, Lfl={x[4]:.6f} (mult={x[6]:.2f}), cs={x[5]:.5f}")
    cnt += 1
    if cnt >= 12: break
