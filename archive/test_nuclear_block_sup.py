import math, random, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.where((x < 1e-12) | (x > 1.0 - 1e-12), torch.zeros_like(x),
                       -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))

YS = torch.sort(torch.cat([
    torch.linspace(0.0, 1.0, 21, dtype=torch.float64),
    torch.tensor([1e-5, 1e-4, 1e-3, 5e-3, 0.02, 0.05], dtype=torch.float64)
])).values
HY = h_t(YS); HY2 = h_t(0.5 + 0.5 * YS)

# === NUCLEAR TEST 2 FIRST (fast ~15s): Exact supremum M_ind on ARBITRARY (even non-UC!) multi-template block-cube pairs ===
# Take m=4 or m=5 blocks. Each family X has K templates T_X[r] in {0, 1, *}^m, ALL with equal entropy sum_{j:*} w_j = H_X!
# Optimize continuous weights alpha (on T_X), beta (on T_Y), w (on blocks), t in [0,1]
# subject to:
#   M_ind(X, T_X) <= H_X,  M_ind(Y, T_Y) <= H_Y,
#   M_ind(X, T_Y) <= min(H_X, H_Y),  M_ind(Y, T_X) <= min(H_X, H_Y)!
def test_exact_sup_block_templates(m=5, K_t=4, n_trials=60, steps=400, seed=777):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    best_om = 9.0; wit_om = None
    best_bm = 9.0; wit_bm = None
    # Build a batch of B=256 random pairs of template sets (TX, TY), each template having 1 or 2 stars (equal count so w=[1..1] ties!)
    # Also include 2-star templates on m=5, 6 with general w!
    B = 256
    # Use w = ones(m) first (so EVERY template with r stars has EQUAL entropy r! Massive ties!), and also general w with r=1 star
    for mode_name, rX, rY, free_w in [
        ("m=5, 1-star (free w=1)", 1, 1, False),
        ("m=5, 2-star (w=1)",      2, 2, False),
        ("m=6, 2-star (w=1)",      2, 2, False),
        ("m=6, 3-star (w=1)",      3, 3, False),
    ]:
        mm = int(mode_name[2])
        # Generate B random template pairs (TX, TY) of K_t templates each!
        TX = np.zeros((B, K_t, mm), dtype=np.int64)
        TY = np.zeros((B, K_t, mm), dtype=np.int64)
        for b in range(B):
            for k in range(K_t):
                # Random 0/1 with rX stars
                t = [rng.choice([0, 1]) for _ in range(mm)]
                for pos in rng.sample(range(mm), rX): t[pos] = 2
                TX[b, k] = t
                t = [rng.choice([0, 1]) for _ in range(mm)]
                for pos in rng.sample(range(mm), rY): t[pos] = 2
                TY[b, k] = t
        TX_0 = torch.tensor(TX == 0, dtype=torch.float64) # (B, K, m)
        TX_1 = torch.tensor(TX == 1, dtype=torch.float64)
        TX_2 = torch.tensor(TX == 2, dtype=torch.float64)
        TY_0 = torch.tensor(TY == 0, dtype=torch.float64)
        TY_1 = torch.tensor(TY == 1, dtype=torch.float64)
        TY_2 = torch.tensor(TY == 2, dtype=torch.float64)

        log_a = torch.randn((B, K_t), dtype=torch.float64, requires_grad=True)
        log_b = torch.randn((B, K_t), dtype=torch.float64, requires_grad=True)
        log_t = torch.randn((B,), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([log_a, log_b, log_t], lr=0.06)
        b_om = 9.0; b_bm = 9.0; w_bm = None
        for step in range(steps):
            opt.zero_grad()
            a = torch.softmax(log_a, dim=1) # (B, K)
            b_w = torch.softmax(log_b, dim=1)
            t = torch.sigmoid(log_t)
            # c0, c1, cs: (B, m)
            c0 = (a.unsqueeze(2) * TX_0).sum(dim=1)
            c1 = (a.unsqueeze(2) * TX_1).sum(dim=1)
            cs = (a.unsqueeze(2) * TX_2).sum(dim=1)
            d0 = (b_w.unsqueeze(2) * TY_0).sum(dim=1)
            d1 = (b_w.unsqueeze(2) * TY_1).sum(dim=1)
            ds = (b_w.unsqueeze(2) * TY_2).sum(dim=1)
            HX = float(rX); HY_v = float(rY); Hmin = min(HX, HY_v)

            sX = (c0.unsqueeze(2)*HY.view(1,1,-1) + cs.unsqueeze(2)*HY2.view(1,1,-1)).max(dim=2).values # (B, m)
            sY = (d0.unsqueeze(2)*HY.view(1,1,-1) + ds.unsqueeze(2)*HY2.view(1,1,-1)).max(dim=2).values
            # Exact SUPREMUM over all K_t templates!
            # M(X, TX): for each k in K_t, sum_j (TX_0[b,k,j]*cs[b,j] + TX_2[b,k,j]*sX[b,j])
            MXX = (TX_0 * cs.unsqueeze(1) + TX_2 * sX.unsqueeze(1)).sum(dim=2).max(dim=1).values
            MYY = (TY_0 * ds.unsqueeze(1) + TY_2 * sY.unsqueeze(1)).sum(dim=2).max(dim=1).values
            MXY = (TY_0 * cs.unsqueeze(1) + TY_2 * sX.unsqueeze(1)).sum(dim=2).max(dim=1).values
            MYX = (TX_0 * ds.unsqueeze(1) + TX_2 * sY.unsqueeze(1)).sum(dim=2).max(dim=1).values

            viol_om = torch.stack([MXX - HX, MYY - HY_v, MXY - Hmin], dim=1).max(dim=1).values
            viol_bm = torch.stack([MXX - HX, MYY - HY_v, MXY - Hmin, MYX - Hmin], dim=1).max(dim=1).values
            PX = c1 + 0.5 * cs; PY = d1 + 0.5 * ds
            obj = ((1.0 - t).unsqueeze(1) * PX + t.unsqueeze(1) * PY).max(dim=1).values
            pen = 20.0 if step < 150 else (120.0 if step < 300 else 500.0)
            loss = (obj + pen * torch.clamp(viol_bm + 1e-6, min=0.0)).sum()
            loss.backward(); opt.step()
            if step % 40 == 0 or step == steps - 1:
                with torch.no_grad():
                    for tag_f, vf in [("om", viol_om), ("bm", viol_bm)]:
                        f = vf <= 1e-5
                        if f.any():
                            fo = torch.where(f, obj, torch.full_like(obj, 9.0))
                            bi = int(torch.argmin(fo).item())
                            val = fo[bi].item()
                            if tag_f == "om" and val < b_om: b_om = val
                            if tag_f == "bm" and val < b_bm:
                                b_bm = val
                                w_bm = (PX[bi].numpy().copy(), PY[bi].numpy().copy(), t[bi].item(),
                                        TX[bi].tolist(), TY[bi].tolist(), a[bi].numpy().copy(), b_w[bi].numpy().copy(),
                                        MXX[bi].item(), MYY[bi].item(), MXY[bi].item(), MYX[bi].item())
        print(f"[EXACT SUP BLOCK {mode_name:22s}, K={K_t}] om={b_om:.6f} | bm={b_bm:.6f}", flush=True)
        if w_bm and b_bm < 0.495:
            print(f"   COUNTEREXAMPLE! t={w_bm[2]:.3f} PX={np.round(w_bm[0],3)} PY={np.round(w_bm[1],3)}", flush=True)
            print(f"   MXX={w_bm[7]:.4f} MYY={w_bm[8]:.4f} MXY={w_bm[9]:.4f} MYX={w_bm[10]:.4f}", flush=True)
            print(f"   TX={w_bm[3]} a={np.round(w_bm[5],3)}", flush=True)
            print(f"   TY={w_bm[4]} b={np.round(w_bm[6],3)}", flush=True)

test_exact_sup_block_templates(K_t=4, steps=450, seed=777)
test_exact_sup_block_templates(K_t=6, steps=450, seed=778)
