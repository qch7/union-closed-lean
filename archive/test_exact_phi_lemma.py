import math, numpy as np, torch

torch.set_num_threads(4)

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

phi = (1.0 + math.sqrt(5.0)) / 2.0
c0 = (3.0 - math.sqrt(5.0)) / 2.0

# Test the EXACT 2-variable bilinear inequality for ALL distributions Q on [0, 1]:
#   Ratio(Q) = E[h(Q1 + Q2 - Q1*Q2)] / ((1 - E[Q]) * E[h(Q)])  >=  phi = 1.6180339887 ??
# Wait: optimize over K-point discrete distributions Q (K = 2, 3, 5, 10) with PyTorch!
def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

for K in [2, 3, 5, 10]:
    torch.manual_seed(42 + K)
    B = 256
    q_raw = (torch.randn((B, K), dtype=torch.float64) * 1.5).requires_grad_(True)
    w_raw = (torch.randn((B, K), dtype=torch.float64) * 1.0).requires_grad_(True)
    opt = torch.optim.Adam([q_raw, w_raw], lr=0.05)
    best = 99.0; wit = None
    for step in range(400):
        opt.zero_grad()
        q = torch.sigmoid(q_raw)
        w = torch.softmax(w_raw, dim=1)
        EQ = (w * q).sum(dim=1)
        Eh = (w * h_t(q)).sum(dim=1)
        q1 = q.unsqueeze(2); q2 = q.unsqueeze(1)
        U = q1 + q2 - q1 * q2
        ww = w.unsqueeze(2) * w.unsqueeze(1)
        EhU = (ww * h_t(U)).sum(dim=(1, 2))
        denom = torch.clamp((1.0 - EQ) * Eh, min=1e-7)
        ratio = EhU / denom
        # Only count non-degenerate Eh > 1e-4, 1 - EQ > 1e-4
        loss = ratio.sum()
        loss.backward(); opt.step()
        if step % 50 == 0 or step == 399:
            with torch.no_grad():
                valid = (Eh > 1e-4) & (1.0 - EQ > 1e-4)
                if valid.any():
                    rv = torch.where(valid, ratio, torch.full_like(ratio, 99.0))
                    bi = int(torch.argmin(rv).item())
                    if rv[bi].item() < best:
                        best = rv[bi].item()
                        wit = (q[bi].numpy().copy(), w[bi].numpy().copy(), EQ[bi].item(), Eh[bi].item())
    print(f"K={K:2d}: MIN E[h(Q1 v Q2)] / ((1-E[Q]) E[h(Q)]) = {best:.8f} (vs phi={phi:.8f}, diff={best-phi:+.8f})")
    print(f"       q={np.round(wit[0], 4)}, w={np.round(wit[1], 4)}, E[Q]={wit[2]:.4f}")

# Also test the LINEARIZED version (with c0 = 0.381966011):
#   Is E[h(Q1 v Q2)] >= (1/c_val) * (1 - E[Q]) * E[h(Q)]?
#   Wait: if best < phi, then what IS best_c = 1 - 1/best?!
print(f"\n  Note: 1 - 1/best for K=10 = {1.0 - 1.0/best:.8f} (vs c0 = {c0:.8f})")
