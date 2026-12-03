import numpy as np, torch

torch.set_num_threads(4)

YS = torch.linspace(0.0, 1.0, 81, dtype=torch.float64)
def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.where((x < 1e-12) | (x > 1.0 - 1e-12), torch.zeros_like(x),
                       -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))

HY = h_t(YS) # (G,)
HY2 = h_t(0.5 + 0.5 * YS) # (G,)

def test_relaxed_block(m=4, both_sides=False, self_cond=False, B=512, steps=1000, seed=42):
    torch.manual_seed(seed)
    # Variables: log_w (B, m), log_c (B, m, 3), log_d (B, m, 3), log_t (B,)
    log_w = torch.randn((B, m), dtype=torch.float64, requires_grad=True)
    log_c = torch.randn((B, m, 3), dtype=torch.float64, requires_grad=True)
    log_d = torch.randn((B, m, 3), dtype=torch.float64, requires_grad=True)
    log_t = torch.randn((B,), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([log_w, log_c, log_d, log_t], lr=0.05)
    best = 9.0; wit = None
    for step in range(steps):
        opt.zero_grad()
        w = torch.softmax(log_w, dim=1) # sum w_j = 1
        c = torch.softmax(log_c, dim=2) # (B, m, 3): c0, c1, c*
        d = torch.softmax(log_d, dim=2) # (B, m, 3): d0, d1, d*
        t = torch.sigmoid(log_t)

        c0, c1, cs = c[:, :, 0], c[:, :, 1], c[:, :, 2]
        d0, d1, ds = d[:, :, 0], d[:, :, 1], d[:, :, 2]

        HX = (w * cs).sum(dim=1)
        HY_v = (w * ds).sum(dim=1)
        Hmin = torch.minimum(HX, HY_v)

        # s_star_X(B, m) = max_y (c0*h(y) + cs*h((1+y)/2))
        sX = (c0.unsqueeze(2) * HY.view(1, 1, -1) + cs.unsqueeze(2) * HY2.view(1, 1, -1)).max(dim=2).values
        sY = (d0.unsqueeze(2) * HY.view(1, 1, -1) + ds.unsqueeze(2) * HY2.view(1, 1, -1)).max(dim=2).values

        # Averaged M_ind(X, Y) and M_ind(Y, X):
        MXY = (w * (d0 * cs + ds * sX)).sum(dim=1)
        MYX = (w * (c0 * ds + cs * sY)).sum(dim=1)

        viols = [0.05 - Hmin, MXY - Hmin]
        if both_sides:
            viols.append(MYX - Hmin)
        if self_cond:
            MXX = (w * (c0 * cs + cs * sX)).sum(dim=1)
            MYY = (w * (d0 * ds + ds * sY)).sum(dim=1)
            viols.append(MXX - HX)
            viols.append(MYY - HY_v)
        viol = torch.stack(viols, dim=1).max(dim=1).values

        PX = c1 + 0.5 * cs
        PY = d1 + 0.5 * ds
        # Also impose that X and Y individually have max_p >= 0.5? Check WITHOUT first!
        obj = ((1.0 - t).unsqueeze(1) * PX + t.unsqueeze(1) * PY).max(dim=1).values
        pen = 20.0 if step < 300 else (150.0 if step < 650 else 600.0)
        loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 50 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-6
                if f.any():
                    fo = torch.where(f, obj, torch.full_like(obj, 9.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best:
                        best = fo[bi].item()
                        wit = (w[bi].numpy().copy(), c[bi].numpy().copy(), d[bi].numpy().copy(),
                               PX[bi].numpy().copy(), PY[bi].numpy().copy(), t[bi].item(),
                               HX[bi].item(), HY_v[bi].item(), MXY[bi].item(), MYX[bi].item())
    print(f"[RELAXED BLOCK m={m}, both={str(both_sides):5s}, self={str(self_cond):5s}] MIN max_p = {best:.6f}")
    if wit is not None:
        w0, c0v, d0v, px0, py0, t0, hx0, hy0, mxy0, myx0 = wit
        print(f"   t={t0:.4f} | HX={hx0:.4f}, HY={hy0:.4f}, MXY={mxy0:.4f}, MYX={myx0:.4f}")
        print(f"   w={np.round(w0,3)} | PX={np.round(px0,3)} | PY={np.round(py0,3)}")
        print(f"   c(0,1,*)={np.round(c0v,3).tolist()}")
        print(f"   d(0,1,*)={np.round(d0v,3).tolist()}")

test_relaxed_block(m=2, both_sides=False, self_cond=False, seed=1)
test_relaxed_block(m=2, both_sides=True,  self_cond=False, seed=2)
test_relaxed_block(m=2, both_sides=True,  self_cond=True,  seed=3)
test_relaxed_block(m=4, both_sides=True,  self_cond=True,  seed=4)
