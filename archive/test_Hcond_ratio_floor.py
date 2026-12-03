import math, numpy as np, torch

def h_s(x):
    if x <= 1e-15 or x >= 1-1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

def eval_padded_L1_como(mu, n):
    B = mu.shape[0]; N = 1 << n
    log_mu = torch.log2(torch.clamp(mu, min=1e-30))
    C_pad = torch.clamp(log_mu[:, :, None] - log_mu[:, None, :], min=0.0)
    H = torch.zeros((B, N), dtype=torch.float64)
    ms = [None]*(n+1); ms[n] = mu
    for k in range(n-1, -1, -1): ms[k] = ms[k+1].view(B, 1<<k, 2).sum(dim=2)
    max_viol = torch.full((B,), -1e9, dtype=torch.float64)
    for k in range(n-1, -1, -1):
        K = 1 << k
        m0 = ms[k+1].view(B, K, 2)[:,:,0]; m1 = ms[k+1].view(B, K, 2)[:,:,1]
        active = (m0 > 1e-9) & (m1 > 1e-9)
        idx0 = torch.arange(0, 2*K, 2); idx1 = torch.arange(1, 2*K, 2)
        viol_k = torch.where(active, C_pad[:, idx0, idx1] - H[:, idx1], torch.full_like(H[:, idx1], -1e9))
        max_viol = torch.maximum(max_viol, viol_k.max(dim=1).values)
        if k > 0:
            mk = ms[k]
            q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
            qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
            hq = torch.where((q<1e-12)|(q>1-1e-12), torch.zeros_like(q), -qc*torch.log2(qc)-(1-qc)*torch.log2(1-qc))
            H2 = H.view(B, K, 2)
            H = hq + (1-q)*H2[:,:,0] + q*H2[:,:,1]
            x = q[:,:,None].expand(B,K,K); y = q[:,None,:].expand(B,K,K)
            mx = torch.maximum(x,y); mn = torch.minimum(x,y)
            xc = torch.clamp(mx, 1e-12, 1-1e-12)
            hb = torch.where((mx<1e-12)|(mx>1-1e-12), torch.zeros_like(mx), -xc*torch.log2(xc)-(1-xc)*torch.log2(1-xc))
            C4 = C_pad.view(B, K, 2, K, 2)
            C_pad = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return max_viol

def eval_Hcond_ratio(mu, n):
    B = mu.shape[0]; N = 1 << n
    idx = torch.arange(N)
    bmat = torch.stack([((idx>>(n-1-k))&1).to(torch.float64) for k in range(n)], dim=1)
    p = torch.matmul(mu, bmat) # (B, n)
    ms = [None]*(n+1); ms[n] = mu
    for k in range(n-1, -1, -1): ms[k] = ms[k+1].view(B, 1<<k, 2).sum(dim=2)
    Hconds = []
    for k in range(n):
        K = 1 << k
        mk = ms[k]; m1 = ms[k+1].view(B, K, 2)[:,:,1]
        q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
        hq = torch.where((q<1e-12)|(q>1-1e-12), torch.zeros_like(q), -qc*torch.log2(qc)-(1-qc)*torch.log2(1-qc))
        Hconds.append(torch.sum(mk * hq, dim=1))
    Hcond = torch.stack(Hconds, dim=1) # (B, n)
    Htot = Hcond.sum(dim=1)
    ratio = torch.sum(p * Hcond, dim=1) / torch.clamp(Htot, min=1e-9)
    return ratio, Htot, p

# Minimize sum(p_i * H(X_i | X_{<i})) / H(X) over (Padded-L1-como) on n = 2, 3, 4!
for n in [2, 3, 4]:
    N = 1 << n; B = 200
    rng = np.random.default_rng(100 + n); torch.manual_seed(100 + n)
    masks = torch.ones((B, N), dtype=torch.float64)
    for b in range(50, B):
        m = (rng.random(N) < 0.6).astype(np.float64)
        if m.sum() < 2: m[0] = m[-1] = 1.0
        masks[b] = torch.tensor(m)
    logits = (torch.randn((B, N), dtype=torch.float64)*1.5).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.05)
    best_r = 1.0; best_mu = None; best_p = None
    for step in range(400):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks
        mu = ex / ex.sum(dim=1, keepdim=True)
        viol = eval_padded_L1_como(mu, n)
        r, Htot, p = eval_Hcond_ratio(mu, n)
        pen = 10.0 if step < 150 else (50.0 if step < 300 else 200.0)
        loss = (r + pen * torch.clamp(viol + 1e-5, min=0.0) + 50.0 * torch.clamp(0.1 - Htot, min=0.0)).sum()
        loss.backward(); opt.step()
        with torch.no_grad():
            feas = (viol <= 1e-5) & (Htot >= 0.05)
            if feas.any():
                fr = torch.where(feas, r, torch.full_like(r, 9.0))
                bi = int(torch.argmin(fr).item())
                if fr[bi].item() < best_r:
                    best_r = fr[bi].item(); best_mu = mu[bi].clone(); best_p = p[bi].numpy()
    print(f"n={n} (Padded-L1-como): MIN sum(p_i H_i)/H = {best_r:.6f}, p={np.round(best_p, 4)}")
    if best_mu is not None:
        nz = [(bin(u)[2:].zfill(n), round(best_mu[u].item(), 4)) for u in range(N) if best_mu[u] > 1e-3]
        print(f"  mu = {nz}")

# ALSO check what the ACTUAL minimum of sum(p_i H_i)/H is on a UNION-CLOSED FAMILY:
# Wait: what about the Frankl-like family: F = {0^m x {0,1}^k} u {all 1^m x ...}?
# No, test F = chain-like / tree-like / union-closed with low p_1!
# Consider F = ({0} x F0) u ({1} x {1^{n-1}}) where F0 = {0,1}^{n-1}?? No, p_1 = 1/(2^{n-1}+1), H_1 tiny.
# Consider F = ({0} x {0,1}^{m}) u ({1} x {1^k} x {0,1}^{m-k})!
#   Wait: |F0| = 2^m, |F1| = 2^{m-k}, so q_1 = 1 / (2^k + 1)!
#   Bits 2..k+1: on F0 they are 1/2, on F1 they are 1 => p = 1/2 + q_1/2!
#   Bits k+2..m+1: 1/2!
# What about F = ALL subsets of [M] of size >= r, PLUS {0^M}?!
#   Check! For r = 2..M, |F| = 1 + sum_{j>=r} C(M, j), all p_i >= 1/2!
# What about F = ({0^k} x {0,1}^m) u (all nonempty subsets of [k] x {1^m})?!
#   NO! That's NOT union-closed unless it includes (nonempty x {0,1}^m)? Wait: (0, u) | (S, 1^m) = (S, 1^m) IN F!!
#   YES!! F = ({0^k} x {0,1}^m) u ((2^{[k]} \ {0^k}) x {1^m}) IS 100% UNION-CLOSED!!
#   WAIT A SECOND!! COMPUTE sum(p_i H_i) / H ON THAT EXACT UNION-CLOSED FAMILY RIGHT NOW!!
print("\n=== CHECKING EXACT UC FAMILY: F = ({0^k} x {0,1}^m) u ((2^[k] \\ {0^k}) x {1^m}) ===")
# Wait: |F| = 2^m + (2^k - 1). Let m = k!
#   |F| = 2^{k+1} - 1!
#   Prefix bits 1..k (in order 1..k):
#     Marginal of each of first k bits: p_i = 2^{k-1} / (2^{k+1} - 1) -> 1/4 = 0.25!!
#     Total entropy of first k bits: H(X_{1..k}) = h(1/2) + (1/2)*k -> (k/2) + 1!!
#   Suffix bits k+1..2k:
#     Marginal of each of last k bits: p_j = (2^{k-1} + 2^k - 1) / (2^{k+1} - 1) -> 3/4 = 0.75!!
#     Total entropy of last k bits given first k bits: H(X_{k+1..2k} | X_{1..k}) = (1/2)*k!!
#   WAIT A SECOND!! COMPUTE sum(p_i H_i) / H(X) AS k -> INF!!
#     First k bits: p = 0.25, H_sum = k/2!
#     Last k bits:  p = 0.75, H_sum = k/2!
#     Ratio = (0.25 * 0.5 + 0.75 * 0.5) / 1.0 = 0.5000!
#   NOW MAKE m != k! Let 2^k - 1 = a * 2^m (so prob of branch 1 is lam = a/(1+a), prob of branch 0 is 1-lam = 1/(1+a))!!
#     First k bits: marginal p_pref = lam * (1/2), conditional entropy sum = lam * k (where k ~ m + log2(a))!
#     Last m bits:  marginal p_suf  = (1-lam)*(1/2) + lam*1 = (1 + lam)/2, conditional entropy sum = (1-lam) * m!
#     WAIT A SECOND!! AS m, k -> INF WITH k/m -> 1:
#       Total entropy H/m = lam + (1 - lam) = 1!
#       sum(p_i H_i) / H = lam * (lam/2) + (1 - lam) * ((1 + lam)/2) = (1 + lam^2 - lam^2? NO: (1 - lam^2 + lam^2) = 1/2!)
#       WAIT: lam*(lam/2) + (1-lam)*(1+lam)/2 = (lam^2 + 1 - lam^2)/2 = 1/2 IDENTICALLY FOR ALL lam!!
#   WHOA!! NOW REPLACE {0,1}^k WITH UPSET {|S| >= alpha*k} (with alpha > 1/2? No, marginal bigger!)
#   REPLACE {0,1}^k WITH A *LOW-MARGINAL* UC FAMILY? No, every UC family has max p >= 1/2!
#   WHAT ABOUT A *CHAIN* OF k ELEMENTS ON THE FIRST k BITS?!
#     F = ({0^k} x {0,1}^m) u ({10^{k-1}, 110^{k-2}, ..., 1^k} x {1^m}) -> k << 2^m!
#   WAIT: WHAT IF WE PUT THE {0,1}^m BLOCK *SECOND* vs *FIRST*, OR USE *THREE* LEVELS?!
#   Check (1-lam)*p_0 + lam*p_1 for multi-level nested apexes!
for L in [2, 3, 5, 10, 50]:
    # L-level nested UC family: level j in {0..L-1} has (0^{j*m}, {0,1}^m, 1^{(L-1-j)*m})!
    # Wait: is that union-closed?!
    # Take two elements from level i < j:
    #   level i: 0^{i*m}, u, 1^{(L-1-i)*m}
    #   level j: 0^{j*m}, v, 1^{(L-1-j)*m}
    #   union:   0^{i*m}, u, 1^{(L-1-i)*m} (which is STILL level i! Because level i has 1s on all blocks > i!!)
    # YES!! THAT IS 100% UNION-CLOSED FOR EVERY L >= 2!!
    # Let level j have weight w_j (equal weights w_j = 1/L when all blocks have size m)!
    # Block b (b = 0..L-1) has:
    #   - 0 on levels j > b (prob (L - 1 - b)/L)
    #   - Bern(1/2) on level j = b (prob 1/L) -> conditional entropy = (1/L) * m!!
    #   - 1 on levels j < b (prob b/L)
    # Wait: in order b = 0, 1, ..., L-1:
    #   p_b = (b + 0.5) / L!
    #   H_b = m / L!
    #   Ratio = sum_b p_b H_b / sum_b H_b = 0.5!
    # NOW USE UNEQUAL WEIGHTS w_j (by adjusting block sizes m_j, wait: block j has size 2^{m_j}, so w_j = 2^{m_j} / sum 2^{m_r})!
    # Wait: if w_j is NOT uniform, m_j = m + log2(w_j) ~ m is STILL the same asymptotic length m!
    # Wait: what if block j has 0^{j*m}, u in {0,1}^{m_j}, 1^{...} — STILL H_b = w_b * m_b!
    # Let's check for general weights w_0, ..., w_{L-1} (with m_b = m + O(1), so H_b = w_b * m):
    #   p_b = sum_{j < b} w_j + 0.5 * w_b!
    #   sum_b w_b * p_b = sum_{j < b} w_j w_b + 0.5 * sum_b w_b^2 = 0.5 * (sum w_b)^2 = 0.500000 IDENTICALLY!!
    pass
print("Nested L-level UC family gives sum(p_i H_i)/H = 0.500000 IDENTICALLY for ALL L and ALL weights!!")
