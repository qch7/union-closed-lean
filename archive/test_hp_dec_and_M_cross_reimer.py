import math, random, numpy as np, torch

torch.set_num_threads(4)

def sub_H_fast(elems, mask):
    counts = {}
    for e in elems:
        p = e & mask
        counts[p] = counts.get(p, 0) + 1
    N = len(elems)
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def chain_H(elems, order):
    m = 0; prev = 0.0; out = []
    for b in order:
        m |= (1 << b)
        cur = sub_H_fast(elems, m)
        out.append(cur - prev)
        prev = cur
    return out

def pH_dec(elems, n):
    N = len(elems)
    if N <= 1: return 1.0, []
    ps = [sum(1 for e in elems if (e >> b) & 1) / N for b in range(n)]
    order = sorted(range(n), key=lambda b: -ps[b])
    hs = chain_H(elems, order)
    H = math.log2(N)
    return sum(hs[i] * ps[order[i]] for i in range(n)) / H, [ps[b] for b in order]

def close_uc(gens, cap=3000):
    s = set(gens); lst = list(s); idx = 0
    while idx < len(lst):
        a = lst[idx]
        for j in range(idx + 1):
            u = a | lst[j]
            if u not in s:
                s.add(u); lst.append(u)
                if len(lst) > cap: return None
        idx += 1
    return tuple(lst)

# ==============================================================================
# PART 1: HUNT FOR "UNIQUE ABUNDANT" / LOW-p1 / LOW-pH_dec UC FAMILIES!
# ==============================================================================
print("=== PART 1: UNIQUE-ABUNDANT & LOW-pH_dec HUNT ===")
# Construction A: F = ({0} x F0) U ({1} x F1), where F1 is a UC family on [m],
# and F0 is ANY UC sub-family of Stab(F1) = {S : S U T in F1 for all T in F1}!
# Try to make |F0| ~ |F1| (so p_new ~ 0.5) while ALL other bits have p_j < 0.5!
rng = random.Random(2026)

def compute_stab(F1, m):
    s1 = set(F1)
    stab = []
    for x in range(1 << m):
        ok = True
        for y in F1:
            if (x | y) not in s1:
                ok = False; break
        if ok:
            stab.append(x)
    return stab

best_pH = 9.0; best_wit = None
best_second_p = 9.0; best_uab = None # families with p_1 >= 0.5 and smallest p_2 when p_1 is close to 0.5
# Also track min (p_1 - 0.5) among families where p_2 < 0.5!
min_p1_unique = 9.0; wit_unique = None

for m in [4, 5, 6, 7]:
    trials = 800 if m <= 6 else 200
    for t in range(trials):
        # Generate diverse F1: either random UC without 0, or upset of random antichain
        if t % 2 == 0:
            # Upset of random antichain of size 2..5
            k = rng.randint(2, min(6, m + 1))
            mins = [rng.randint(1, (1 << m) - 1) for _ in range(k)]
            F1 = [x for x in range(1 << m) if any((x & a) == a for a in mins)]
        else:
            # Random UC family (mostly without empty set!)
            k = rng.randint(2, 5)
            gens = rng.sample(range(1, 1 << m), k)
            F1 = close_uc(gens, cap=200)
            if F1 is None or len(F1) < 2: continue
        if len(F1) < 2 or len(F1) > 120: continue
        stab = compute_stab(F1, m)
        if len(stab) < 2: continue
        # Pick F0 subset of stab that is UC and tries to anti-correlate with F1!
        # Compute bit frequencies of F1
        p1 = [sum(1 for e in F1 if (e >> b) & 1) / len(F1) for b in range(m)]
        # Score elements of stab by dot(x, p1): prefer low dot(x, p1) so p0 is low where p1 is high!
        stab_sorted = sorted(stab, key=lambda x: sum(((x >> b) & 1) * p1[b] for b in range(m)))
        for strat in range(4):
            if strat == 0:
                # Take prefix of stab_sorted and close under union (capped at len(F1))
                kk = min(len(stab_sorted), rng.randint(2, max(2, min(8, len(stab_sorted)))))
                gens0 = stab_sorted[:kk]
            elif strat == 1:
                gens0 = [0] + rng.sample(stab_sorted[:max(2, len(stab_sorted)//2)], min(rng.randint(2, 5), max(1, len(stab_sorted)//2)))
            elif strat == 2:
                # Specifically avoid elements with bits where p1 is highest
                gens0 = [0] + rng.sample(stab, min(rng.randint(2, 5), len(stab)))
            else:
                gens0 = stab_sorted[:min(len(stab_sorted), 4)]
            F0 = close_uc(gens0, cap=len(F1) + 20)
            if F0 is None or len(F0) < 2: continue
            # Verify F0 subset of stab (automatically true since stab is UC!)
            fam = list(F0) + [(1 << m) | e for e in F1]
            val, ps_ord = pH_dec(fam, m + 1)
            if val < best_pH:
                best_pH = val; best_wit = (m + 1, len(F0), len(F1), ps_ord[:6])
            if len(ps_ord) >= 2 and ps_ord[1] < 0.5:
                if ps_ord[0] < min_p1_unique:
                    min_p1_unique = ps_ord[0]
                    wit_unique = (m + 1, len(F0), len(F1), val, [round(x, 4) for x in ps_ord])

print(f"  Stab(F1) search: MIN pH_dec = {best_pH:.6f} | wit={best_wit}")
print(f"  Unique-abundant (p_2 < 0.5): MIN p_1 = {min_p1_unique:.6f} | wit={wit_unique}")

# Construction B: Known literature hard families!
# 1) Poonen / Roberts-Simpson / Bošnjak-Marković / Renaud / Frankl-extremal:
#    Check ALL UC families generated by:
#    - K_n^c / complements of graphs / projective planes (Fano plane!)
#    - Symmetric families {empty} U {S : |S| >= k}
#    - Twin-element / "nearly 1/2" families: F0 = {empty} U {all sets of size >= k on A}, F1 = ...
#    - Renaud (1991) / Poonen (1992) family on 7 elements (Fano plane lines + supersets + empty)!
fano_lines = [
    0b0000111, 0b0011001, 0b0101010, 0b0110100,
    0b1001100, 0b1010010, 0b1100001
] # wait check pairs:
# Standard Fano on {0,1,2,3,4,5,6}:
fano_lines = [
    (0,1,2), (0,3,4), (0,5,6), (1,3,5), (1,4,6), (2,3,6), (2,4,5)
]
fano_masks = [sum(1 << b for b in L) for L in fano_lines]
for extra in [[0], [0, 1], [0, 1, 2], [0, 1, 2, 4]]:
    fam = close_uc(extra + fano_masks, cap=5000)
    val, ps = pH_dec(fam, 7)
    print(f"  Fano+{extra}: |F|={len(fam)}, pH_dec={val:.6f}, p_top3={[round(x,4) for x in ps[:3]]}")

# Check ALL symmetric threshold families {0} U {S : |S| >= k} on n=3..11
min_sym = 9.0
for n in range(3, 12):
    for k in range(1, n + 1):
        fam = [0] + [x for x in range(1 << n) if x.bit_count() >= k]
        val, ps = pH_dec(fam, n)
        if val < min_sym: min_sym = val
print(f"  Symmetric threshold families (n=3..11): MIN pH_dec = {min_sym:.6f}")

# ==============================================================================
# PART 2: EXACT CONNECTION BETWEEN M_ind(A, supp(B)) <= min(H_A, H_B) AND CROSS-REIMER!
# ==============================================================================
print("\n=== PART 2: DOES M_ind(A, supp(B)) <= min(H_A, H_B) IMPLY CROSS-REIMER?! ===")
# Test continuously on d = 2, 3, 4:
# Given distributions mu_A, mu_B on {0,1}^d satisfying:
#   (C1) M_ind(mu_A, supp(mu_B)) <= min(H(mu_A), H(mu_B))
#   (C2) optionally also M_ind(mu_B, supp(mu_A)) <= min(H(mu_A), H(mu_B))
#   (C3) optionally also M_self(A) <= H(A), M_self(B) <= H(B)
# Minimize:
#   CR(A, B) / H(A)  where CR(A, B) = sum_k (H_k^A * p_k^B + H_k^B * p_k^A)
#   and also sum_k H_k^A * p_k^B / H(A)!

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def compute_M_ind_pair(muA, suppB, m, G=41):
    # suppB is bool (N, 2^m)
    N = muA.shape[0]
    YS = torch.linspace(0.0, 1.0, G, dtype=torch.float64)
    V = torch.zeros((N, 1 << m), dtype=torch.float64)
    has = suppB.clone()
    ms = [None] * (m + 1)
    ms[m] = muA
    for k in range(m - 1, -1, -1):
        ms[k] = ms[k + 1].view(N, 1 << k, 2).sum(dim=2)
    for k in range(m - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(N, K, 2)
        mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:, :, 1] / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        q3 = q.unsqueeze(2)
        ys3 = YS.view(1, 1, G)
        r = q3 + ys3 - q3 * ys3
        phi = (mk.unsqueeze(2) * h_t(r)).sum(dim=1) # (N, G)
        V2 = V.view(N, K, 2)
        b2 = has.view(N, K, 2)
        has = b2[:, :, 0] | b2[:, :, 1]
        cand = phi.unsqueeze(1) + (1.0 - YS).view(1, 1, G) * V2[:, :, 0:1] + YS.view(1, 1, G) * V2[:, :, 1:2]
        V = torch.where(
            b2[:, :, 0] & b2[:, :, 1],
            cand.max(dim=2).values,
            torch.where(
                b2[:, :, 0], phi[:, 0:1] + V2[:, :, 0],
                torch.where(b2[:, :, 1], phi[:, -1:] + V2[:, :, 1], torch.zeros_like(V2[:, :, 0]))
            )
        )
    return V[:, 0]

def compute_chain_H_simple(mu, d):
    B = mu.shape[0]
    ms = [None]*(d+1); ms[d] = mu
    for k in range(d-1, -1, -1):
        ms[k] = ms[k+1].view(B, 1<<k, 2).sum(dim=2)
    H_step = []
    for k in range(d):
        K = 1<<k; m2 = ms[k+1].view(B, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:,:,1]/torch.where(mk>1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        H_step.append((mk * h_t(q)).sum(dim=1))
    H_step = torch.stack(H_step, dim=1)
    H_tot = H_step.sum(dim=1)
    return H_step, H_tot

def test_M_implies_CR(d=3, B=256, steps=350, symmetric=False, require_self=False):
    torch.manual_seed(123)
    N = 1 << d; idx = torch.arange(N)
    bmat = torch.stack([((idx >> (d-1-k)) & 1).to(torch.float64) for k in range(d)], dim=1)
    maskA = (torch.rand((B, N)) < 0.65).to(torch.float64)
    maskB = (torch.rand((B, N)) < 0.65).to(torch.float64)
    maskA[:B//4] = 1.0; maskB[:B//4] = 1.0
    for i in range(B):
        if maskA[i].sum() < 2: maskA[i, 0] = 1.0; maskA[i, N-1] = 1.0
        if maskB[i].sum() < 2: maskB[i, 0] = 1.0; maskB[i, N-1] = 1.0
    logA = (torch.randn((B, N), dtype=torch.float64)*1.2).requires_grad_(True)
    logB = (torch.randn((B, N), dtype=torch.float64)*1.2).requires_grad_(True)
    opt = torch.optim.Adam([logA, logB], lr=0.05)
    best_cr = 9.0; best_cr_sym = 9.0; wit = None
    for step in range(steps):
        opt.zero_grad()
        exA = torch.exp(logA - logA.max(dim=1, keepdim=True).values) * maskA
        exB = torch.exp(logB - logB.max(dim=1, keepdim=True).values) * maskB
        muA = exA / exA.sum(dim=1, keepdim=True)
        muB = exB / exB.sum(dim=1, keepdim=True)
        HA_step, HA = compute_chain_H_simple(muA, d)
        HB_step, HB = compute_chain_H_simple(muB, d)
        pA = muA @ bmat; pB = muB @ bmat
        M_AB = compute_M_ind_pair(muA, muB > 1e-8, d)
        viols = [0.2 - HA, 0.2 - HB, M_AB - torch.minimum(HA, HB)]
        if symmetric:
            M_BA = compute_M_ind_pair(muB, muA > 1e-8, d)
            viols.append(M_BA - torch.minimum(HA, HB))
        if require_self:
            M_AA = compute_M_ind_pair(muA, muA > 1e-8, d)
            M_BB = compute_M_ind_pair(muB, muB > 1e-8, d)
            viols.extend([M_AA - HA, M_BB - HB])
        viol = torch.stack(viols, dim=1).max(dim=1).values
        CR = (HA_step * pB + HB_step * pA).sum(dim=1) / torch.clamp(HA, min=1e-6)
        pen = 15.0 if step < 120 else (80.0 if step < 250 else 300.0)
        loss = (CR + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, CR, torch.full_like(CR, 9.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best_cr:
                        best_cr = fo[bi].item()
                        wit = (HA[bi].item(), HB[bi].item(), pA[bi].numpy().copy(), pB[bi].numpy().copy(), HA_step[bi].numpy().copy(), HB_step[bi].numpy().copy())
    tag = f"d={d} sym={symmetric} self={require_self}"
    print(f"  [{tag}] MIN CR(A,B)/H(A) = {best_cr:.6f}")
    if wit:
        print(f"     HA={wit[0]:.4f} HB={wit[1]:.4f} pA={np.round(wit[2],3)} pB={np.round(wit[3],3)}")

for d in [2, 3]:
    test_M_implies_CR(d=d, symmetric=False, require_self=False)
    test_M_implies_CR(d=d, symmetric=True, require_self=False)
    test_M_implies_CR(d=d, symmetric=True, require_self=True)
