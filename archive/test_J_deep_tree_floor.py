import math, numpy as np, torch

torch.set_num_threads(4)

def h2(p):
    if p <= 0.0 or p >= 1.0: return 0.0
    return -p*math.log2(p) - (1.0-p)*math.log2(1.0-p)

def C_pair_np(a, b, n):
    if n == 0: return 0.0
    h = 1 << (n - 1)
    a0, a1 = a[:h], a[h:]
    b0, b1 = b[:h], b[h:]
    pa = a1.sum(); pb = b1.sum()
    mx = max(pa, pb); mn = min(pa, pb)
    res = h2(mx)
    if 1.0 - mx > 1e-15:
        res += (1.0 - mx) * C_pair_np(a0 / (1.0 - pa), b0 / (1.0 - pb), n - 1)
    if pb - pa > 1e-15:
        res += (pb - pa) * C_pair_np(a0 / (1.0 - pa), b1 / pb, n - 1)
    if pa - pb > 1e-15:
        res += (pa - pb) * C_pair_np(a1 / pa, b0 / (1.0 - pb), n - 1)
    if mn > 1e-15:
        res += mn * C_pair_np(a1 / pa, b1 / pb, n - 1)
    return res

def H_np(a):
    p = a[a > 1e-15]
    return float(-np.sum(p * np.log2(p)))

uc_fams = []
for mask in range(1, 256):
    elems = [u for u in range(8) if (mask >> u) & 1]
    if len(elems) < 2: continue
    ok = True
    for x in elems:
        for y in elems:
            if not ((mask >> (x | y)) & 1):
                ok = False; break
        if not ok: break
    if ok:
        v = np.zeros(8)
        for x in elems: v[x] = 1.0 / len(elems)
        uc_fams.append((elems, v))

M = len(uc_fams)
H_np_arr = np.array([H_np(v) for _, v in uc_fams])
P_np_arr = np.zeros((M, 3))
for i, (_, v) in enumerate(uc_fams):
    for j in range(3):
        P_np_arr[i, j] = sum(v[u] for u in range(8) if (u >> (2 - j)) & 1)
C_np_arr = np.zeros((M, M))
for i in range(M):
    for j in range(i, M):
        c = C_pair_np(uc_fams[i][1], uc_fams[j][1], 3)
        C_np_arr[i, j] = C_np_arr[j, i] = c

H_t = torch.tensor(H_np_arr, dtype=torch.float64)
P_t = torch.tensor(P_np_arr, dtype=torch.float64)
C_t = torch.tensor(C_np_arr, dtype=torch.float64)

# WAIT A SECOND!! Notice:
# In ANY binary tree of depth D whose leaves are single UC families (with fresh prefix bits padded by 0),
# actually if we relax each leaf to a probability vector w_leaf in Delta_M? NO, a mixture of UC families is NOT
# automatically a valid single leaf unless built recursively!
# So let's build an EXACT recursive binary tree of depth D = 3 (8 leaves) and D = 4 (16 leaves) where each leaf
# IS a single UC family (or we optimize discrete leaves by simulated annealing + continuous internal weights q)!
# EVEN FASTER: Let's run batched PyTorch optimization over CONTINUOUS weights q_v at all 2^D - 1 internal nodes
# for B = 512 random/mutated discrete leaf assignments from the 113 UC families (depth D=2, D=3, D=4)!
# Wait: even better, include the killer triple + random + evolutionary mutation of discrete leaves!

def eval_tree_batch(leaf_idx, q_raw, D, sym_root=False):
    """
    leaf_idx: (B, 2^D) long tensor in [0, M-1]
    q_raw: (B, 2^D - 1) unconstrained logits for internal node weights q in (0.01, 0.99)
    Uses exact bilinear C extension (fresh prefix bits padded by 0 at each internal node).
    Returns: (max_p, max_viol, pref_max, leaf_p)
    """
    B = leaf_idx.shape[0]
    L = 1 << D
    # Initial one-hot weight vectors over M for each leaf: shape (B, L, M)
    W = torch.zeros((B, L, M), dtype=torch.float64)
    W.scatter_(2, leaf_idx.unsqueeze(2), 1.0)
    pref = torch.zeros((B, L), dtype=torch.float64) # max internal prefix marginal inside subtree
    max_viol = torch.full((B,), -1e9, dtype=torch.float64)

    q_all = 0.01 + 0.98 * torch.sigmoid(q_raw)
    ptr = 0
    for level in range(D - 1, -1, -1):
        num_nodes = 1 << level
        W_L = W[:, 0::2, :] # (B, num_nodes, M)
        W_R = W[:, 1::2, :]
        p_L = pref[:, 0::2]
        p_R = pref[:, 1::2]
        q = q_all[:, ptr:ptr + num_nodes]
        if level == 0 and sym_root:
            q = torch.full_like(q, 0.5)
        ptr += num_nodes

        # Exact H_L, H_R, C_LR:
        H_L = (W_L * H_t).sum(dim=2) # (B, num_nodes)
        H_R = (W_R * H_t).sum(dim=2)
        # C_LR = sum_{u,v} W_L[u] C[u,v] W_R[v]
        C_LR = ((W_L @ C_t) * W_R).sum(dim=2)

        if level == 0 and sym_root:
            v = C_LR - 0.5 * (H_L + H_R)
        else:
            # Strict < min(H_L, H_R) allows any q in (0, 1) as K -> infty!
            v = C_LR - torch.minimum(H_L, H_R) + 1e-4
        max_viol = torch.maximum(max_viol, v.max(dim=1).values)

        W = (1.0 - q).unsqueeze(2) * W_L + q.unsqueeze(2) * W_R
        if level == 0 and sym_root:
            # For Symmetrized Product on (A, B), we don't include root bit q=0.5, just avg marginals of A and B!
            pref = torch.maximum(0.5 * p_L, 0.5 * p_R)
        else:
            pref = torch.maximum(q, torch.maximum((1.0 - q) * p_L, q * p_R))

    # Root distribution W[:, 0, :]
    p_leaf = W[:, 0, :] @ P_t # (B, 3)
    max_p = torch.maximum(pref[:, 0], p_leaf.max(dim=1).values)
    return max_p, max_viol, pref[:, 0], p_leaf

def search_trees(D, sym_root=False, rounds=6, B=512, steps=180, seed=11):
    rng = np.random.default_rng(seed)
    L = 1 << D
    # Seed pool: mostly low-p UC families + full M
    low_ids = [i for i in range(M) if P_np_arr[i].max() <= 0.7]
    leaves = rng.choice(low_ids, size=(B, L))
    # Inject our killer triple [0,1,5], [4,5,7], [0,2,7] in first 32 slots!
    id_X = [i for i, (e, _) in enumerate(uc_fams) if e == [0, 1, 5]][0]
    id_Y = [i for i, (e, _) in enumerate(uc_fams) if e == [4, 5, 7]][0]
    id_Z = [i for i, (e, _) in enumerate(uc_fams) if e == [0, 2, 7]][0]
    for b in range(32):
        leaves[b] = rng.choice([id_X, id_Y, id_Z], size=L)

    best_val = 9.0; best_rec = None
    for rd in range(rounds):
        leaf_t = torch.tensor(leaves, dtype=torch.long)
        q_raw = (torch.randn((B, L - 1), dtype=torch.float64) * 0.8).requires_grad_(True)
        opt = torch.optim.Adam([q_raw], lr=0.08)
        for st in range(steps):
            opt.zero_grad()
            mp, mv, pr, pl = eval_tree_batch(leaf_t, q_raw, D, sym_root=sym_root)
            pen = 20.0 if st < steps // 2 else 150.0
            loss = (mp + pen * torch.clamp(mv + 1e-6, min=0.0)).sum()
            loss.backward(); opt.step()
        with torch.no_grad():
            mp, mv, pr, pl = eval_tree_batch(leaf_t, q_raw, D, sym_root=sym_root)
            feas = mv <= 1e-5
            score = torch.where(feas, mp, mp + 10.0 * torch.clamp(mv, min=0.0) + 1.0)
            if feas.any():
                fmp = torch.where(feas, mp, torch.full_like(mp, 9.0))
                bi = int(torch.argmin(fmp).item())
                if fmp[bi].item() < best_val:
                    best_val = fmp[bi].item()
                    best_rec = (leaves[bi].copy(), (0.01 + 0.98 * torch.sigmoid(q_raw[bi])).numpy().copy(),
                                pr[bi].item(), pl[bi].numpy().copy(), mv[bi].item())
            # Evolutionary mutation: keep top 64 by score, mutate rest!
            order = torch.argsort(score).numpy()
            elites = leaves[order[:64]]
            new_leaves = np.zeros_like(leaves)
            new_leaves[:64] = elites
            for b in range(64, B):
                if b < B - 64:
                    parent = elites[b % 64].copy()
                    n_mut = rng.integers(1, max(2, L // 2 + 1))
                    pos = rng.choice(L, size=n_mut, replace=False)
                    parent[pos] = rng.choice(M, size=n_mut)
                    new_leaves[b] = parent
                else:
                    new_leaves[b] = rng.choice(M, size=L)
            leaves = new_leaves
    tag = f"{'SymProd' if sym_root else 'SingleOrder-J'} depth D={D} ({L} leaves)"
    print(f"[{tag}] MIN max_p = {best_val:.6f}")
    if best_rec is not None:
        lv, qs, pr, pl, mv = best_rec
        print(f"   pref={pr:.5f}, p_leaf={np.round(pl, 5)}, max_v={mv:.6f}")
        print(f"   unique leaves={len(set(lv.tolist()))}, leaves={[uc_fams[u][0] for u in lv[:8]]}")

search_trees(D=2, sym_root=False, rounds=6, B=512, steps=150, seed=11)
search_trees(D=3, sym_root=False, rounds=8, B=512, steps=180, seed=12)
search_trees(D=4, sym_root=False, rounds=8, B=512, steps=180, seed=13)
search_trees(D=2, sym_root=True,  rounds=6, B=512, steps=150, seed=21)
search_trees(D=3, sym_root=True,  rounds=8, B=512, steps=180, seed=22)
search_trees(D=4, sym_root=True,  rounds=8, B=512, steps=180, seed=23)
