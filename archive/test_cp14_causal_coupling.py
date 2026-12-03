import math, numpy as np, torch

torch.set_num_threads(4)

def h_s(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def eval_causal_coupling(probs, n, theta=0.5, mode='mix'):
    """Exact evaluation of the Causal Coupling (A, B) along order 0,1,...,n-1!
    mode='mix': with prob theta comonotone, prob 1-theta independent.
    mode='opt': choose coupling r*(x,y) = argmax_{r in [max(x,y), min(1,x+y)]} h(r) at EVERY step!
    Returns H(mu), H(A U B), chain_lb = sum_i H((A U B)_i | A_<i, B_<i)."""
    N = 1 << n
    # Build conditional probabilities X_i(prefix) for prefix of length i (0..2^i-1)
    # Use bit order 0, 1, ..., n-1 (LSB first)
    cond_p = []
    for i in range(n):
        arr = np.zeros(1 << i)
        for pref in range(1 << i):
            # sum over suffix bits i..n-1
            p0 = 0.0; p1 = 0.0
            for suf in range(1 << (n - 1 - i)):
                x0 = pref | (suf << (i + 1))
                x1 = pref | (1 << i) | (suf << (i + 1))
                p0 += probs[x0]; p1 += probs[x1]
            arr[pref] = p1 / (p0 + p1) if (p0 + p1) > 1e-15 else 0.0
        cond_p.append(arr)

    # Propagate joint distribution J(a_pref, b_pref) of size (2^i, 2^i)
    J = np.array([[1.0]])
    chain_lb = 0.0
    for i in range(n):
        m = 1 << i
        J_next = np.zeros((2 * m, 2 * m))
        for a in range(m):
            x = cond_p[i][a]
            for b in range(m):
                w = J[a, b]
                if w <= 1e-15: continue
                y = cond_p[i][b]
                if mode == 'mix':
                    # Comonotone: P(1,1)=min(x,y), P(1,0)=max(x-y,0), P(0,1)=max(y-x,0), P(0,0)=1-max(x,y)
                    p11_c = min(x, y); p00_c = 1.0 - max(x, y)
                    p10_c = max(x - y, 0.0); p01_c = max(y - x, 0.0)
                    # Indep:
                    p11_i = x * y; p00_i = (1.0 - x) * (1.0 - y)
                    p10_i = x * (1.0 - y); p01_i = (1.0 - x) * y
                    p00 = theta * p00_c + (1.0 - theta) * p00_i
                    p10 = theta * p10_c + (1.0 - theta) * p10_i
                    p01 = theta * p01_c + (1.0 - theta) * p01_i
                    p11 = theta * p11_c + (1.0 - theta) * p11_i
                elif mode == 'opt':
                    # Choose r = P(A_i U B_i = 1) in [max(x,y), min(1, x+y)] closest to 0.5!
                    r_lo = max(x, y); r_hi = min(1.0, x + y)
                    r = min(max(0.5, r_lo), r_hi)
                    p00 = 1.0 - r
                    p11 = x + y - r
                    p10 = r - y
                    p01 = r - x
                elif mode == 'anti':
                    # Countermonotone: r = min(1, x+y)
                    r = min(1.0, x + y)
                    p00 = 1.0 - r; p11 = x + y - r; p10 = r - y; p01 = r - x
                r_or = 1.0 - p00
                chain_lb += w * h_s(r_or)
                J_next[a, b] += w * p00
                J_next[a | (1 << i), b] += w * p10
                J_next[a, b | (1 << i)] += w * p01
                J_next[a | (1 << i), b | (1 << i)] += w * p11
        J = J_next

    # Marginal of A U B
    z = np.zeros(N)
    for a in range(N):
        for b in range(N):
            if J[a, b] > 1e-15:
                z[a | b] += J[a, b]
    H_mu = float(-np.sum(probs[probs > 1e-15] * np.log2(probs[probs > 1e-15])))
    H_Z = float(-np.sum(z[z > 1e-15] * np.log2(z[z > 1e-15])))
    return H_mu, H_Z, chain_lb

def make_uc(elems, n):
    v = np.zeros(1 << n)
    for x in elems: v[x] = 1.0 / len(elems)
    return v

# Build Moffat 4-bit (q=0.3589, lam=0.0377) and Constant-weight slice C(5,2) (weight 2/5=0.40)
mof4 = np.zeros(16)
q, lam = 0.3589, 0.0377
for x in range(16):
    w = bin(x).count("1")
    mof4[x] = (1 - lam) * (q**w) * ((1 - q)**(4 - w))
mof4[15] += lam

# Moffat 4-bit with bit 0 duplicated twice -> 6-bit!
mof6_dup = np.zeros(64)
for x in range(16):
    b0 = x & 1
    y = x | (b0 << 4) | (b0 << 5)
    mof6_dup[y] = mof4[x]

slice52 = np.zeros(32)
c52 = [x for x in range(32) if bin(x).count("1") == 2]
for x in c52: slice52[x] = 1.0 / len(c52)

cases = [
    ("Cube {0,1}^4", make_uc(list(range(16)), 4), 4),
    ("Chain C_5 (4-bit)", make_uc([0,1,3,7,15], 4), 4),
    ("A_3 (4-bit)", make_uc([0,1,2,3,4,5,6,7,15], 4), 4),
    ("K_{2,3} (5-bit)", make_uc([0,1,2,3] + [3|(b<<2) for b in range(1,8)], 5), 5),
    ("Moffat 4-bit (NON-UC!)", mof4, 4),
    ("Moffat 6-bit dup (NON-UC!)", mof6_dup, 6),
    ("Slice C(5,2) p=0.40 (NON-UC!)", slice52, 5),
]

print("=== THEOREM 32: CAUSAL COUPLING TEST (MIX theta=0.5, OPT h*, ANTI) ===", flush=True)
for name, dist, n in cases:
    H, HZ0, lb0 = eval_causal_coupling(dist, n, 0.0, 'mix')
    _, HZm, lbm = eval_causal_coupling(dist, n, 0.5, 'mix')
    _, HZo, lbo = eval_causal_coupling(dist, n, 0.0, 'opt')
    _, HZa, lba = eval_causal_coupling(dist, n, 0.0, 'anti')
    print(f"  {name:30s}: H={H:.4f} | Z0: {HZ0-H:+.4f}(lb {lb0-H:+.4f}) | mix.5: {HZm-H:+.4f}(lb {lbm-H:+.4f}) | OPT: {HZo-H:+.4f}(lb {lbo-H:+.4f}) | ANTI: {HZa-H:+.4f}(lb {lba-H:+.4f})", flush=True)
