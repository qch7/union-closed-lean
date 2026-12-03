import math, numpy as np

def D_vec(p):
    out = np.zeros_like(p, dtype=float)
    mask = (p > 0.0) & (p < 1.0)
    pm = p[mask]
    out[mask] = pm * (1.0 - pm) * np.log2((1.0 - pm) / pm)
    return out

def D_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def exact_avg_D(L, b):
    # O(L * b) via prefix sums! Wait: dp[m, r] depends on sum_{k=1}^m (1 - (m-k+1)/N) * dp[k-1, r]
    # = sum_{j=0}^{m-1} (1 - (m - j)/N) * dp[j, r]
    # = (1 - m/N) * sum_{j=0}^{m-1} dp[j, r] + (1/N) * sum_{j=0}^{m-1} j * dp[j, r]!!
    # EXACT O(L * b) TIME!!
    dp = np.zeros((L + 1, b + 1))
    # Precompute D_s sums? Or direct sum_{c=1}^m D_s(c / N)
    # Actually let's do r in outer loop, m in inner loop, wait: D(c / (m + 2^r)) depends on m+2^r,
    # Wait: for a fixed r, m goes 1..L, N = m + 2^r. Vectorize inner loop over c or just do L <= 1000!
    for r in range(0, b + 1):
        B = 1 << r
        s0 = 0.0 # sum_{j=0}^{m-1} dp[j, r]
        s1 = 0.0 # sum_{j=0}^{m-1} j * dp[j, r]
        for m in range(1, L + 1):
            N = m + B
            total = 0.0
            if r > 0:
                p_b = (m + (1 << (r - 1))) / N
                total += r * (D_s(p_b) + p_b * dp[m, r - 1])
            c = np.arange(1, m + 1, dtype=float)
            p_c = c / N
            sum_Dc = float(np.sum(p_c * (1.0 - p_c) * np.log2((1.0 - p_c) / p_c)))
            sum_rec = (1.0 - m / N) * s0 + (1.0 / N) * s1
            total += sum_Dc + sum_rec
            val = total / (m + r)
            dp[m, r] = val
            s0 += val
            s1 += m * val
    H = math.log2(L + (1 << b))
    return dp[L, b], H, dp[L, b] / H

print(f"{'L':>6} {'b':>4} {'H(U)':>8} {'E_pi[D_pi]':>12} {'ratio D/H':>12}", flush=True)
for b in [2, 4, 6, 8, 10, 12]:
    for mult in [0.5, 1, 2, 4, 8, 16]:
        L = max(1, int(round(mult * (1 << b))))
        if L > 4096: continue
        d, H, rat = exact_avg_D(L, b)
        print(f"{L:6d} {b:4d} {H:8.3f} {d:+12.6f} {rat:+12.6f}", flush=True)
