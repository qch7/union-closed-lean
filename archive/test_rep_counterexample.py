import math, numpy as np

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

for p in [0.3821, 0.3825, 0.3830, 0.3850]:
    hp = h_bin(p)
    delta = (hp - h_bin(2*p - p*p)) / hp
    eps = 0.5 * delta / (1.0 - 2*p)
    T = int(math.ceil(0.5 / eps)) + 50
    # Use log-spaced log10(alpha) from -T*log10(2)-3 to 0, plus 1-alpha near 0
    # Work with log_t = log(-log(1-alpha)) directly!
    # Note: u_j = exp(-exp(log_t + j*log(2)))!
    # And 1-alpha = exp(-exp(log_t)).
    # For log_t < -T*log(2) - 5, all u_j > 0.99, so Rep sum ~ -delta, 3L <= +0.5*delta -> negative!
    # Check ALL log_t in [-T*log(2)-6, 15]:
    log_ts = np.linspace(-T * math.log(2) - 6.0, 15.0, 5000)
    max_total = -1e9
    worst_logt = 0.0
    ln2 = math.log(2.0)
    for lt in log_ts:
        # 1 - alpha = exp(-exp(lt))
        if lt > 3.5:
            one_minus_a = 0.0
        else:
            one_minus_a = math.exp(-math.exp(lt))
        # Find j range where lt + j*ln2 is in [-15, 4]:
        # For j such that lt + j*ln2 < -15: u_j = 1 -> gain_j = -delta!
        # For j such that lt + j*ln2 > 4: u_j = 0 -> gain_j = 0!
        j_low = max(1, int(math.floor((-15.0 - lt) / ln2)))
        j_high = min(T, int(math.ceil((4.0 - lt) / ln2)))
        s = max(0, min(T, j_low - 1)) * (-delta)
        for j in range(max(1, j_low), max(0, j_high) + 1):
            expo = -math.exp(lt + j * ln2)
            u = math.exp(expo)
            s += (h_bin(p + u * p * (1.0 - p)) - hp) / hp
        if lt < -T * ln2 - 4.0:
            g3 = eps * (1.0 - 2*p)
        else:
            g3 = -eps * one_minus_a
        tot = (s / T + g3) / (1.0 + eps)
        if tot > max_total:
            max_total = tot
            worst_logt = lt
    # Also check alpha -> 1^- explicitly: 1-a = eps_a -> 0
    # At 1-a -> 0: u_1 = (1-a)^2, so Rep gain ~ O((1-a)^2) while g3 = -eps*(1-a) < 0!
    print(f"p={p:.4f} (T={T}, eps={eps:.6f}): max_alpha [Delta_alpha / H] = {max_total:+.8f} at log_t={worst_logt:.2f}")
