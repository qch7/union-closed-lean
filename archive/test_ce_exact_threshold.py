import math, numpy as np
from scipy.optimize import minimize

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

print("=== 1. Exact threshold for alpha*delta_0 + beta*delta_1 + gamma*Bern(q)^n ===")
# Constraint: alpha + beta + gamma = 1, alpha >= 0, beta >= 0, gamma > 0
# CE - H = gamma * [ (1 - 2*beta - gamma)*h(q) + gamma*q*(1-q)*log2((1-q)/q) ] <= 0
# Let r(q) = q*(1-q)*log2((1-q)/q) / h(q).
# Condition: 2*beta >= 1 - gamma*(1 - r(q)), and alpha = 1 - beta - gamma >= 0 => 2*beta <= 2 - 2*gamma.
# Feasible gamma: 1 - gamma*(1 - r(q)) <= 2 - 2*gamma => gamma*(1 + r(q)) <= 1 => gamma <= 1 / (1 + r(q))!
# Wait: also beta >= 0!
# Minimize p = beta + gamma*q = 0.5 + 0.5*gamma*(2*q - 1 + r(q)) over gamma in [0, min(1, 1/(1+r(q)))]!
best_p = 1.0
best_q = 0.0
for q in np.linspace(1e-5, 0.99999, 10000):
    hq = h_bin(q)
    rq = q * (1 - q) * math.log2((1 - q) / q) / hq
    B = 2 * q - 1 + rq
    if B < 0:
        # maximize gamma subject to beta >= 0 and alpha >= 0
        # 2*beta = 1 - gamma*(1 - rq) >= 0 (if 1-rq > 0 then gamma <= 1/(1-rq))
        # alpha >= 0 => gamma <= 1 / (1 + rq) (since 1+rq > 0 for all q!)
        g_max = min(1.0, 1.0 / (1.0 + rq))
        if 1 - rq > 0:
            g_max = min(g_max, 1.0 / (1.0 - rq))
        p_val = 0.5 + 0.5 * g_max * B
        if p_val < best_p:
            best_p = p_val
            best_q = q
            best_g = g_max
            best_b = 0.5 * (1 - g_max * (1 - rq))
            best_a = 1 - best_b - g_max
print(f"  EXACT minimum for (delta_0, delta_1, Bern(q)^n): p* = {best_p:.8f} at q={best_q:.6f}, alpha={best_a:.6f}, beta={best_b:.6f}, gamma={best_g:.6f}")

print("\n=== 2. Check K-Bernoulli mixture (including q=0 and q=1 spikes!) ===")
# Let mu = sum_{j=1}^K w_j Bern(q_j)^n, with q_0=0 (delta_0), q_{K-1}=1 (delta_1), and K-2 interior q_j!
# Wait: if w_{K-1} > 0 (spike at 11..1), does -(1/n) log2 mu(C) for C ~ Bern(q_{jk})^n EVER pick l=K-1?
# NO! Because q_{K-1} = 1 gives -log2(1 - q_{K-1}) = +inf unless q_{jk} = 1 (i.e. j=K-1 or k=K-1)!
# So for j=K-1 or k=K-1: cost is 0.
# For j=0 and k=0: cost is 0.
# For all other pairs (j, k): q_{jk} in (0, 1), so cost is min_{l in interior} [-q_{jk} log2 q_l - (1-q_{jk}) log2(1-q_l)]!
def eval_mix_with_spikes(alpha, beta, w_int, q_int):
    # alpha + beta + sum(w_int) = 1
    q = np.clip(q_int, 1e-12, 1.0 - 1e-12)
    logq = np.log2(q)
    log1mq = np.log2(1.0 - q)
    hq = -(q * logq + (1.0 - q) * log1mq)
    H = float(np.sum(w_int * hq))
    if H < 1e-12:
        return 1.0, float(beta + np.sum(w_int * q))
    # pairs (0, j) and (j, 0): prob 2*alpha*w_j, q_{0j} = q_j, best l is l=j giving h(q_j)!
    CE = 2.0 * alpha * H
    # pairs (j, k) in interior:
    qjk = q[:, None] + q[None, :] - q[:, None] * q[None, :]
    vals = -qjk[:, :, None] * logq[None, None, :] - (1.0 - qjk[:, :, None]) * log1mq[None, None, :]
    best = np.min(vals, axis=2)
    CE += float(np.sum((w_int[:, None] * w_int[None, :]) * best))
    p = float(beta + np.sum(w_int * q))
    return (CE - H) / H, p

np.random.seed(0)
for M in [1, 2, 3, 4]: # M interior Bernoullis + alpha*delta_0 + beta*delta_1
    best_p_found = 1.0
    best_info = None
    for trial in range(80):
        # optimize p directly subject to CE - H <= 0 via penalty
        x0 = np.random.randn(2 + 2*M) * 1.5
        def obj(x):
            xc = np.clip(x, -12, 12)
            ww = np.exp(xc[:M+2] - np.max(xc[:M+2])); ww /= np.sum(ww)
            alpha, beta, w_int = ww[0], ww[1], ww[2:]
            q_int = 1.0 / (1.0 + np.exp(-xc[M+2:]))
            rat, p = eval_mix_with_spikes(alpha, beta, w_int, q_int)
            return p + 20.0 * max(0.0, rat)**2 + 2.0 * max(0.0, rat)
        res = minimize(obj, x0, method='Nelder-Mead', options={'maxiter': 1500})
        xc = np.clip(res.x, -12, 12)
        ww = np.exp(xc[:M+2] - np.max(xc[:M+2])); ww /= np.sum(ww)
        alpha, beta, w_int = ww[0], ww[1], ww[2:]
        q_int = 1.0 / (1.0 + np.exp(-xc[M+2:]))
        rat, p = eval_mix_with_spikes(alpha, beta, w_int, q_int)
        if rat <= 1e-4 and p < best_p_found:
            best_p_found = p
            best_info = (alpha, beta, w_int, q_int, rat)
    print(f"  M={M} interior Bernoullis + spikes: min p* = {best_p_found:.6f} | info: a={best_info[0]:.4f}, b={best_info[1]:.4f}, w={np.round(best_info[2],4)}, q={np.round(best_info[3],4)}, rat={best_info[4]:+.6f}")

print("\n=== 3. Check 3-layer spike + cloud + top-spike (delta_0 + delta_1 + small-weight cloud)! ===")
# Wait: what if mu = alpha*delta_0 + beta*delta_1 + gamma * Unif(all sets of size k) for fixed k, m -> inf?!
# WAIT A SECOND!! CHECK THAT ANALYTICALLY RIGHT NOW!!
# Suppose mu = alpha*delta_0 + beta*delta_1 + gamma * Unif(C(m, 1)) (singletons!!) + epsilon * Unif(C(m, 2))!!
# Hold on! If A, B are singletons, A U B is a 2-set!
# If mu puts mass gamma_1 on singletons (C(m, 1) = m sets) and mass gamma_2 on 2-sets (C(m, 2) ~ m^2/2 sets):
# - H(mu) ~ gamma_1 * log2(m) + gamma_2 * 2*log2(m) = (gamma_1 + 2*gamma_2) log2(m)!
# - When A, B are both singletons (prob gamma_1^2), A U B is a 2-set, so -log2 mu(A U B) ~ 2*log2(m)!
# - When A is 1-set and B is 2-set, A U B is a 3-set (if no 3-sets, +inf; if 3-sets have mass gamma_3, ~3*log2(m))!
# WAIT: what if mu puts mass on ALL sets of size k AND on ALL sets of size 2k? Still H increases!
# WHAT IF mu puts mass on a HUGE single block: e.g. beta*delta_1 + gamma*Unif(C(m, k)) with k = alpha_0 * m? That's Bern(q)^m!
# WHAT IF mu = (1 - beta)*Unif(all sets of size <= 1) + beta*delta_1? No, union of two 1-sets is a 2-set!
# WHAT IF mu = beta*delta_1 + gamma*Unif(2^{[n]})? We already proved p* = 0.50!
# WHAT IF mu puts mass on a *CHAIN* or *L-layer* distribution where A U B ALWAYS hits delta_1?!
# WAIT A SECOND!! STOP EVERYTHING!!
# TEST THIS DISTRIBUTION RIGHT NOW:
# Let mu = beta * delta_{[n]} + (1 - beta) * Unif(all sets of size n - 1)?!
# NO! Sets of size n - 1 have p_i = 1 - 1/n ~ 1!
# WHAT ABOUT: mu = beta * delta_{[n]} + (1 - beta) * Unif(S_1, S_2, ..., S_K) where EVERY S_i U S_j = [n]?!
# WAIT A SECOND!!
# CAN WE HAVE K SETS S_1, ..., S_K SUCH THAT S_i U S_j = [n] FOR ALL i != j, AND MAX p_i < 0.44?!
# CHECK!! If S_i U S_j = [n] for all i != j, then the COMPLEMENTS S_i^c are PAIRWISE DISJOINT!!
# So sum_{i=1}^K |S_i^c| <= n => average |S_i^c| <= n/K => average |S_i| >= n*(1 - 1/K)!!
# For K = 2: S_1 = {1..n/2}, S_2 = {n/2+1..n} -> average p_i = 1/2 (plus beta*delta_{[n]} makes p_i > 1/2!)!
# For K >= 3: average p_i >= 1 - 1/K >= 2/3!!
# WHAT ABOUT: A_1, ..., A_K where A_i U A_j = [n] with high prob?!
# Let's check with PyTorch on n = 2, 3, 4, 5, 6 directly minimizing p subject to CE <= H!
