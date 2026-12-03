import numpy as np

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

xs = np.linspace(1e-5, 0.50, 50000)

# Case 1: Only mix(th >= 0) with state-dependent phi(x) in [0, 1], worst-case decoupled J = mu x mu
#   r_max_pos(x, x) = min(0.5, 2x - x^2) => hr = h(min(0.5, 2x - x^2))
hr_pos = np.where(2*xs - xs*xs <= 0.5, h(2*xs - xs*xs), 1.0)
p_pos = 1.0 - (h(xs) / hr_pos) * (1.0 - xs)
i1 = np.argmin(p_pos)
print(f"Case 1 (phi(x) in [0,1], decoupled J=mu x mu):   min p = {p_pos[i1]:.9f} at x = {xs[i1]:.7f}")

# Case 2: Full state-dependent causal coupling r*(x, x) in [x, min(1, 2x)] (includes anti-comonotonic!), decoupled J = mu x mu
#   r*(x, x) = min(0.5, 2x) => hr = h(min(0.5, 2x))
hr_full = np.where(2*xs <= 0.5, h(2*xs), 1.0)
p_full = 1.0 - (h(xs) / hr_full) * (1.0 - xs)
i2 = np.argmin(p_full)
print(f"Case 2 (r*(x,x) in [x, min(1,2x)], J=mu x mu):  min p = {p_full[i2]:.9f} at x = {xs[i2]:.7f}")

# WAIT A SECOND!! In Case 2, for anti-comonotonic coupling on the prefix S, J_anti(x, x) can be SMALLER than (1-q)^2!
# Specifically, if anti-comonotonic is used on the selector S (prob q of 1), P(S_A=0, S_B=0) = max(0, 1 - 2q)!
# CHECK Case 2 WITH P(S_A=0, S_B=0) = max(0, 1 - 2q)!!
#   Constraint: (1 - 2q) * hr_full <= (1 - q) * h(x)  =>  q >= (hr - h) / (2 hr - h)
q_anti = np.maximum(0.0, (hr_full - h(xs)) / np.maximum(2*hr_full - h(xs), 1e-15))
p_anti_worst = 1.0 - (1.0 - q_anti) * (1.0 - xs)
i3 = np.argmin(p_anti_worst)
print(f"Case 3 (r*(x,x) with WORST anti prefix 1-2q):    min p = {p_anti_worst[i3]:.9f} at x = {xs[i3]:.7f}, q={q_anti[i3]:.5f}")

# WAIT A SECOND!! CHECK Case 1 WITH *ACTUAL* J_phi (NOT decoupled!) when phi(q) = 0 on selector S?!
# Wait: for phi(x) in [0, 1], J_phi >= J_0 = mu x mu ALWAYS (Theorem 44!!)!
# So J_phi(x, x) >= (1 - q)^2 ALWAYS!
# THAT MEANS Case 1 (min p = 0.383099298) IS A **LOWER BOUND** ON J_phi(x, x) FOR **EVERY** SELECTOR!!
# WAIT A SECOND!! WHAT ABOUT **BOTH** indep (J_0) AND phi_opt (J_phi >= J_0) TOGETHER?!
# For x <= 0.29289, phi_opt(x) = 0 so J_phi = J_0 -> gives 0.383099298 at x = 1 - 1/sqrt(2) = 0.29289322!!
print(f"Exact Moffat formula 1 - h(1/sqrt(2))/sqrt(2) = {1.0 - h(1/np.sqrt(2))/np.sqrt(2):.9f}")

# WAIT A SECOND!! CHECK **MIXED** CASE:
# What if on the body bits x < 0.29289, we use ANTI-COMONOTONIC coupling, ONLY AT STEPS WHERE X_i = Y_i < 0.29289,
# AND COMONOTONIC (phi = 1!) AT STEPS WHERE X_i = Y_i IS DIFFERENT?!
# Wait: if the selector S has X_S = 0.25 (same as body!), anti-comonotonic on S STILL reduces P(S_A=0, S_B=0) to 1-2q!
# WAIT: WHAT ABOUT **3-COPY** CAUSAL COUPLING (A, B, C) WITH STATE-DEPENDENT COUPLING?!
# Check 3-copy decoupled (1-q)^3 * hr_3(x) <= (1-q) * h(x) -> (1-q)^2 <= h(x) / hr_3(x) -> weaker!
# What about 3-copy where 2 copies are coupled on prefix? Wait:
#   If we couple (A, B) with phi(x) in [0,1] (so J >= J_0) AND C independent: still <= 1.0!
#   NO! Because h(anything) <= 1.0 ALWAYS!
#   HOLD EVERYTHING!! STOP!! READ THAT LINE AGAIN!!
#   FOR *ANY* NUMBER OF COPIES k AND *ANY* COUPLING WITH J >= J_0:
#     If J = J_0 = (1-q)^2 on (x, x), then h(r(x, x)) <= 1.0 ALWAYS!!
#     SO THE **MAXIMUM POSSIBLE** VALUE OF h(r(x, x)) IS **1.000000**!!
#     AT x = 1 - 1/sqrt(2) = 0.29289322, h(2x - x^2) = 1.000000 ALREADY!!
#     SO IF YOU ONLY HAVE J >= J_0 (decoupled on the selector!), NO COUPLING OF 2 COPIES CAN EVER BEAT
#     1 - h(x)(1 - x) AT x = 0.29289322 -> **WAIT**:
#     AT x = 0.29289322, 1 - h(x)(1 - x) = 0.383099298!!
#     AT x < 0.29289322 (say x = 0.26), 1 - h(x)(1 - x) = 1 - 0.8267*0.74 = **0.3882 > 0.383099298**!!
#     AT x > 0.29289322 (say x = 0.31), 1 - h(x)(1 - x) = 1 - 0.8932*0.69 = **0.3837 > 0.383099298**!!
#   WAIT A SECOND!! CHECK THE MINIMUM OF 1 - h(x)*(1 - x) OVER ALL x IN [0, 1]!!
p_ideal = 1.0 - h(xs) * (1.0 - xs)
i_id = np.argmin(p_ideal)
print(f"\nWAIT A SECOND!! min_{{x in [0,1]}} [1 - h(x)*(1-x)] = {p_ideal[i_id]:.9f} at x = {xs[i_id]:.7f}!!")
print(f"  Compare at x = 1 - 1/sqrt(2) = 0.2928932: 1 - h(x)*(1-x) = {1.0 - h(1-1/np.sqrt(2))/np.sqrt(2):.9f}")
print(f"  Compare Quantavane WORLD RECORD:                           0.383175260")
