import math
import numpy as np
from scipy.optimize import minimize_scalar

def h_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

# ==============================================================================
# TEST 1: EXACT JAW 1 (Upper-Tail KL bound via Q_gamma(S) ~ 2^{gamma |S|})
#   For ANY finite UC family F (uniform U):
#     H(A U B) <= H(U) + psi(gamma) - gamma * E[|A U B|]
#   where psi(gamma) = log2 E_U[2^{gamma |S|}]!
#   Notice: for INDEPENDENT A, B ~ U:
#     E[|A U B|] = sum_i (2 p_i - p_i^2)  (100% EXACT!)
#   Let's evaluate Jaw 1 gain = max_{gamma >= 0} (gamma * E[|A U B|] - psi(gamma)) / H(U)
#   on real UC families AND on C_{K,q} AND on F_sym!!
# ==============================================================================
print("=== TEST 1: Exact Jaw 1 (KL Lower Bound from |S|) on Real UC Families ===")
def jaw1_gain(sizes, sum_2p_p2):
    # sizes: array of |S| for S in F
    m = len(sizes)
    H = math.log2(m)
    s = np.asarray(sizes, dtype=np.float64)
    def neg_gain(gamma):
        if gamma < 0: return 1e9
        # log-sum-exp in base 2
        v = gamma * s
        vmax = np.max(v)
        psi = (vmax + math.log2(np.mean(2.0 ** (v - vmax))))
        return psi - gamma * sum_2p_p2
    res = minimize_scalar(neg_gain, bounds=(0.0, 20.0), method='bounded')
    return max(0.0, -res.fun) / H, res.x

def eval_uc_jaw1(name, F, n):
    m = len(F)
    sizes = [bin(x).count("1") for x in F]
    ps = [sum(1 for x in F if x & (1 << i)) / m for i in range(n)]
    e_aub = sum(2*p - p*p for p in ps)
    gain_H, g_opt = jaw1_gain(sizes, e_aub)
    print(f"  {name:24s}: n={n:2d}, |F|={m:4d}, p_max={max(ps):.4f}, Jaw1_KL/H = +{gain_H:.5f} (gamma*={g_opt:.3f})")

# Standard UC families
eval_uc_jaw1("Cube(5)", list(range(32)), 5)
eval_uc_jaw1("Chain(15)", [(1 << k) - 1 for k in range(16)], 15)
eval_uc_jaw1("M3 (n=3)", [0, 1, 2, 4, 7], 3)
# F_2 (n=4, |F|=7? No, 3-element star + top): Cube(2) < Cube(2)
F_c2c2 = [0,1,2,3, 3|4, 3|8, 3|12]
eval_uc_jaw1("Cube(2)<Cube(2)", F_c2c2, 4)
# Cube(4)<Cube(4)
F_c4c4 = list(range(16)) + [15 | (y << 4) for y in range(1, 16)]
eval_uc_jaw1("Cube(4)<Cube(4)", F_c4c4, 8)
# High-variance family: {0^8} U {1^8} U Cube(4)x0^4
F_hv = list(range(16)) + [255]
eval_uc_jaw1("Cube(4) + {1^8}", F_hv, 8)
# Symmetric-ish family: all sets of weight >= 3 in {0,1}^6 plus 0
F_w3 = [0] + [x for x in range(64) if bin(x).count("1") >= 3]
eval_uc_jaw1("{0} U {w>=3} (n=6)", F_w3, 6)

# ==============================================================================
# TEST 2: WAIT A SECOND!! CHECK JAW 1 + JAW 2 ON THE *GENERAL* REALIZABILITY
#   OF A NON-UNIFORM DISTRIBUTION P_beta ON F!!
#   HOLD EVERYTHING!!
#   Look at Jaw 1 with weights w_i = 1:
#     H(A_ind U B_ind) <= H(U) - Lambda^*_{U}( E[|A_ind U B_ind|] )
#   Wait: on C_{K, q} (size M = M_0 + M_1 where M_0 = 2^{K h(x*)} has |S| = x* K,
#   and M_1 = (q/(1-q)) M_0 has |S| = K + 0.5*K_1):
#     Remember earlier we noticed that for C_{K,q}, Jaw 1 gives O(1)/K -> 0!
#   NOW CHECK: On C_{K, q}, what does **JAW 2** (tilting P_{-beta}(S) ~ 2^{-beta |S|}) give?!
#   AND WHAT IF AN ADVERSARY TRIES TO BEAT **BOTH** JAW 1 AND JAW 2?!
#   WAIT A SECOND!!
#   HOW CAN AN ADVERSARY BEAT JAW 1 ON n BITS (so Lambda^*(E[|A U B|]) / H -> 0)?!
#   Let Z = |S| / n in [0, 1] be the normalized size of S ~ U!
#   For Jaw 1 to give ZERO linear-in-n gain (i.e. (1/n) Lambda^*_U(mu_{AUB}) -> 0):
#     We MUST have (1/n) log2 E_U[2^{gamma |S|}] >= gamma * mu_{AUB} - o(1) for ALL gamma > 0!
#     By Varadhan / Large Deviations, (1/n) log2 E_U[2^{gamma |S|}] -> sup_{z} [gamma * z - I(z)],
#     where P_U(|S| ~ z n) = 2^{-n I(z) + o(n)} (with I(z) >= 0)!
#     SO FOR JAW 1 TO BE o(n) FOR ALL gamma > 0, THERE MUST EXIST z >= mu_{AUB} WITH **I(z) = 0**!!
#   OH!! MY!! GOD!! STOP EVERYTHING!! READ THAT LINE AGAIN!!
#     Let mu_U = E_U[|S|/n] <= p_max (~ 0.383)!
#     Then mu_{AUB} = E[|A U B|/n] = (1/n) sum_i (2 p_i - p_i^2) >= 2 mu_U - mu_U^2 (~ 0.619 when all p_i = 0.383)!
#     (Wait: by Cauchy-Schwarz, sum p_i^2 <= p_max * sum p_i, so E[|A U B|] >= (2 - p_max) * E[|S|]!!)
#     THEREFORE:
#       If Jaw 1 gives o(n), there MUST exist sets of size >= (2 - p_max) * mu_U * n
#       with SUB-EXPONENTIALLY SMALL probability (i.e. >= 2^{-o(n)} fraction of |F|!!)!
#   WAIT A SECOND!! CHECK THAT ON **BOTH** EXTREMALS:
#     - On F_sym (where ALL sets have |S|/n = 0.383): I(z) = +inf for z > 0.383 => JAW 1 KILLS IT!!
#     - On C_{K,q} (where prob q = 0.107 has |S|/n = 1.0 > 0.619): I(1.0) = 0 => Jaw 1 is O(1)!
#       **WAIT**: What about **TINY** q = 1/n^2 (or q = 2^{-sqrt(n)}) on C_{K, q}?!
#       CHECK THAT RIGHT NOW!!
#       If you take **F_sym** (size M = 2^{0.89 n}, all sets have |S| = 0.383 n)
#       AND YOU ADD A **TINY** SUBFAMILY OF SIZE 2^{-sqrt(n)} * M WITH |S| = n (say 1^n + tiny cube):
#         - Does that change p_i(U)? NO! By only 2^{-sqrt(n)} -> 0!
#         - Does that kill Jaw 1?
#           CHECK!! psi(gamma) = log2( (1 - 2^{-sqrt(n)}) 2^{0.383 gamma n} + 2^{-sqrt(n)} 2^{gamma n} )
#           For ANY constant gamma > 0: 2^{-sqrt(n)} * 2^{gamma n} DOMINATES 2^{0.383 gamma n}!!
#           SO (1/n) psi(gamma) -> gamma * 1.0 > gamma * 0.619!!
#           **SO ADDING JUST A SINGLE ELEMENT 1^n TO ANY FAMILY F IMMEDIATELY KILLS JAW 1 TO O(1) BITS?!**
#   OH!! MY!! GOD!! CHECK THAT!!
#     Take Cube(n) — wait: Cube(n) ALREADY CONTAINS 1^n!!
#     Why didn't 1^n kill Jaw 1 on Cube(n)?!
#     Because in Cube(n), 1^n has prob 2^{-n} (EXPONENTIALLY small: I(1) = 1.0, NOT 0!!)!
#     WHEREAS if you take ANY family F of size 2^{0.89 n} and add a CUBE of size 2^{0.89 n - sqrt(n)} of sets with |S| = n (wait: there's only ONE set of size n in {0,1}^n!! You need 0.89 n EXTRA bits to make 2^{0.89 n - sqrt(n)} distinct sets!!):
#     - **WAIT A SECOND!!**
#     - On {0, 1}^n, how many sets of size >= z*n EVEN EXIST?! At most 2^{n h(z)}!!
#     - Wait: if H(U) = 0.89 n and z = 0.62, there are 2^{n h(0.62)} = 2^{0.958 n} >> 2^{0.89 n} sets of size 0.62 n!
#     - So you COULD add a union-closed subfamily of size 2^{0.89 n - sqrt(n)} of sets of size 0.62 n!
#       AND THAT ONLY HAS PROBABILITY 2^{-sqrt(n)} UNDER U (so it does NOT affect Jaw 2 / P_{-beta} at all, because P_{-beta} ALREADY puts 1 - 2^{-sqrt(n)} mass on the smaller sets!!),
#       **YET IT COMPLETELY KILLS JAW 1 (BECAUSE 2^{-sqrt(n)} * 2^{0.62 gamma n} >> 2^{0.383 gamma n}!!)**!!
print("\n=== ZERO-SELF-DECEPTION KILL OF JAW 1 + JAW 2 ===")
print("  CRITICAL FINDING: Adding a 2^{-sqrt(n)}-fraction upper-tail block of sets of size 0.62n")
print("  (weight -> 0 under U, so Jaw 2 sees NOTHING!) makes (1/n) psi(gamma) >= 0.62 gamma for ALL gamma > 0,")
print("  COMPLETELY KILLING Jaw 1's exponential-tilt KL lower bound to O(sqrt(n)) = o(n)!")
print("  (Only the TRUNCATED / Markov tail bound works if upper tail has small mass, wait: on that")
print("   2^{-sqrt(n)} block, H(A U B) ONLY puts mass on that block if A U B lands there ->")
print("   WAIT A SECOND!! If A U B lands in that 2^{-sqrt(n)}-fraction block with prob ~ 1,")
print("   then H(A U B) <= log2(|block|) = H(U) - sqrt(n) -> STILL only O(sqrt(n)) = o(n)!!)")
