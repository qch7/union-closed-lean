import math, itertools, numpy as np, torch

torch.set_num_threads(4)

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

def D_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return xc * (1.0 - xc) * np.log2((1.0 - xc) / xc)

# ==============================================================================
# PART 1: EXACT n=2 GRID SEARCH FOR THEOREM 34 ALONE (Delta_0 <= 0, Delta_1 <= 0)
# ==============================================================================
print("=== PART 1: EXACT n=2 GRID SEARCH FOR THEOREM 34 ALONE (Delta_0<=0, Delta_1<=0) ===", flush=True)
N = 200
xs = np.linspace(0.005, 0.499, N)
as_ = np.linspace(0.001, 0.999, N)
bs = np.linspace(0.001, 0.999, N)
best_p_t34 = 1.0; best_w_t34 = None
best_p_both = 1.0; best_w_both = None
for x0 in xs:
    A, B = np.meshgrid(as_, bs, indexing='ij')
    p1 = (1.0 - x0) * A + x0 * B
    # Delta_1 <= 0
    d1 = (1.0 - x0) * D_np(A) + x0 * D_np(B)
    # Delta_0 <= 0
    d0 = D_np(x0) + 2.0 * x0 * (1.0 - x0) * (h_np(np.maximum(A, B)) - 0.5 * (h_np(A) + h_np(B)))
    ok = (d0 <= 1e-12) & (d1 <= 1e-12)
    if np.any(ok):
        pmax = np.maximum(x0, p1)
        m = np.where(ok, pmax, 9.0)
        idx = np.unravel_index(np.argmin(m), m.shape)
        if m[idx] < best_p_t34:
            best_p_t34 = float(m[idx])
            best_w_t34 = (float(x0), float(A[idx]), float(B[idx]), float(p1[idx]), float(d0[idx]), float(d1[idx]))
    # Also check + Jaw 1!
    H = h_np(x0) + (1.0 - x0) * h_np(A) + x0 * h_np(B)
    lb_ind = h_np(2*x0 - x0*x0) + (1-x0)**2 * h_np(2*A - A*A) + 2*x0*(1-x0)*h_np(A+B-A*B) + x0**2 * h_np(2*B - B*B)
    ok2 = ok & (lb_ind <= H + 1e-12)
    if np.any(ok2):
        pmax = np.maximum(x0, p1)
        m2 = np.where(ok2, pmax, 9.0)
        idx2 = np.unravel_index(np.argmin(m2), m2.shape)
        if m2[idx2] < best_p_both:
            best_p_both = float(m2[idx2])
            best_w_both = (float(x0), float(A[idx2]), float(B[idx2]), float(p1[idx2]))

print(f"  n=2 Thm 34 ALONE: min max(p0,p1) = {best_p_t34:.8f} | wit=(x0={best_w_t34[0]:.5f}, a={best_w_t34[1]:.5f}, b={best_w_t34[2]:.5f}, p1={best_w_t34[3]:.5f})")
print(f"  n=2 Thm 34 + Jaw1: min max(p0,p1) = {best_p_both:.8f} | wit=(x0={best_w_both[0]:.5f}, a={best_w_both[1]:.5f}, b={best_w_both[2]:.5f}, p1={best_w_both[3]:.5f})")

# ==============================================================================
# PART 2: EXACT UNIFORM SUBSETS F <= {0,1}^n (NON-UC ALLOWED!) SATISFYING THM 34 + JAW 1!
# ==============================================================================
def h_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def check_subset_single_perm(F, n, perm=None):
    if perm is None: perm = tuple(range(n))
    P = np.zeros(1 << n, dtype=np.float64)
    w = 1.0 / len(F)
    for x in F:
        y = 0
        for k, b in enumerate(perm):
            if (x >> b) & 1: y |= (1 << k)
        P[y] += w
    # cond_p, pref_p
    cond_p = []; pref_p = []
    for k in range(n):
        m = 1 << k
        pr = P.reshape(1 << (n - 1 - k), 2, m).sum(axis=0)
        p0, p1 = pr[0], pr[1]
        tot = p0 + p1
        pref_p.append(tot)
        cond_p.append(np.where(tot > 0, p1 / np.maximum(tot, 1e-30), 0.0))
    H = math.log2(len(F))
    # Jaw 1
    J = np.array([[1.0]])
    lb = 0.0
    for k in range(n):
        x = cond_p[k][:, None]; y = cond_p[k][None, :]
        r = x + y - x * y
        lb += float(np.sum(J * h_np(r)))
        if k < n - 1:
            p00 = (1-x)*(1-y); p01 = (1-x)*y; p10 = x*(1-y); p11 = x*y
            J = np.block([[J*p00, J*p01], [J*p10, J*p11]])
    v_jaw1 = max(0.0, lb - H)
    # Thm 34: max_k Delta_k
    max_dk = -99.0
    for k in range(n):
        m = 1 << k
        dk = float(np.sum(pref_p[k] * D_np(cond_p[k])))
        if k < n - 1:
            w_init = pref_p[k] * cond_p[k] * (1.0 - cond_p[k])
            Jk = np.zeros((2*m, 2*m))
            idx = np.arange(m)
            Jk[idx, m + idx] = w_init
            Jk[m + idx, idx] = w_init
            for i in range(k + 1, n):
                xi = cond_p[i][:, None]; yi = cond_p[i][None, :]
                g = h_np(np.maximum(xi, yi)) - 0.5 * (h_np(xi) + h_np(yi))
                dk += float(np.sum(Jk * g))
                if i < n - 1:
                    p11 = np.minimum(xi, yi); p00 = 1.0 - np.maximum(xi, yi)
                    p10 = np.maximum(0.0, xi - yi); p01 = np.maximum(0.0, yi - xi)
                    Jk = np.block([[Jk*p00, Jk*p01], [Jk*p10, Jk*p11]])
        if dk > max_dk: max_dk = dk
    return v_jaw1, max_dk

print("\n=== PART 2A: ALL 256 UNIFORM SUBSETS OF {0,1}^3 (NON-UC ALLOWED!) ===", flush=True)
best_p_1perm = 1.0; best_F_1perm = None
best_p_allperm = 1.0; best_F_allperm = None
best_p_t34only = 1.0; best_F_t34only = None
for mask in range(1, 1 << 8):
    F = [x for x in range(8) if (mask >> x) & 1]
    if len(F) < 2: continue
    pmax = max(sum((x >> b) & 1 for x in F) / len(F) for b in range(3))
    v1, md = check_subset_single_perm(F, 3)
    if md <= 1e-10:
        if pmax < best_p_t34only: best_p_t34only = pmax; best_F_t34only = F
        if v1 <= 1e-10 and pmax < best_p_1perm:
            best_p_1perm = pmax; best_F_1perm = F
            # Check all perms
            ok_all = True
            for perm in itertools.permutations(range(3)):
                va, mda = check_subset_single_perm(F, 3, perm)
                if va > 1e-10 or mda > 1e-10: ok_all = False; break
            if ok_all and pmax < best_p_allperm:
                best_p_allperm = pmax; best_F_allperm = F
print(f"  n=3 uniform (ALL 256): Thm34 alone min p_max     = {best_p_t34only:.6f} | F={best_F_t34only}")
print(f"  n=3 uniform (ALL 256): Jaw1+Thm34 (1 perm) min p = {best_p_1perm:.6f} | F={best_F_1perm}")
print(f"  n=3 uniform (ALL 256): Jaw1+Thm34 (all p)  min p = {best_p_allperm:.6f} | F={best_F_allperm}")

print("\n=== PART 2B: ALL 65536 UNIFORM SUBSETS OF {0,1}^4 (NON-UC ALLOWED!) ===", flush=True)
# Sample 5000 + targeted low-weight subsets of {0,1}^4!
rng = np.random.default_rng(123)
best_p4_t34 = 1.0; best_F4_t34 = None
best_p4_1p = 1.0; best_F4_1p = None
best_p4_allp = 1.0; best_F4_allp = None
# Check ALL subsets of size 2..15 with pmax < 0.5!
checked = 0
for mask in range(1, 1 << 16):
    if mask.bit_count() < 2: continue
    F = [x for x in range(16) if (mask >> x) & 1]
    pmax = max(sum((x >> b) & 1 for x in F) / len(F) for b in range(4))
    if pmax >= 0.5: continue
    checked += 1
    v1, md = check_subset_single_perm(F, 4)
    if md <= 1e-10:
        if pmax < best_p4_t34: best_p4_t34 = pmax; best_F4_t34 = F
        if v1 <= 1e-10:
            if pmax < best_p4_1p: best_p4_1p = pmax; best_F4_1p = F
            ok_all = True
            for perm in itertools.permutations(range(4)):
                va, mda = check_subset_single_perm(F, 4, perm)
                if va > 1e-10 or mda > 1e-10: ok_all = False; break
            if ok_all and pmax < best_p4_allp:
                best_p4_allp = pmax; best_F4_allp = F
print(f"  Checked ALL {checked} subsets of {{0,1}}^4 with p_max < 0.5!!")
print(f"  n=4 uniform (EXHAUSTIVE): Thm34 alone min p_max     = {best_p4_t34:.6f} | F={best_F4_t34}")
print(f"  n=4 uniform (EXHAUSTIVE): Jaw1+Thm34 (1 perm) min p = {best_p4_1p:.6f} | F={best_F4_1p}")
print(f"  n=4 uniform (EXHAUSTIVE): Jaw1+Thm34 (all p)  min p = {best_p4_allp:.6f} | F={best_F4_allp}")
