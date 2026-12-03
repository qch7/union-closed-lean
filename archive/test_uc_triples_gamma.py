import math, numpy as np
from test_cind_exhaustive import uc3, stats3, elems3

# EXHAUSTIVE over ALL 3-bit union-closed triples (X, Y, Z) with:
#   X, Y, Z union-closed, X u Y subset Z, X u Z subset Z, Y u Z subset Z!
# Check max gamma(X, Y, Z) = (H(X) + H(Y) - K(X, Y)) / H(Z) (whenever H(Z) > 0)!
# Also check WITHOUT requiring X u Z subset Z, Y u Z subset Z (just X, Y, Z union-closed and X u Y subset Z)!
print(f"Checking 3-bit UC triples among {len(uc3)} UC families...", flush=True)

# Precompute pairwise union closure: for each pair (m1, m2), compute mask of m1 | m2!
n_uc = len(uc3)
union_mask = {}
for i, m1 in enumerate(uc3):
    e1 = elems3[m1]
    for j in range(i, n_uc):
        m2 = uc3[j]
        e2 = elems3[m2]
        um = 0
        for a in e1:
            for b in e2:
                um |= (1 << (a | b))
        union_mask[(m1, m2)] = um
        union_mask[(m2, m1)] = um

# For each Z in uc3, list all X in uc3 with X u Z subset Z:
compat_Z = {z: [x for x in uc3 if (union_mask[(x, z)] & ~z) == 0] for z in uc3}

max_g_strict = 0.0; worst_strict = None
max_g_loose = 0.0; worst_loose = None
cnt_strict = 0; cnt_loose = 0

# Note: for fixed X, Y, to MAXIMIZE (H(X) + H(Y) - K(X, Y)) / H(Z), we want the SMALLEST UC family Z containing X u Y!
# Let's check ALL (X, Y) pairs and find the smallest UC family Z >= union_mask[(X, Y)] (both loose and strict)!
for i, mx in enumerate(uc3):
    Sx, Hx, px, Hvx = stats3[mx]
    for j in range(i, n_uc):
        my = uc3[j]
        Sy, Hy, py, Hvy = stats3[my]
        K = float(np.sum(py * Hvx + px * Hvy))
        num = Hx + Hy - K
        um = union_mask[(mx, my)]
        # Minimal UC family Z containing um:
        # Since uc3 is sorted? Let's find min |Z| among Z in uc3 with (um & ~Z) == 0!
        best_Hz_loose = 1e9; best_z_loose = None
        best_Hz_strict = 1e9; best_z_strict = None
        for mz in uc3:
            if (um & ~mz) != 0: continue
            Hz = stats3[mz][1]
            if Hz < best_Hz_loose:
                best_Hz_loose = Hz; best_z_loose = mz
            if (union_mask[(mx, mz)] & ~mz) == 0 and (union_mask[(my, mz)] & ~mz) == 0:
                if Hz < best_Hz_strict:
                    best_Hz_strict = Hz; best_z_strict = mz
        if best_z_loose is not None:
            cnt_loose += 1
            if best_Hz_loose > 1e-12:
                g = num / best_Hz_loose
                if g > max_g_loose:
                    max_g_loose = g; worst_loose = (mx, my, best_z_loose, Hx, Hy, best_Hz_loose, K)
        if best_z_strict is not None:
            cnt_strict += 1
            if best_Hz_strict > 1e-12:
                g = num / best_Hz_strict
                if g > max_g_strict:
                    max_g_strict = g; worst_strict = (mx, my, best_z_strict, Hx, Hy, best_Hz_strict, K)

print(f"EXHAUSTIVE n=3 UC triples (X u Y subset Z, X,Y,Z UC):")
print(f"  STRICT (also X u Z subset Z, Y u Z subset Z): max gamma = {max_g_strict:.6f}  ==> c = 1 - g/2 = {1 - max_g_strict/2:.6f}")
mx, my, mz, Hx, Hy, Hz, K = worst_strict
print(f"    Hx={Hx:.4f}, Hy={Hy:.4f}, Hz={Hz:.4f}, K={K:.4f}")
print(f"    X={[bin(u)[2:].zfill(3) for u in elems3[mx]]}")
print(f"    Y={[bin(u)[2:].zfill(3) for u in elems3[my]]}")
print(f"    Z={[bin(u)[2:].zfill(3) for u in elems3[mz]]}")
print(f"  LOOSE (only X u Y subset Z, X,Y,Z UC):        max gamma = {max_g_loose:.6f}  ==> c = 1 - g/2 = {1 - max_g_loose/2:.6f}")
mx, my, mz, Hx, Hy, Hz, K = worst_loose
print(f"    Hx={Hx:.4f}, Hy={Hy:.4f}, Hz={Hz:.4f}, K={K:.4f}")
print(f"    X={[bin(u)[2:].zfill(3) for u in elems3[mx]]}")
print(f"    Y={[bin(u)[2:].zfill(3) for u in elems3[my]]}")
print(f"    Z={[bin(u)[2:].zfill(3) for u in elems3[mz]]}")
