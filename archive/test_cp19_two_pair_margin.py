import time
import numpy as np
from cp19_cert_engine import build_master_grid, solve_cert, solve_lp_exact_N

t0_all = time.time()
t0 = 0.332
g = build_master_grid(t0=t0)
p_test = 0.383190
delta = 0.30

print(f"=== 2-PAIR CONTINUUM CERTIFICATION TEST AT p = {p_test:.6f}, delta = {delta:.2f} (K={len(g)}) ===", flush=True)

# Pair 1: (0.836, 0.160)
lam1, th1 = 0.836, 0.160
c_Lfl1 = solve_cert(lam1, th1, t0, p_test, g, mode="Lfl", eps_g1=1.5e-6, eps_g2=1.5e-6)
print(f"  P1 Lfl:     {c_Lfl1['z']:.7f} ({c_Lfl1['status'][:3]}, r={c_Lfl1['rnd']}) | minG1={c_Lfl1['min1']:+.2e}, minG2={c_Lfl1['min2']:+.2e}", flush=True)
Lfl1 = c_Lfl1['z'] + 1.5e-6
c_cs1 = solve_cert(lam1, th1, t0, p_test, g, mode="cs", L_fl_fixed=Lfl1, eps_g1=1.5e-6, eps_g2=1.5e-6)
print(f"  P1 cs:      {c_cs1['z']:.6f} ({c_cs1['status'][:3]}, r={c_cs1['rnd']}) | minG1={c_cs1['min1']:+.2e}, minG2={c_cs1['min2']:+.2e}", flush=True)
c_gt1 = solve_cert(lam1, th1, t0, p_test, g, mode="gt", delta_cap=delta, eps_g1=1.5e-6, eps_g2=1.5e-6)
print(f"  P1 gt(.30): {c_gt1['z']:.6f} ({c_gt1['status'][:3]}, r={c_gt1['rnd']}) | minG1={c_gt1['min1']:+.2e}, minG2={c_gt1['min2']:+.2e}", flush=True)

chis = {}
for Hc in [0.84, 0.88]:
    cc = solve_cert(lam1, th1, t0, p_test, g, mode="chi", L_fl_fixed=Lfl1, Hc=Hc, eps_g1=1.5e-6, eps_g2=1.5e-6)
    chis[Hc] = cc
    print(f"  P1 chi({Hc:.2f}): {cc['z']:.6f} ({cc['status'][:3]}, r={cc['rnd']}) | minG1={cc['min1']:+.2e}, minG2={cc['min2']:+.2e}", flush=True)

# Pair 2 (Tail Crusher C): (0.860, 0.080)
lam2, th2 = 0.860, 0.080
c_Lfl2 = solve_cert(lam2, th2, t0, p_test, g, mode="Lfl", eps_g1=1.5e-6, eps_g2=1.5e-6)
print(f"  P2 Lfl:     {c_Lfl2['z']:.7f} ({c_Lfl2['status'][:3]}, r={c_Lfl2['rnd']}) | minG1={c_Lfl2['min1']:+.2e}, minG2={c_Lfl2['min2']:+.2e}", flush=True)
Lfl2 = c_Lfl2['z'] + 1.5e-6
c_gt2 = solve_cert(lam2, th2, t0, p_test, g, mode="gt", delta_cap=delta, eps_g1=1.5e-6, eps_g2=1.5e-6)
print(f"  P2 gt(.30): {c_gt2['z']:.6f} ({c_gt2['status'][:3]}, r={c_gt2['rnd']}) | minG1={c_gt2['min1']:+.2e}, minG2={c_gt2['min2']:+.2e}", flush=True)

A_cfgs = [(Lfl1, c_cs1['z'] - 1e-5, c_gt1['z'] - 1e-5, t0)]
B_cfgs = [(Lfl1, chis[Hc]['z'] - 1e-5, c_gt1['z'] - 1e-5, Hc) for Hc in [0.84, 0.88]]
C_cfgs = [(Lfl2, c_gt2['z'] - 1e-5)]

print(f"\n--- EXACT FINITE-N LP MARGINS AT p = {p_test:.6f} (ONLY 7 CONTINUUM CERTIFICATES!) ---", flush=True)
for N in [1, 2, 3, 5, 10, 20, 50, 100, 200, 400]:
    val, duals = solve_lp_exact_N(A_cfgs, B_cfgs, C_cfgs, delta, p_test, N)
    print(f"  N={N:3d}: min_max_LHS = {val:+.7f} | duals(A, B84, B88, C) = {np.round(duals, 4)}", flush=True)

print(f"\nTotal time: {time.time() - t0_all:.1f}s")
