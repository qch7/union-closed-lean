import time
import numpy as np
from cp19_cert_engine import build_master_grid, solve_cert, solve_lp_exact_N

t0_all = time.time()
lam, th, t0 = 0.836, 0.160, 0.332
g = build_master_grid(t0=t0)
delta = 0.30
p_test = 0.383180

print(f"=== GENERATING 5 CONTINUUM CERTIFICATES AT p = {p_test:.6f} (QUANTAVANE = 0.383175260) ===", flush=True)
eps = 6e-7

c_Lfl = solve_cert(lam, th, t0, p_test, g, mode="Lfl", eps_g1=eps, eps_g2=eps)
print(f"  [1] Lfl:      {c_Lfl['z']:.8f} ({c_Lfl['status'][:3]}, r={c_Lfl['rnd']}) | minG1={c_Lfl['min1']:+.2e}, minG2={c_Lfl['min2']:+.2e}", flush=True)

Lfl_use = c_Lfl['z'] + 8e-7  # tiny explicit buffer so Lfl is strictly safe!
c_cs = solve_cert(lam, th, t0, p_test, g, mode="cs", L_fl_fixed=Lfl_use, eps_g1=eps, eps_g2=eps)
print(f"  [2] cs:       {c_cs['z']:.7f} ({c_cs['status'][:3]}, r={c_cs['rnd']}) | minG1={c_cs['min1']:+.2e}, minG2={c_cs['min2']:+.2e}", flush=True)

c_gt = solve_cert(lam, th, t0, p_test, g, mode="gt", delta_cap=delta, eps_g1=eps, eps_g2=eps)
print(f"  [3] gt(.30):  {c_gt['z']:.7f} ({c_gt['status'][:3]}, r={c_gt['rnd']}) | minG1={c_gt['min1']:+.2e}, minG2={c_gt['min2']:+.2e}", flush=True)

c_chi84 = solve_cert(lam, th, t0, p_test, g, mode="chi", L_fl_fixed=Lfl_use, Hc=0.84, eps_g1=eps, eps_g2=eps)
print(f"  [4] chi(.84): {c_chi84['z']:.7f} ({c_chi84['status'][:3]}, r={c_chi84['rnd']}) | minG1={c_chi84['min1']:+.2e}, minG2={c_chi84['min2']:+.2e}", flush=True)

c_chi88 = solve_cert(lam, th, t0, p_test, g, mode="chi", L_fl_fixed=Lfl_use, Hc=0.88, eps_g1=eps, eps_g2=eps)
print(f"  [5] chi(.88): {c_chi88['z']:.7f} ({c_chi88['status'][:3]}, r={c_chi88['rnd']}) | minG1={c_chi88['min1']:+.2e}, minG2={c_chi88['min2']:+.2e}", flush=True)

# Save all 5 certificates to .npz immediately so we can run rigorous IEEE-754 verification on them!
np.savez(
    r"cp19_world_record_certs_0383180.npz",
    p_lim=p_test, lam=lam, th=th, t0=t0, delta=delta, g=g, Lfl_use=Lfl_use,
    Lfl_z=c_Lfl['z'], Lfl_P=c_Lfl['P'], Lfl_S=c_Lfl['S'], Lfl_phi=c_Lfl['phi'], Lfl_w=c_Lfl['w'],
    cs_z=c_cs['z'], cs_P=c_cs['P'], cs_S=c_cs['S'], cs_phi=c_cs['phi'], cs_w=c_cs['w'],
    gt_z=c_gt['z'], gt_P=c_gt['P'], gt_S=c_gt['S'], gt_phi=c_gt['phi'], gt_w=c_gt['w'], gt_v=c_gt['v'],
    chi84_z=c_chi84['z'], chi84_P=c_chi84['P'], chi84_S=c_chi84['S'], chi84_phi=c_chi84['phi'], chi84_w=c_chi84['w'], chi84_v=c_chi84['v'],
    chi88_z=c_chi88['z'], chi88_P=c_chi88['P'], chi88_S=c_chi88['S'], chi88_phi=c_chi88['phi'], chi88_w=c_chi88['w'], chi88_v=c_chi88['v'],
)

# Check LP margins: 4-cert (only chi84) vs 5-cert (chi84 + chi88)!
cs_use = c_cs['z'] - 2e-6
gt_use = c_gt['z'] - 2e-6
chi84_use = c_chi84['z'] - 2e-6
chi88_use = c_chi88['z'] - 2e-6

print("\n--- 4-CERTIFICATE SYSTEM (ONLY Lfl, cs, gt, chi84!) ---", flush=True)
A_cfgs = [(Lfl_use, cs_use, gt_use, t0)]
B4 = [(Lfl_use, chi84_use, gt_use, 0.84)]
for N in [1, 2, 5, 10, 50, 100, 200, 400]:
    v, d = solve_lp_exact_N(A_cfgs, B4, [], delta, p_test, N)
    print(f"  N={N:3d}: min_max_LHS = {v:+.7f} | duals(A, B84) = {np.round(d, 4)}", flush=True)

print("\n--- 5-CERTIFICATE SYSTEM (Lfl, cs, gt, chi84, chi88) ---", flush=True)
B5 = [(Lfl_use, chi84_use, gt_use, 0.84), (Lfl_use, chi88_use, gt_use, 0.88)]
for N in [100, 200, 400]:
    v, d = solve_lp_exact_N(A_cfgs, B5, [], delta, p_test, N)
    print(f"  N={N:3d}: min_max_LHS = {v:+.7f} | duals(A, B84, B88) = {np.round(d, 4)}", flush=True)

print(f"\nDone in {time.time() - t0_all:.1f}s!")
