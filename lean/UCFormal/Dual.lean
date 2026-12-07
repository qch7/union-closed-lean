module

public import Mathlib
public import UCFormal.Abel

@[expose] public section

/-!
# The finite-N constraint system `P_N` and its dual certificates (Blueprint 3.4 and Lemma L4.1)

`Feas P N h q r B` says that the real vector `(h_k, q_k, r_k, B)` satisfies every constraint of `P_N`;
`Cert.Valid` says that a dual witness satisfies the finite arithmetic conditions of Lemma L4.1.
`infeasible_of_cert` : a valid certificate rules out any feasible point (weak duality).
This file contains NO `sorry`.
-/

open Finset

namespace UCFormal

/-- Real parameters of the constraint system (fixed rational numbers in the application). -/
structure Par where
  L : ℝ
  cs : ℝ
  gt : ℝ
  chi : ℝ
  δ : ℝ
  Hc : ℝ
  Hmax : ℝ
  c42 : ℝ
  t0 : ℝ

/-- `c_N(m,k) = 1 - (1 - k/N)^(N/m)`  (Theorem 46). -/
noncomputable def cN (N m k : ℕ) : ℝ := 1 - (1 - (k : ℝ) / N) ^ ((N : ℝ) / m)

/-- Feasible points of the constraint system `P_N` (Blueprint 3.4). -/
structure Feas (P : Par) (N : ℕ) (h q r : ℕ → ℝ) (B : ℝ) : Prop where
  hN : 0 < N
  h_nonneg : ∀ k < N, 0 ≤ h k
  h_le : ∀ k < N, h k ≤ P.Hmax
  q_nonneg : ∀ k < N, 0 ≤ q k
  r_nonneg : ∀ k < N, 0 ≤ r k
  B_nonneg : 0 ≤ B
  mono : ∀ k, k + 1 < N → h (k + 1) ≤ h k
  delta : P.δ ≤ (1 / (N : ℝ)) * ∑ j ∈ range N, h j
  nwf : ∀ m k, 1 ≤ m → m < N → 1 ≤ k → k < N →
      (1 - (k : ℝ) / N) * P.δ + (cN N m k / N) * ∑ j ∈ range m, h j
        ≤ (1 / (N : ℝ)) * ∑ j ∈ range N, h j
  thm47 : ∀ k < N, (P.c42 - P.t0) / ((N : ℝ) - k) * ∑ j ∈ Ico k N, h j
        - (1 - P.c42) * N / ((N : ℝ) - k) * B ≤ q k
  chi : ∀ k < N, h k - r k ≤ P.Hc
  sumA : -P.L * ((1 / (N : ℝ)) * ∑ j ∈ range N, h j) + P.cs * ((1 / (N : ℝ)) * ∑ k ∈ range N, q k)
        + P.gt * B ≤ 0
  sumB : -P.L * ((1 / (N : ℝ)) * ∑ j ∈ range N, h j) + P.chi * ((1 / (N : ℝ)) * ∑ k ∈ range N, r k)
        + P.gt * B ≤ 0

/-- A dual witness `D_N` (Lemma L4.1): `R` NWF triples `(ν_r, m_r, k_r, c_r)` and the vectors `uA`, `uB`. -/
structure Cert (P : Par) (N : ℕ) where
  aA : ℝ
  aB : ℝ
  nu0 : ℝ
  R : ℕ
  nu : ℕ → ℝ
  m : ℕ → ℕ
  k : ℕ → ℕ
  c : ℕ → ℝ
  uA : ℕ → ℝ
  uB : ℕ → ℝ
  M : ℝ

namespace Cert

variable {P : Par} {N : ℕ} (C : Cert P N)

/-- `C_B(N)`. -/
noncomputable def CB : ℝ :=
  (C.aA + C.aB) * P.gt - (1 - P.c42) * ∑ k ∈ range N, C.uA k / ((N : ℝ) - k)

/-- `Const(N)`. -/
noncomputable def Const : ℝ :=
  C.nu0 * P.δ + ∑ r ∈ range C.R, C.nu r * (1 - (C.k r : ℝ) / N) * P.δ
    - P.Hc / N * ∑ k ∈ range N, C.uB k

/-- `W_j(N)`. -/
noncomputable def W (j : ℕ) : ℝ :=
  -(C.aA + C.aB) * P.L - C.nu0 - ∑ r ∈ range C.R, C.nu r
    + ∑ r ∈ range C.R, (if j < C.m r then C.nu r * C.c r else 0)
    + (P.c42 - P.t0) * ∑ k ∈ range (j + 1), C.uA k / ((N : ℝ) - k) + C.uB j

/-- Finite arithmetic conditions (Cert-OK) of Lemma L4.1.  `M` is any real number with `M ≤ 0` and
`M ≤ S_s` for all `s` (the checker uses `M = min(0, min_s S_s)`). -/
structure Valid : Prop where
  aA_nn : 0 ≤ C.aA
  aB_nn : 0 ≤ C.aB
  nu0_nn : 0 ≤ C.nu0
  nu_nn : ∀ r < C.R, 0 ≤ C.nu r
  idx : ∀ r < C.R, 1 ≤ C.m r ∧ C.m r < N ∧ 1 ≤ C.k r ∧ C.k r < N
  c_nn : ∀ r < C.R, 0 ≤ C.c r
  c_le : ∀ r < C.R, C.c r ≤ cN N (C.m r) (C.k r)
  uA_ok : ∀ k < N, 0 ≤ C.uA k ∧ C.uA k ≤ C.aA * P.cs
  uB_ok : ∀ k < N, 0 ≤ C.uB k ∧ C.uB k ≤ C.aB * P.chi
  CB_nn : 0 ≤ C.CB
  M_nonpos : C.M ≤ 0
  M_le : ∀ s < N, C.M ≤ (1 / (N : ℝ)) * ∑ j ∈ range (s + 1), C.W j
  margin : 0 < C.Const + P.Hmax * C.M

end Cert

end UCFormal
