module

public import Mathlib

@[expose] public section

/-!
# Numerical objects: binary entropy, `F_42`, and the eight pointwise inequalities.

`F42Nonneg` and `PointwiseCerts` were first checked outside Lean with Arb; both are now proved in Lean
(`FC.F42Nonneg_proof` in `F42Final.lean`, `pointwiseCerts_proof` in `Thm48.lean`).
-/

open Finset

namespace UCFormal

/-- binary entropy in bits -/
noncomputable def hb (x : ℝ) : ℝ := -(x * Real.logb 2 x + (1 - x) * Real.logb 2 (1 - x))

/-- `K_2(x,y) = h(x+y-xy) - (1-y)h(x) - (1-x)h(y)`  (Lemma 42A). -/
noncomputable def K2 (x y : ℝ) : ℝ := hb (x + y - x * y) - (1 - y) * hb x - (1 - x) * hb y

/-- `lambda_42 = 1/(2(1-c_42))` with `c_42 = 382885259/10^9`. -/
noncomputable def lam42 : ℝ := 500000000 / 617114741

/-- `theta_42` of Theorem 42. -/
noncomputable def theta42 : ℝ := 5302282237 / 50000000000

/-- `F_42(x,y) = lambda_42 K_2 + (1-lambda_42) h(theta max(x,y) + (1-theta)(x+y-xy))`  (Lemma L1.4). -/
noncomputable def F42 (x y : ℝ) : ℝ :=
  lam42 * K2 x y + (1 - lam42) * hb (theta42 * max x y + (1 - theta42) * (x + y - x * y))

/-- Lemma L1.4: `F_42 ≥ 0` on `[0,1]^2` (analytic zones B1-B3 in `F42Bdry.lean` + kernel-checked interior; see `F42Final.lean`). -/
def F42Nonneg : Prop := ∀ x y : ℝ, 0 ≤ x → x ≤ 1 → 0 ≤ y → y ≤ 1 → 0 ≤ F42 x y

/-! ### The four continuous certificates (Blueprint 2.2), stated abstractly

A *positive-semidefinite kernel on `[0,1]`* is a symmetric function `K` with `Σ c_i c_j K(x_i,x_j) ≥ 0` for
every finite family of points of `[0,1]`.  The concrete certificates verified with Arb are
`P(x,y) = e_psd(x)ᵀ P e_psd(y)` with `P ⪰ 0` (45×45), `φ(x) = φᵀ e_lin(x)`, `w(x) = wᵀ e_lin(x) ≥ 0`, …;
each is an instance of the existential statements below, so `PointwiseCerts` is implied by (and weaker than)
the checked data. -/

/-- PSD kernel on `[0,1]` -/
def PsdKernel (K : ℝ → ℝ → ℝ) : Prop :=
  (∀ x y, K x y = K y x) ∧
    ∀ (m : ℕ) (x : Fin m → ℝ), (∀ i, 0 ≤ x i ∧ x i ≤ 1) → ∀ c : Fin m → ℝ,
      0 ≤ ∑ i, ∑ j, c i * K (x i) (x j) * c j

/-- `λ = 209/250`, `θ = 4/25`, `p_lim = 19159/50000`, `t_0 = 83/250`, `δ = 3/10`, `H_c = 21/25` -/
noncomputable def lamC : ℝ := 209 / 250
noncomputable def thC : ℝ := 4 / 25
noncomputable def plimC : ℝ := 19159 / 50000

/-- `R_θ(x,y) = h(θ max(x,y) + (1-θ)(x+y-xy))` -/
noncomputable def Rth (θ x y : ℝ) : ℝ := hb (θ * max x y + (1 - θ) * (x + y - x * y))

/-- `G_1 = R_θ - P - φ(x) - φ(y)` -/
noncomputable def G1fun (P : ℝ → ℝ → ℝ) (φ : ℝ → ℝ) (x y : ℝ) : ℝ :=
  Rth thC x y - P x y - φ x - φ y

/-- `Q_r(x,y)` -/
noncomputable def Qfun (P S : ℝ → ℝ → ℝ) (φ w : ℝ → ℝ) (x y : ℝ) : ℝ :=
  lamC * Rth 0 x y + (1 - lamC) * (P x y + φ x + φ y) - (hb x + hb y) / 2 - S x y
    - (plimC - x) * w y - (plimC - y) * w x

/-- hinge `ψ_{t0}(x) = (x - t0)_+ h(x)` -/
noncomputable def psiC (x : ℝ) : ℝ := max (x - 83 / 250) 0 * hb x

/-- certificate 1 (`Lfl`) -/
def CertLfl : Prop :=
  ∃ (P S : ℝ → ℝ → ℝ) (φ w : ℝ → ℝ), PsdKernel P ∧ PsdKernel S ∧ (∀ x, 0 ≤ x → x ≤ 1 → 0 ≤ w x) ∧
    ∀ x y, 0 ≤ x → x ≤ 1 → 0 ≤ y → y ≤ 1 →
      0 ≤ G1fun P φ x y ∧
      0 ≤ Qfun P S φ w x y + (33083 / 50000000) * ((hb x + hb y) / 2)

/-- certificate 2 (`cs`) -/
def CertCs : Prop :=
  ∃ (P S : ℝ → ℝ → ℝ) (φ w : ℝ → ℝ), PsdKernel P ∧ PsdKernel S ∧ (∀ x, 0 ≤ x → x ≤ 1 → 0 ≤ w x) ∧
    ∀ x y, 0 ≤ x → x ≤ 1 → 0 ≤ y → y ≤ 1 →
      0 ≤ G1fun P φ x y ∧
      0 ≤ Qfun P S φ w x y + (33083 / 50000000) * ((hb x + hb y) / 2)
          - (94691 / 2000000) * ((psiC x + psiC y) / 2)

/-- certificate 3 (`gt`) -/
def CertGt : Prop :=
  ∃ (P S : ℝ → ℝ → ℝ) (φ w v : ℝ → ℝ), PsdKernel P ∧ PsdKernel S ∧ (∀ x, 0 ≤ x → x ≤ 1 → 0 ≤ w x) ∧
    (∀ x, 0 ≤ x → x ≤ 1 → 0 ≤ v x) ∧
    ∀ x y, 0 ≤ x → x ≤ 1 → 0 ≤ y → y ≤ 1 →
      0 ≤ G1fun P φ x y ∧
      0 ≤ Qfun P S φ w x y - (152303 / 10000000) * ((hb x + hb y) / 2)
          - (3 / 10 - hb x) * v y - (3 / 10 - hb y) * v x

/-- certificate 4 (`chi84`) -/
def CertChi : Prop :=
  ∃ (P S : ℝ → ℝ → ℝ) (φ w v : ℝ → ℝ), PsdKernel P ∧ PsdKernel S ∧ (∀ x, 0 ≤ x → x ≤ 1 → 0 ≤ w x) ∧
    (∀ x, 0 ≤ x → x ≤ 1 → 0 ≤ v x) ∧
    ∀ x y, 0 ≤ x → x ≤ 1 → 0 ≤ y → y ≤ 1 →
      0 ≤ G1fun P φ x y ∧
      0 ≤ Qfun P S φ w x y + (33083 / 50000000) * ((hb x + hb y) / 2)
          - (36061 / 2000000) * ((hb x + hb y) / 2 - 21 / 25)
          - (hb x - 21 / 25) * v y - (hb y - 21 / 25) * v x

/-- The eight pointwise inequalities `G_{1,r}, G_{2,r} ≥ 0` of Blueprint 2.2 together with the PSD / sign
conditions on the witnesses (Arb stages 4-7; proved in Lean as `pointwiseCerts_proof` in `Thm48.lean`). -/
def PointwiseCerts : Prop := CertLfl ∧ CertCs ∧ CertGt ∧ CertChi

end UCFormal
