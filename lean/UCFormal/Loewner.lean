module

public import Mathlib
public import UCFormal.CoupleDef
public import UCFormal.MinKer

@[expose] public section

/-!
# Loewner monotonicity of the mixing coupling (Blueprint Lemma L1.2 = Theorem 44)

For all `φ` on prefixes and `θ ∈ [0,1]`:   `Σ_{a,b} W^θ_k(a,b) φ(a) φ(b)  ≥  Σ_{a,b} W^0_k(a,b) φ(a) φ(b)  ≥ 0`.
Proof by induction on `k` with the one-step expansion
   `Q^θ_{k+1}(φ) = Q^θ_k(m) + θ Σ W^θ_k(a,b) κ(x_a,x_b) d(a) d(b)`
and the Schur product theorem (Mathlib `Matrix.PosSemidef.hadamard`) for the last term.
No `sorry`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

lemma psd_form {ι : Type*} [Fintype ι] {M : Matrix ι ι ℝ} (hM : M.PosSemidef) (c : ι → ℝ) :
    0 ≤ ∑ a, ∑ b, c a * M a b * c b := by
  have h := hM.dotProduct_mulVec_nonneg c
  simp only [dotProduct, Matrix.mulVec, Pi.star_apply, star_trivial] at h
  convert h using 1
  apply Finset.sum_congr rfl
  intro a _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro b _
  ring

lemma psd_of_form {ι : Type*} [Fintype ι] {M : Matrix ι ι ℝ} (hs : ∀ a b, M a b = M b a)
    (hq : ∀ c : ι → ℝ, 0 ≤ ∑ a, ∑ b, c a * M a b * c b) : M.PosSemidef := by
  apply Matrix.PosSemidef.of_dotProduct_mulVec_nonneg
  · ext i j
    simp [Matrix.conjTranspose_apply, hs i j]
  · intro c
    have h := hq c
    simp only [dotProduct, Matrix.mulVec, Pi.star_apply, star_trivial]
    convert h using 1
    apply Finset.sum_congr rfl
    intro a _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro b _
    ring

lemma Tk_symm (θ x y : ℝ) (α β : Bool) : Tk θ x y α β = Tk θ y x β α := by
  unfold Tk kap
  rw [min_comm x y]
  ring

lemma W_symm (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (θ : ℝ) :
    ∀ (k : ℕ) (a b : Finset (Fin n)), W F j θ k a b = W F j θ k b a := by
  intro k
  induction k with
  | zero => intro a b; simp only [W]; simp [and_comm]
  | succ k ih =>
    intro a b
    simp only [W]
    rw [ih, Tk_symm]

/-- the quadratic form of the level-`k` pair weights -/
noncomputable def QQ (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (θ : ℝ) (k : ℕ)
    (φ : Finset (Fin n) → ℝ) : ℝ :=
  ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b * (φ a * φ b)

/-- averaged continuation `m(a) = Σ_α P_x(α) φ(a_α)` -/
noncomputable def mfun (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (k : ℕ)
    (φ : Finset (Fin n) → ℝ) (a : Finset (Fin n)) : ℝ :=
  ∑ α : Bool, Px (xr F (T j k) (j k) a) α * φ (ext (j k) α a)

/-- signed difference `d(a) = Σ_α s(α) φ(a_α)` -/
noncomputable def dfun (j : ℕ → Fin n) (k : ℕ) (φ : Finset (Fin n) → ℝ) (a : Finset (Fin n)) : ℝ :=
  ∑ α : Bool, sg α * φ (ext (j k) α a)

lemma QQ_succ (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (θ : ℝ) {k : ℕ} (hek : j k ∉ T j k)
    (φ : Finset (Fin n) → ℝ) :
    QQ F j θ (k + 1) φ = QQ F j θ k (mfun F j k φ) +
      θ * ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b *
        (kap (xr F (T j k) (j k) a) (xr F (T j k) (j k) b) * (dfun j k φ a * dfun j k φ b)) := by
  unfold QQ
  rw [step_expand F j θ hek (fun a b => φ a * φ b), Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro a _
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro b _
  simp only [mfun, dfun, Fintype.sum_bool, Tk, Px, sg]
  simp only [Bool.true_eq_false, if_true, if_false, ite_true, ite_false]
  ring

variable {F : Finset (Finset (Fin n))} {j : ℕ → Fin n} {θ : ℝ}

lemma R_nonneg (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) {k : ℕ}
    (hA : ∀ φ : Finset (Fin n) → ℝ, 0 ≤ QQ F j θ k φ) (d : Finset (Fin n) → ℝ) :
    0 ≤ ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b *
        (kap (xr F (T j k) (j k) a) (xr F (T j k) (j k) b) * (d a * d b)) := by
  let M1 : Matrix (Finset (Fin n)) (Finset (Fin n)) ℝ := Matrix.of fun a b => W F j θ k a b
  let M2 : Matrix (Finset (Fin n)) (Finset (Fin n)) ℝ :=
    Matrix.of fun a b => kap (xr F (T j k) (j k) a) (xr F (T j k) (j k) b)
  have h1 : M1.PosSemidef := by
    apply psd_of_form
    · intro a b; exact W_symm F j θ k a b
    · intro c
      have := hA c
      unfold QQ at this
      convert this using 1
      apply Finset.sum_congr rfl; intro a _
      apply Finset.sum_congr rfl; intro b _
      simp only [M1, Matrix.of_apply]; ring
  have h2 : M2.PosSemidef := by
    apply psd_of_form
    · intro a b; simp only [M2, Matrix.of_apply, kap]; rw [min_comm]; ring
    · intro c
      have := minKer_form (fun a : Finset (Fin n) => xr F (T j k) (j k) a)
        (fun a => xr_nonneg _ _ _ _) (fun a => xr_le_one _ _ _ _) c
      simpa [M2, kap] using this
  have h3 := psd_form (h1.hadamard h2) d
  convert h3 using 1
  apply Finset.sum_congr rfl; intro a _
  apply Finset.sum_congr rfl; intro b _
  simp only [Matrix.hadamard_apply, M1, M2, Matrix.of_apply]
  ring

/-- **Loewner monotonicity.**  For `θ ∈ [0,1]`, `k ≤ n` and every `φ`:
`0 ≤ Q^θ_k(φ)` and `Q^0_k(φ) ≤ Q^θ_k(φ)`. -/
theorem loewner (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hj : Set.InjOn j (Finset.range n : Set ℕ)) :
    ∀ k, k ≤ n → ∀ φ : Finset (Fin n) → ℝ,
      0 ≤ QQ F j θ k φ ∧ QQ F j 0 k φ ≤ QQ F j θ k φ := by
  intro k
  induction k with
  | zero =>
    intro _ φ
    have : ∀ θ' : ℝ, QQ F j θ' 0 φ = φ ∅ * φ ∅ := by
      intro θ'
      simp [QQ, W, ite_and, Finset.sum_ite_eq']
    rw [this, this]
    exact ⟨mul_self_nonneg _, le_rfl⟩
  | succ k ih =>
    intro hk φ
    have hek : j k ∉ T j k := j_not_mem_T hj (by omega)
    obtain ⟨ih1, ih2⟩ := ih (by omega) (mfun F j k φ)
    have hR := R_nonneg hθ0 hθ1 (F := F) (j := j) (k := k) (fun ψ => (ih (by omega) ψ).1) (dfun j k φ)
    rw [QQ_succ F j θ hek, QQ_succ F j 0 hek]
    constructor
    · nlinarith [mul_nonneg hθ0 hR]
    · simp only [zero_mul, add_zero]
      nlinarith [mul_nonneg hθ0 hR]

end UCFormal
