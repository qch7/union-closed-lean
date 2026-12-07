module

public import Mathlib
public import UCFormal.CoupleDef
public import UCFormal.Loewner
public import UCFormal.K2Series
public import UCFormal.UniChain
public import UCFormal.ZChain
public import UCFormal.SingleEnt
public import UCFormal.Numerics
public import UCFormal.Params

@[expose] public section

/-!
# Theorem 42 for the real entropy of a union-closed family (Blueprint 1.5)

For a nonempty union-closed `F` and any coordinate order `j` (injective on `range n`, hence a bijection onto
`Fin n`):   `c_42 · H(A) ≤ Σ_k p_{j k} · H(A_{j k} | A_{j <k})`,   assuming the numerical Lemma L1.4 (`F42Nonneg`).
Proof: coupling bound for `θ = 0` and `θ = θ_42` (Lemma L1.3), the NSD-kernel inequality
`∬K₂ dJ_θ ≤ ∬K₂ d(μ⊗μ)` (Lemmas L1.1 + L1.2), and `F_42 ≥ 0`.   No `sorry`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

section pieces

variable {F : Finset (Finset (Fin n))} {j : ℕ → Fin n}

/-- shorthand for the one-step conditional frequency -/
noncomputable abbrev XX (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (k : ℕ) (a : Finset (Fin n)) : ℝ :=
  xr F (T j k) (j k) a

/-- the NSD-kernel inequality: `Σ W^θ K₂ ≤ Σ W^0 K₂` -/
theorem K2_sum_le (hF : F.Nonempty) {θ : ℝ} (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hj : Set.InjOn j (Finset.range n : Set ℕ)) {k : ℕ} (hk : k ≤ n) :
    ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b * K2 (XX F j k a) (XX F j k b)
      ≤ ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j 0 k a b * K2 (XX F j k a) (XX F j k b) := by
  let D : Finset (Fin n) → Finset (Fin n) → ℝ := fun a b => W F j θ k a b - W F j 0 k a b
  let g : ℕ → Finset (Fin n) → Finset (Fin n) → ℝ := fun m a b =>
    (((1 - XX F j k a) - (1 - XX F j k a) ^ (m + 2)) * ((1 - XX F j k b) - (1 - XX F j k b) ^ (m + 2)))
      / (((m : ℝ) + 2) * ((m : ℝ) + 1))
  have hs : ∀ a b, HasSum (fun m => g m a b) (-(Real.log 2) * K2 (XX F j k a) (XX F j k b)) := fun a b =>
    K2_hasSum (xr_nonneg _ _ _ _) (xr_le_one _ _ _ _) (xr_nonneg _ _ _ _) (xr_le_one _ _ _ _)
  have h : HasSum (fun m => ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), D a b * g m a b)
      (∑ a : Finset (Fin n), ∑ b : Finset (Fin n), D a b * (-(Real.log 2) * K2 (XX F j k a) (XX F j k b))) := by
    apply hasSum_sum; intro a _
    apply hasSum_sum; intro b _
    exact (hs a b).mul_left (D a b)
  have hnn : ∀ m, 0 ≤ ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), D a b * g m a b := by
    intro m
    set φ : Finset (Fin n) → ℝ := fun a => (1 - XX F j k a) - (1 - XX F j k a) ^ (m + 2) with hφ
    have hc : (0 : ℝ) < ((m : ℝ) + 2) * ((m : ℝ) + 1) := by positivity
    have e : ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), D a b * g m a b
        = (QQ F j θ k φ - QQ F j 0 k φ) / (((m : ℝ) + 2) * ((m : ℝ) + 1)) := by
      unfold QQ
      rw [← Finset.sum_sub_distrib, Finset.sum_div]
      apply Finset.sum_congr rfl; intro a _
      rw [← Finset.sum_sub_distrib, Finset.sum_div]
      apply Finset.sum_congr rfl; intro b _
      simp only [D, g, hφ]
      ring
    rw [e]
    apply div_nonneg _ hc.le
    have := (loewner (F := F) hθ0 hθ1 hj k hk φ).2
    linarith
  have h0 := h.nonneg hnn
  have e2 : ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), D a b * (-(Real.log 2) * K2 (XX F j k a) (XX F j k b))
      = -(Real.log 2) * ((∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b * K2 (XX F j k a) (XX F j k b))
          - ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j 0 k a b * K2 (XX F j k a) (XX F j k b)) := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl; intro a _
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl; intro b _
    simp only [D]; ring
  rw [e2] at h0
  have hl : 0 < Real.log 2 := Real.log_pos (by norm_num)
  nlinarith

/-- one-step entropy increment in bits -/
theorem jointEnt_step (hF : F.Nonempty) (hj : Set.InjOn j (Finset.range n : Set ℕ)) {k : ℕ} (hk : k < n) :
    jointEnt F (T j (k + 1)) - jointEnt F (T j k)
      = ∑ a : Finset (Fin n), pr F (T j k) a * hb (XX F j k a) := by
  have hek : j k ∉ T j k := j_not_mem_T hj hk
  have h := Ent_step hF hek
  rw [← T_succ] at h
  unfold jointEnt
  rw [h]
  have hl : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  rw [add_div, add_sub_cancel_left, Finset.sum_div]
  apply Finset.sum_congr rfl; intro a _
  rw [hb_eq]
  simp only [XX]
  ring

theorem Ent_univ (hF : F.Nonempty) : Ent F Finset.univ = Real.log F.card := by
  have hN : (0 : ℝ) < F.card := by exact_mod_cast hF.card_pos
  unfold Ent
  have : ∀ A ∈ F, Real.log ((F.card : ℝ) / cls F Finset.univ A) = Real.log F.card := by
    intro A hA
    have : cls F Finset.univ A = 1 := by
      unfold cls
      rw [Finset.card_eq_one]
      refine ⟨A, ?_⟩
      ext B
      simp only [Finset.mem_filter, Finset.inter_univ, Finset.mem_singleton]
      constructor
      · intro h; exact h.2
      · intro h; subst h; exact ⟨hA, rfl⟩
    rw [this]; simp
  rw [Finset.sum_congr rfl this, Finset.sum_const, nsmul_eq_mul]
  field_simp

theorem jointEnt_univ (hF : F.Nonempty) : jointEnt F Finset.univ = Real.log F.card / Real.log 2 := by
  unfold jointEnt; rw [Ent_univ hF]

/-- `Σ_k ΔH_k = H(A)` -/
theorem jointEnt_telescope (hF : F.Nonempty) (hj : Set.InjOn j (Finset.range n : Set ℕ)) :
    ∑ k ∈ Finset.range n, (jointEnt F (T j (k + 1)) - jointEnt F (T j k)) = jointEnt F Finset.univ := by
  rw [Finset.sum_range_sub (fun k => jointEnt F (T j k)), T_full hj, T_zero]
  unfold jointEnt; rw [Ent_empty hF]; simp

/-- the independent coupling `θ = 0`:  `Σ π π h(x+y-xy) = 2(1-p)ΔH + Σ π π K₂`. -/
theorem S0_decomp (hF : F.Nonempty) (k : ℕ) :
    ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), pr F (T j k) a * pr F (T j k) b *
        hb (rr 0 (XX F j k a) (XX F j k b))
      = 2 * (1 - freq F (j k)) * (∑ a : Finset (Fin n), pr F (T j k) a * hb (XX F j k a))
        + ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), pr F (T j k) a * pr F (T j k) b *
            K2 (XX F j k a) (XX F j k b) := by
  have hpt : ∀ x y : ℝ, hb (rr 0 x y) = (1 - y) * hb x + (1 - x) * hb y + K2 x y := by
    intro x y; unfold rr K2; ring_nf
  have hu : ∑ b : Finset (Fin n), pr F (T j k) b * (1 - XX F j k b) = 1 - freq F (j k) := by
    simp only [mul_sub, mul_one, Finset.sum_sub_distrib]
    rw [pr_sum hF, ← pr_xr_sum hF (T j k) (j k)]
  have h1 : ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), pr F (T j k) a * pr F (T j k) b *
        ((1 - XX F j k b) * hb (XX F j k a))
      = (∑ a : Finset (Fin n), pr F (T j k) a * hb (XX F j k a)) * (1 - freq F (j k)) := by
    rw [← hu, Finset.sum_mul_sum]
    apply Finset.sum_congr rfl; intro a _
    apply Finset.sum_congr rfl; intro b _
    ring
  have h2 : ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), pr F (T j k) a * pr F (T j k) b *
        ((1 - XX F j k a) * hb (XX F j k b))
      = (∑ a : Finset (Fin n), pr F (T j k) a * hb (XX F j k a)) * (1 - freq F (j k)) := by
    rw [← hu, Finset.sum_mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro a _
    apply Finset.sum_congr rfl; intro b _
    ring
  simp only [hpt, mul_add, Finset.sum_add_distrib]
  rw [h1, h2]
  ring

/-- the coupling bound in bits -/
theorem coupling_bits (hF : F.Nonempty) (hU : UnionClosed F) {θ : ℝ} (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hj : Set.InjOn j (Finset.range n : Set ℕ)) :
    ∑ k ∈ Finset.range n, ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b *
        hb (rr θ (XX F j k a) (XX F j k b)) ≤ jointEnt F Finset.univ := by
  have hl : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have h := coupling_bound hF hU hθ0 hθ1 hj
  rw [jointEnt_univ hF, le_div_iff₀ hl]
  calc (∑ k ∈ Finset.range n, ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b *
        hb (rr θ (XX F j k a) (XX F j k b))) * Real.log 2
      = ∑ k ∈ Finset.range n, ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b *
        Real.binEntropy (rr θ (XX F j k a) (XX F j k b)) := by
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl; intro k _
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl; intro a _
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl; intro b _
        rw [hb_eq]; field_simp
    _ ≤ Real.log F.card := h

/-- **Theorem 42 (entropy version).**  Assuming Lemma L1.4 (`F42Nonneg`, proved as `FC.F42Nonneg_proof` in `F42Final.lean`). -/
theorem thm42_core (hF42 : F42Nonneg) (hF : F.Nonempty) (hU : UnionClosed F)
    (hj : Set.InjOn j (Finset.range n : Set ℕ)) :
    par.c42 * jointEnt F Finset.univ ≤
      ∑ k ∈ Finset.range n, freq F (j k) * (jointEnt F (T j (k + 1)) - jointEnt F (T j k)) := by
  have hθ0 : 0 ≤ theta42 := by unfold theta42; norm_num
  have hθ1 : theta42 ≤ 1 := by unfold theta42; norm_num
  have hlam0 : 0 < lam42 := by unfold lam42; norm_num
  have hlam1 : lam42 < 1 := by unfold lam42; norm_num
  have hkey : 2 * lam42 * (1 - par.c42) = 1 := by unfold lam42 par; norm_num
  have hc1 : 0 < 1 - par.c42 := by unfold par; norm_num
  set Hn := jointEnt F Finset.univ with hHn
  -- per-level quantities
  set Δ : ℕ → ℝ := fun k => jointEnt F (T j (k + 1)) - jointEnt F (T j k) with hΔ
  set p : ℕ → ℝ := fun k => freq F (j k) with hp
  set S0 : ℕ → ℝ := fun k => ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j 0 k a b *
        hb (rr 0 (XX F j k a) (XX F j k b)) with hS0
  set Sθ : ℕ → ℝ := fun k => ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j theta42 k a b *
        hb (rr theta42 (XX F j k a) (XX F j k b)) with hSθ
  set K0 : ℕ → ℝ := fun k => ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j 0 k a b *
        K2 (XX F j k a) (XX F j k b) with hK0
  set K1 : ℕ → ℝ := fun k => ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j theta42 k a b *
        K2 (XX F j k a) (XX F j k b) with hK1
  have hdec : ∀ k ∈ Finset.range n, S0 k = 2 * (1 - p k) * Δ k + K0 k := by
    intro k hk
    have hk' : k < n := Finset.mem_range.mp hk
    simp only [hS0, hK0, hp, hΔ, W_zero_eq hF hj k hk'.le]
    rw [S0_decomp hF k, jointEnt_step hF hj hk']
  have hF42k : ∀ k ∈ Finset.range n, 0 ≤ lam42 * K1 k + (1 - lam42) * Sθ k := by
    intro k hk
    have : 0 ≤ ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j theta42 k a b *
        F42 (XX F j k a) (XX F j k b) := by
      apply Finset.sum_nonneg; intro a _
      apply Finset.sum_nonneg; intro b _
      exact mul_nonneg (W_nonneg hθ0 hθ1 k a b)
        (hF42 _ _ (xr_nonneg _ _ _ _) (xr_le_one _ _ _ _) (xr_nonneg _ _ _ _) (xr_le_one _ _ _ _))
    have e : ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j theta42 k a b *
        F42 (XX F j k a) (XX F j k b) = lam42 * K1 k + (1 - lam42) * Sθ k := by
      simp only [hK1, hSθ, Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl; intro a _
      apply Finset.sum_congr rfl; intro b _
      simp only [F42, rr]
      ring
    linarith
  have hK : ∀ k ∈ Finset.range n, K1 k ≤ K0 k := fun k hk =>
    K2_sum_le hF hθ0 hθ1 hj (Finset.mem_range.mp hk).le
  have hsum0 : ∑ k ∈ Finset.range n, S0 k ≤ Hn := coupling_bits hF hU le_rfl zero_le_one hj
  have hsumθ : ∑ k ∈ Finset.range n, Sθ k ≤ Hn := coupling_bits hF hU hθ0 hθ1 hj
  have hsumΔ : ∑ k ∈ Finset.range n, Δ k = Hn := jointEnt_telescope hF hj
  -- combine
  have hcomb : lam42 * (∑ k ∈ Finset.range n, S0 k) + (1 - lam42) * (∑ k ∈ Finset.range n, Sθ k) ≤ Hn := by
    nlinarith
  have h1 : ∑ k ∈ Finset.range n, S0 k
      = ∑ k ∈ Finset.range n, (2 * (1 - p k) * Δ k) + ∑ k ∈ Finset.range n, K0 k := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl hdec
  have h2 : 0 ≤ lam42 * (∑ k ∈ Finset.range n, K0 k) + (1 - lam42) * (∑ k ∈ Finset.range n, Sθ k) := by
    have := Finset.sum_nonneg hF42k
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at this
    have h3 : lam42 * ∑ k ∈ Finset.range n, K1 k ≤ lam42 * ∑ k ∈ Finset.range n, K0 k :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum hK) hlam0.le
    linarith
  have h4 : ∑ k ∈ Finset.range n, (2 * (1 - p k) * Δ k)
      = 2 * (Hn - ∑ k ∈ Finset.range n, p k * Δ k) := by
    rw [← hsumΔ, ← Finset.sum_sub_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl; intro k _; ring
  have hfin : 2 * lam42 * (Hn - ∑ k ∈ Finset.range n, p k * Δ k) ≤ Hn := by
    rw [h1, h4] at hcomb
    nlinarith
  have hmul := mul_le_mul_of_nonneg_left hfin hc1.le
  have : (1 - par.c42) * (2 * lam42 * (Hn - ∑ k ∈ Finset.range n, p k * Δ k))
      = Hn - ∑ k ∈ Finset.range n, p k * Δ k := by
    have : (1 - par.c42) * (2 * lam42) = 1 := by linarith
    calc _ = ((1 - par.c42) * (2 * lam42)) * (Hn - ∑ k ∈ Finset.range n, p k * Δ k) := by ring
      _ = _ := by rw [this, one_mul]
  rw [this] at hmul
  show par.c42 * Hn ≤ ∑ k ∈ Finset.range n, p k * Δ k
  nlinarith

end pieces

end UCFormal
