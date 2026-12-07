module

public import Mathlib

@[expose] public section

/-!
# Two abstract real-analysis lemmas on entropy (no probability theory needed)

* `log_sum_step`:  splitting a mass `s = Σ w_i` into the parts `Σ w_i r_i` and `Σ w_i (1 - r_i)` gains at least
  `Σ w_i h(r_i)` of (nat) entropy  (concavity of the binary entropy).
* `ent_le_log_card`: a probability vector supported on a finite set `F` has entropy `≤ log |F|`.
No `sorry`.
-/

open Finset

namespace UCFormal

lemma log_sum_step {ι : Type*} [Fintype ι] (w r : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (hr0 : ∀ i, 0 ≤ r i)
    (hr1 : ∀ i, r i ≤ 1) :
    ∑ i, w i * Real.binEntropy (r i) + Real.negMulLog (∑ i, w i)
      ≤ Real.negMulLog (∑ i, w i * r i) + Real.negMulLog (∑ i, w i * (1 - r i)) := by
  set s := ∑ i, w i with hs
  have hs0 : 0 ≤ s := Finset.sum_nonneg fun i _ => hw i
  rcases hs0.eq_or_lt with h0 | hpos
  · -- all weights vanish
    have hz : ∀ i, w i = 0 := fun i => by
      have := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hw i)).mp h0.symm i (Finset.mem_univ i)
      exact this
    simp [hz]
    rw [← h0]; simp
  · set u := ∑ i, w i * r i with hu
    have hu0 : 0 ≤ u := Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (hr0 i)
    have hus : u ≤ s := by
      apply Finset.sum_le_sum; intro i _
      exact mul_le_of_le_one_right (hw i) (hr1 i)
    have hu' : ∑ i, w i * (1 - r i) = s - u := by
      simp only [mul_sub, mul_one, Finset.sum_sub_distrib]
      rfl
    rw [hu']
    set ρ := u / s with hρ
    have hρ0 : 0 ≤ ρ := div_nonneg hu0 hpos.le
    have hρ1 : ρ ≤ 1 := (div_le_one hpos).mpr hus
    -- Jensen
    have hJ : ∑ i, (w i / s) • Real.binEntropy (r i) ≤ Real.binEntropy (∑ i, (w i / s) • r i) := by
      apply Real.strictConcave_binEntropy.concaveOn.le_map_sum
      · intro i _; exact div_nonneg (hw i) hpos.le
      · rw [← Finset.sum_div]; exact div_self hpos.ne'
      · intro i _; exact ⟨hr0 i, hr1 i⟩
    have e1 : ∑ i, (w i / s) • r i = ρ := by
      simp only [smul_eq_mul, hρ, hu]
      rw [Finset.sum_div]
      apply Finset.sum_congr rfl; intro i _; ring
    rw [e1] at hJ
    have e2 : ∑ i, w i * Real.binEntropy (r i) = s * ∑ i, (w i / s) • Real.binEntropy (r i) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro i _
      simp only [smul_eq_mul]; field_simp
    have hus' : u = s * ρ := by rw [hρ]; field_simp
    have hsu : s - u = s * (1 - ρ) := by rw [hus']; ring
    rw [e2, hsu]
    conv_rhs => rw [hus']
    rw [Real.negMulLog_mul s ρ, Real.negMulLog_mul s (1 - ρ),
      Real.binEntropy_eq_negMulLog_add_negMulLog_one_sub] at *
    have := mul_le_mul_of_nonneg_left hJ hpos.le
    nlinarith [this]

lemma ent_le_log_card {α : Type*} [Fintype α] {F : Finset α} (hF : F.Nonempty) (q : α → ℝ)
    (hq0 : ∀ z, 0 ≤ q z) (hsupp : ∀ z, q z ≠ 0 → z ∈ F) (hsum : ∑ z, q z = 1) :
    ∑ z, Real.negMulLog (q z) ≤ Real.log F.card := by
  classical
  have hcard : (0 : ℝ) < F.card := by exact_mod_cast hF.card_pos
  have hsF : ∑ z ∈ F, q z = 1 := by
    rw [← hsum]
    apply Finset.sum_subset (Finset.subset_univ _)
    intro z _ hz
    by_contra h
    exact hz (hsupp z h)
  have hent : ∑ z, Real.negMulLog (q z) = ∑ z ∈ F, Real.negMulLog (q z) := by
    symm
    apply Finset.sum_subset (Finset.subset_univ _)
    intro z _ hz
    have : q z = 0 := by by_contra h; exact hz (hsupp z h)
    simp [this]
  rw [hent]
  have hJ := Real.concaveOn_negMulLog.le_map_sum (t := F) (w := fun _ => (1 : ℝ) / F.card) (p := q)
    (fun _ _ => by positivity)
    (by rw [Finset.sum_const, nsmul_eq_mul]; field_simp)
    (fun z _ => hq0 z)
  simp only [smul_eq_mul] at hJ
  rw [← Finset.mul_sum] at hJ
  have e3 : ∑ x ∈ F, 1 / (F.card : ℝ) * q x = 1 / F.card := by
    rw [← Finset.mul_sum, hsF, mul_one]
  rw [e3] at hJ
  have h2 : Real.negMulLog (1 / (F.card : ℝ)) = (1 / F.card) * Real.log F.card := by
    simp only [Real.negMulLog, one_div, Real.log_inv]
    field_simp
  rw [h2] at hJ
  have := mul_le_mul_of_nonneg_left hJ hcard.le
  field_simp at this
  linarith

end UCFormal
