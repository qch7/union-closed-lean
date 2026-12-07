module

public import Mathlib
public import UCFormal.TailDef
public import UCFormal.TailNum

@[expose] public section

open Finset

namespace UCFormal
namespace Tail

noncomputable section

lemma one_sub_tB1 : 1 - tB1 = 72921 / 78125 := by unfold tB1; norm_num
lemma one_sub_tB2 : 1 - tB2 = 7094241 / 10000000 := by unfold tB2; norm_num
lemma tB1_pos : 0 < tB1 := by unfold tB1; norm_num
lemma tB1_lt_tB2 : tB1 < tB2 := by unfold tB1 tB2; norm_num
lemma tB2_lt_one : tB2 < 1 := by unfold tB2; norm_num
lemma kap_pos : 0 < kap := by unfold kap c42R t0R αA csR; norm_num
lemma capB_nonneg : 0 ≤ capB := by unfold capB αB chiR; norm_num

lemma mid_le_capB0 : -Cb + kap * Real.log (1 - tB1) ≤ capB := by
  have h := lg_tB1_hi
  rw [← one_sub_tB1] at h
  have h' : kap * Real.log (1 - tB1) ≤ kap * ((-1723336117033 : ℝ) / 25000000000000) :=
    mul_le_mul_of_nonneg_left h kap_pos.le
  have e : -Cb + kap * ((-1723336117033 : ℝ) / 25000000000000) ≤ capB := by
    unfold Cb kap capB c42R t0R αA csR αB chiR; norm_num
  linarith

lemma mid_nonneg0 : 0 ≤ -Cb + kap * Real.log (1 - tB2) := by
  have h := lg_tB2_lo
  rw [← one_sub_tB2] at h
  have h' : kap * ((-17165088242433 : ℝ) / 50000000000000) ≤ kap * Real.log (1 - tB2) :=
    mul_le_mul_of_nonneg_left h kap_pos.le
  have e : 0 ≤ -Cb + kap * ((-17165088242433 : ℝ) / 50000000000000) := by
    unfold Cb kap c42R t0R αA csR; norm_num
  linarith

lemma mid_nonneg (τ : ℝ) (h : τ ≤ tB2) : 0 ≤ -Cb + kap * Real.log (1 - τ) := by
  have h3 : Real.log (1 - tB2) ≤ Real.log (1 - τ) :=
    Real.log_le_log (by linarith [tB2_lt_one]) (by linarith)
  have := mul_le_mul_of_nonneg_left h3 kap_pos.le
  linarith [mid_nonneg0]

lemma mid_le (τ : ℝ) (h : tB1 ≤ τ) (h2 : τ < 1) : -Cb + kap * Real.log (1 - τ) ≤ capB := by
  have h3 : Real.log (1 - τ) ≤ Real.log (1 - tB1) :=
    Real.log_le_log (by linarith) (by linarith)
  have := mul_le_mul_of_nonneg_left h3 kap_pos.le
  linarith [mid_le_capB0]

lemma ub_eq_cap {τ : ℝ} (h : τ ≤ tB1) : ub τ = capB := by
  unfold ub; rw [if_pos h]

lemma ub_eq_mid {τ : ℝ} (h1 : tB1 < τ) (h2 : τ < tB2) :
    ub τ = -Cb + kap * Real.log (1 - τ) := by
  unfold ub; rw [if_neg (not_le.mpr h1), if_pos h2]

lemma ub_eq_zero {τ : ℝ} (h : tB2 ≤ τ) : ub τ = 0 := by
  unfold ub
  rw [if_neg (not_le.mpr (lt_of_lt_of_le tB1_lt_tB2 h)), if_neg (not_lt.mpr h)]

theorem ub_nonneg (τ : ℝ) : 0 ≤ ub τ := by
  by_cases h1 : τ ≤ tB1
  · rw [ub_eq_cap h1]; exact capB_nonneg
  · by_cases h2 : τ < tB2
    · rw [ub_eq_mid (not_le.mp h1) h2]; exact mid_nonneg τ h2.le
    · rw [ub_eq_zero (not_lt.mp h2)]

theorem ub_le_capB (τ : ℝ) : ub τ ≤ capB := by
  by_cases h1 : τ ≤ tB1
  · rw [ub_eq_cap h1]
  · by_cases h2 : τ < tB2
    · rw [ub_eq_mid (not_le.mp h1) h2]
      exact mid_le τ (not_le.mp h1).le (h2.trans tB2_lt_one)
    · rw [ub_eq_zero (not_lt.mp h2)]; exact capB_nonneg

theorem ub_antitone : Antitone ub := by
  intro a b hab
  by_cases ha : a ≤ tB1
  · rw [ub_eq_cap ha]; exact ub_le_capB b
  · have ha' := not_le.mp ha
    by_cases ha2 : a < tB2
    · by_cases hb2 : b < tB2
      · rw [ub_eq_mid ha' ha2, ub_eq_mid (lt_of_lt_of_le ha' hab) hb2]
        have h3 : Real.log (1 - b) ≤ Real.log (1 - a) :=
          Real.log_le_log (by linarith [tB2_lt_one]) (by linarith)
        have := mul_le_mul_of_nonneg_left h3 kap_pos.le
        linarith
      · rw [ub_eq_zero (not_lt.mp hb2), ub_eq_mid ha' ha2]
        exact mid_nonneg a ha2.le
    · have h0 : ub a = 0 := ub_eq_zero (not_lt.mp ha2)
      have h0' : ub b = 0 := ub_eq_zero ((not_lt.mp ha2).trans hab)
      rw [h0, h0']

noncomputable def Bint (τ : ℝ) : ℝ := ∫ u in (0:ℝ)..τ, ub u
noncomputable def Fm (t : ℝ) : ℝ := -t - (1 - t) * Real.log (1 - t)

lemma ub_ii (a b : ℝ) : IntervalIntegrable ub MeasureTheory.volume a b :=
  ub_antitone.intervalIntegrable

lemma Bint_sub (a b : ℝ) : Bint b - Bint a = ∫ x in a..b, ub x := by
  unfold Bint
  exact intervalIntegral.integral_interval_sub_left (ub_ii _ _) (ub_ii _ _)

lemma Bint_zero : Bint 0 = 0 := by unfold Bint; simp

lemma cell_hi (a b : ℝ) (hab : a ≤ b) : Bint b - Bint a ≤ (b - a) * ub a := by
  rw [Bint_sub]
  have := intervalIntegral.integral_mono_on hab (ub_ii a b)
    (intervalIntegrable_const (c := ub a)) (fun x hx => ub_antitone hx.1)
  simpa using this

lemma cell_lo (a b : ℝ) (hab : a ≤ b) : (b - a) * ub b ≤ Bint b - Bint a := by
  rw [Bint_sub]
  have := intervalIntegral.integral_mono_on hab (intervalIntegrable_const (c := ub b))
    (ub_ii a b) (fun x hx => ub_antitone hx.2)
  simpa using this

theorem Bint_reg1 (t : ℝ) (h0 : 0 ≤ t) (h : t ≤ tB1) : Bint t = capB * t := by
  unfold Bint
  have : ∫ x in (0:ℝ)..t, ub x = ∫ x in (0:ℝ)..t, capB :=
    intervalIntegral.integral_congr (fun u hu => by
      rw [Set.uIcc_of_le h0] at hu
      exact ub_eq_cap (le_trans hu.2 h))
  rw [this, intervalIntegral.integral_const, smul_eq_mul]
  ring

theorem Bint_reg2 (t : ℝ) (h1 : tB1 ≤ t) (h2 : t ≤ tB2) :
    Bint t = capB * tB1 - Cb * (t - tB1) + kap * (Fm t - Fm tB1) := by
  have hsplit : Bint t = Bint tB1 + ∫ x in tB1..t, ub x := by
    unfold Bint
    rw [intervalIntegral.integral_add_adjacent_intervals (ub_ii _ _) (ub_ii _ _)]
  have hae : ∫ x in tB1..t, ub x = ∫ x in tB1..t, (-Cb + kap * Real.log (1 - x)) := by
    apply intervalIntegral.integral_congr_ae
    have hne : ∀ᵐ x ∂MeasureTheory.volume, x ∉ ({tB2} : Set ℝ) :=
      (Set.countable_singleton tB2).ae_notMem _
    filter_upwards [hne] with x hx hmem
    rw [Set.uIoc_of_le h1] at hmem
    have hx' : x ≠ tB2 := by simpa using hx
    exact ub_eq_mid hmem.1 (lt_of_le_of_ne (hmem.2.trans h2) hx')
  have hderiv : ∀ x ∈ Set.uIcc tB1 t,
      HasDerivAt (fun u => -Cb * u + kap * Fm u) (-Cb + kap * Real.log (1 - x)) x := by
    intro x hx
    rw [Set.uIcc_of_le h1] at hx
    have hx1 : 1 - x ≠ 0 := by
      have := tB2_lt_one
      have := hx.2
      intro h0
      linarith
    have d1 : HasDerivAt (fun u : ℝ => 1 - u) (-1) x := by
      simpa using (hasDerivAt_id x).const_sub 1
    have d2 : HasDerivAt (fun y : ℝ => Real.log (1 - y)) (-1 / (1 - x)) x := d1.log hx1
    have d3 : HasDerivAt (fun u : ℝ => -u - (1 - u) * Real.log (1 - u))
        (-1 - ((-1) * Real.log (1 - x) + (1 - x) * (-1 / (1 - x)))) x :=
      (hasDerivAt_id x).neg.sub (d1.mul d2)
    have d4 := ((hasDerivAt_id x).const_mul (-Cb)).add (d3.const_mul kap)
    have hf : (fun u : ℝ => -Cb * u + kap * Fm u) =
        ((fun y => -Cb * id y) + fun y => kap * (-y - (1 - y) * Real.log (1 - y))) := by
      funext u; simp [Fm]
    rw [hf]
    refine d4.congr_deriv ?_
    field_simp
    ring
  have hint : IntervalIntegrable (fun x : ℝ => -Cb + kap * Real.log (1 - x))
      MeasureTheory.volume tB1 t := by
    apply ContinuousOn.intervalIntegrable
    apply ContinuousOn.add continuousOn_const
    apply ContinuousOn.mul continuousOn_const
    apply ContinuousOn.log (continuousOn_const.sub continuousOn_id)
    intro x hx
    rw [Set.uIcc_of_le h1] at hx
    have := tB2_lt_one
    have := hx.2
    intro h0
    have h0' : 1 - x = 0 := h0
    linarith
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint
  rw [hsplit, hae, hftc, Bint_reg1 tB1 tB1_pos.le le_rfl]
  ring

theorem Bint_reg3 (t : ℝ) (h : tB2 ≤ t) : Bint t = Bint tB2 := by
  have hsplit : Bint t = Bint tB2 + ∫ x in tB2..t, ub x := by
    unfold Bint
    rw [intervalIntegral.integral_add_adjacent_intervals (ub_ii _ _) (ub_ii _ _)]
  have : ∫ x in tB2..t, ub x = ∫ x in tB2..t, (0:ℝ) :=
    intervalIntegral.integral_congr (fun u hu => by
      rw [Set.uIcc_of_le h] at hu
      exact ub_eq_zero hu.1)
  rw [hsplit, this]
  simp

theorem Bint_mono_all : Monotone Bint := by
  intro a b hab
  have h := Bint_sub a b
  have : 0 ≤ ∫ x in a..b, ub x :=
    intervalIntegral.integral_nonneg hab (fun u _ => ub_nonneg u)
  linarith

theorem Bint_mono : ∀ a b : ℝ, 0 ≤ a → a ≤ b → Bint a ≤ Bint b :=
  fun a b _ hab => Bint_mono_all hab

lemma Bint_le_capB_mul (u : ℝ) (hu : 0 ≤ u) : Bint u ≤ capB * u := by
  have := cell_hi 0 u hu
  rw [Bint_zero, ub_eq_cap tB1_pos.le] at this
  linarith

theorem B_lower (N : ℕ) (hN : 1300 ≤ N) (s : ℕ) (hs : s < N) :
    Bint (((s : ℝ) + 1) / N) - capB / N ≤
      (1 / (N : ℝ)) * ∑ j ∈ range (s + 1), ub (((j : ℝ) + 1) / N) := by
  have hNpos : (0 : ℝ) < N := by
    have : (1300 : ℝ) ≤ N := by exact_mod_cast hN
    linarith
  have hcell : ∀ j ∈ range (s + 1),
      Bint (((j : ℝ) + 1 + 1) / N) - Bint (((j : ℝ) + 1) / N) ≤ (1 / (N : ℝ)) * ub (((j : ℝ) + 1) / N) := by
    intro j _
    have h := cell_hi (((j : ℝ) + 1) / N) (((j : ℝ) + 1 + 1) / N)
      (by apply div_le_div_of_nonneg_right _ hNpos.le; linarith)
    have e : ((j : ℝ) + 1 + 1) / N - ((j : ℝ) + 1) / N = 1 / N := by
      field_simp; ring
    rw [e] at h
    exact h
  have hsum := Finset.sum_le_sum hcell
  rw [← Finset.mul_sum] at hsum
  have htel : ∑ j ∈ range (s + 1),
      (Bint (((j : ℝ) + 1 + 1) / N) - Bint (((j : ℝ) + 1) / N)) =
      Bint (((s : ℝ) + 1 + 1) / N) - Bint ((((0 : ℕ) : ℝ) + 1) / N) := by
    have := Finset.sum_range_sub (fun j : ℕ => Bint (((j : ℝ) + 1) / N)) (s + 1)
    simpa [add_assoc] using this
  rw [htel] at hsum
  have h1 : Bint (((s : ℝ) + 1) / N) ≤ Bint (((s : ℝ) + 1 + 1) / N) :=
    Bint_mono_all (by apply div_le_div_of_nonneg_right _ hNpos.le; linarith)
  have h2 : Bint ((((0 : ℕ) : ℝ) + 1) / N) ≤ capB * (1 / N) := by
    have := Bint_le_capB_mul ((((0 : ℕ) : ℝ) + 1) / N) (by positivity)
    simpa using this
  have h3 : capB / N = capB * (1 / N) := by ring
  linarith

theorem Const_upper (N : ℕ) (hN : 1 ≤ N) :
    (1 / (N : ℝ)) * ∑ k ∈ range N, ub (((k : ℝ) + 1) / N) ≤ Bint 1 := by
  have hNpos : (0 : ℝ) < N := by
    have : (1 : ℝ) ≤ N := by exact_mod_cast hN
    linarith
  have hcell : ∀ k ∈ range N,
      (1 / (N : ℝ)) * ub (((k : ℝ) + 1) / N) ≤ Bint (((k : ℝ) + 1) / N) - Bint ((k : ℝ) / N) := by
    intro k _
    have h := cell_lo ((k : ℝ) / N) (((k : ℝ) + 1) / N)
      (by apply div_le_div_of_nonneg_right _ hNpos.le; linarith)
    have e : ((k : ℝ) + 1) / N - (k : ℝ) / N = 1 / N := by
      field_simp; ring
    rw [e] at h
    exact h
  have hsum := Finset.sum_le_sum hcell
  rw [← Finset.mul_sum] at hsum
  have htel : ∑ k ∈ range N, (Bint (((k : ℝ) + 1) / N) - Bint ((k : ℝ) / N)) = Bint 1 := by
    have := Finset.sum_range_sub (fun k : ℕ => Bint ((k : ℝ) / N)) N
    have e1 : ((N : ℝ) / N) = 1 := by field_simp
    simp only [Nat.cast_zero, zero_div, Bint_zero, e1, sub_zero] at this
    simpa [Nat.cast_add, Nat.cast_one] using this
  rw [htel] at hsum
  exact hsum

end

end Tail
end UCFormal
