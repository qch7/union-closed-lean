module

public import Mathlib
public import UCFormal.Numerics

@[expose] public section

open Filter Topology

namespace UCFormal

/-- Telescoping: `∑_{m≥0} 1/((m+2)(m+1)) = 1`. -/
theorem hasSum_inv_mul_succ :
    HasSum (fun m : ℕ => 1 / (((m : ℝ) + 2) * ((m : ℝ) + 1))) 1 := by
  have hnn : ∀ m : ℕ, 0 ≤ 1 / (((m : ℝ) + 2) * ((m : ℝ) + 1)) := by
    intro m; positivity
  rw [hasSum_iff_tendsto_nat_of_nonneg hnn]
  have hpart : ∀ n : ℕ, ∑ i ∈ Finset.range n, 1 / (((i : ℝ) + 2) * ((i : ℝ) + 1))
      = 1 - 1 / ((n : ℝ) + 1) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, ih]
      push_cast
      field_simp
      ring
  simp_rw [hpart]
  have := (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_sub 1
  simpa using this

/-- For `w ∈ [0,1)`: `∑_{m≥0} w^(m+2)/((m+2)(m+1)) = w + (1-w) log (1-w)`. -/
theorem hasSum_pow_div_mul {w : ℝ} (hw0 : 0 ≤ w) (hw1 : w < 1) :
    HasSum (fun m : ℕ => w ^ (m + 2) / (((m : ℝ) + 2) * ((m : ℝ) + 1)))
      (w + (1 - w) * Real.log (1 - w)) := by
  have habs : |w| < 1 := by rw [abs_of_nonneg hw0]; exact hw1
  have hS := Real.hasSum_pow_div_log_of_abs_lt_one habs
  have h1 := (hasSum_nat_add_iff' 1).mpr hS
  have h2 := (hS.mul_left w).sub h1
  convert h2 using 1
  · funext m
    push_cast
    field_simp
    ring
  · simp
    ring

theorem K2_hasSum {x y : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (hy0 : 0 ≤ y) (hy1 : y ≤ 1) :
    HasSum (fun m : ℕ => (((1 - x) - (1 - x) ^ (m + 2)) * ((1 - y) - (1 - y) ^ (m + 2)))
        / (((m : ℝ) + 2) * ((m : ℝ) + 1))) (-(Real.log 2) * K2 x y) := by
  have hb0 : hb 0 = 0 := by simp [hb]
  have hb1 : hb 1 = 0 := by simp [hb]
  -- boundary cases
  by_cases hxa : x = 0
  · subst hxa
    have : K2 0 y = 0 := by simp [K2, hb0]
    rw [this]
    simp
  by_cases hxb : x = 1
  · subst hxb
    have : K2 1 y = 0 := by simp [K2, hb0, hb1]
    rw [this]
    simp
  by_cases hya : y = 0
  · subst hya
    have : K2 x 0 = 0 := by simp [K2, hb0]
    rw [this]
    simp
  by_cases hyb : y = 1
  · subst hyb
    have : K2 x 1 = 0 := by simp [K2, hb0, hb1]
    rw [this]
    simp
  -- interior
  have hxl : 0 < x := lt_of_le_of_ne hx0 (Ne.symm hxa)
  have hxu : x < 1 := lt_of_le_of_ne hx1 hxb
  have hyl : 0 < y := lt_of_le_of_ne hy0 (Ne.symm hya)
  have hyu : y < 1 := lt_of_le_of_ne hy1 hyb
  set u : ℝ := 1 - x with hu
  set v : ℝ := 1 - y with hv
  have hu0 : 0 < u := by rw [hu]; linarith
  have hu1 : u < 1 := by rw [hu]; linarith
  have hv0 : 0 < v := by rw [hv]; linarith
  have hv1 : v < 1 := by rw [hv]; linarith
  have huv0 : 0 < u * v := mul_pos hu0 hv0
  have huv1 : u * v < 1 := by nlinarith
  have hA := hasSum_pow_div_mul huv0.le huv1
  have hU := hasSum_pow_div_mul hu0.le hu1
  have hV := hasSum_pow_div_mul hv0.le hv1
  have hone := hasSum_inv_mul_succ
  have hT := (((hone.mul_left (u * v)).sub (hU.mul_left v)).sub (hV.mul_left u)).add hA
  have hfun : (fun m : ℕ => (u - u ^ (m + 2)) * (v - v ^ (m + 2)) / (((m : ℝ) + 2) * ((m : ℝ) + 1)))
      = fun m : ℕ => u * v * (1 / (((m : ℝ) + 2) * ((m : ℝ) + 1)))
          - v * (u ^ (m + 2) / (((m : ℝ) + 2) * ((m : ℝ) + 1)))
          - u * (v ^ (m + 2) / (((m : ℝ) + 2) * ((m : ℝ) + 1)))
          + (u * v) ^ (m + 2) / (((m : ℝ) + 2) * ((m : ℝ) + 1)) := by
    funext m
    rw [mul_pow]
    field_simp
    ring
  rw [hfun]
  convert hT using 1
  -- identify the value
  have hxy : x + y - x * y = 1 - u * v := by rw [hu, hv]; ring
  have hlog2 : Real.log 2 ≠ 0 := by positivity
  have hxy2 : 1 - (x + y - x * y) = u * v := by rw [hu, hv]; ring
  have hxu' : x = 1 - u := by rw [hu]; ring
  have hyv' : y = 1 - v := by rw [hv]; ring
  have hmul : Real.log (u * v) = Real.log u + Real.log v := Real.log_mul hu0.ne' hv0.ne'
  simp only [K2, hb, Real.logb]
  rw [hxy2, hxy, ← hu, ← hv, hmul]
  rw [hxu', hyv']
  field_simp
  ring

end UCFormal
