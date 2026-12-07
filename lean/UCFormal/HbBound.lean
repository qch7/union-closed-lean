module

public import Mathlib
public import Mathlib.Analysis.Complex.ExponentialBounds
import all Mathlib.Analysis.SpecialFunctions.BinaryEntropy

@[expose] public section

/-!
# The numerical fact `h(19159/50000) < H_max = 480129/500000` (bits)

The margin is only `≈ 9.7e-7` bits, so we use the atanh series
`log((1+x)/(1-x)) = 2 Σ x^(2k+1)/(2k+1)` with an explicit geometric tail bound.  No `sorry`.
-/

open Finset

namespace UCFormal

lemma log_ratio_le {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x < 1) (K : ℕ) :
    Real.log (1 + x) - Real.log (1 - x)
      ≤ (∑ k ∈ Finset.range K, 2 * (1 / (2 * (k : ℝ) + 1)) * x ^ (2 * k + 1))
        + 2 / (2 * (K : ℝ) + 1) * x ^ (2 * K + 1) * (1 - x ^ 2)⁻¹ := by
  have h := Real.hasSum_log_sub_log_of_abs_lt_one (x := x) (by rw [abs_of_nonneg hx0]; exact hx1)
  have ht := (hasSum_nat_add_iff' K).mpr h
  have hx2 : x ^ 2 < 1 := by nlinarith
  have hg : HasSum (fun n : ℕ => (2 / (2 * (K : ℝ) + 1) * x ^ (2 * K + 1)) * (x ^ 2) ^ n)
      ((2 / (2 * (K : ℝ) + 1) * x ^ (2 * K + 1)) * (1 - x ^ 2)⁻¹) :=
    (hasSum_geometric_of_lt_one (by positivity) hx2).mul_left _
  have hle := hasSum_le (fun n => ?_) ht hg
  · linarith
  · have hK : (0 : ℝ) < 2 * (K : ℝ) + 1 := by positivity
    have h1 : (1 : ℝ) / (2 * ((n + K : ℕ) : ℝ) + 1) ≤ 1 / (2 * (K : ℝ) + 1) := by
      apply one_div_le_one_div_of_le hK
      push_cast; linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    have h2 : x ^ (2 * (n + K) + 1) = x ^ (2 * K + 1) * (x ^ 2) ^ n := by
      rw [← pow_mul, ← pow_add]; congr 1; ring
    have hxp : 0 ≤ x ^ (2 * (n + K) + 1) := by positivity
    calc 2 * (1 / (2 * ((n + K : ℕ) : ℝ) + 1)) * x ^ (2 * (n + K) + 1)
        ≤ 2 * (1 / (2 * (K : ℝ) + 1)) * x ^ (2 * (n + K) + 1) := by
          apply mul_le_mul_of_nonneg_right _ hxp
          linarith
      _ = (2 / (2 * (K : ℝ) + 1) * x ^ (2 * K + 1)) * (x ^ 2) ^ n := by
          rw [h2]; ring

/-- `log (1/p)` via the atanh series, for `0 < p < 1`: `x = (1-p)/(1+p)`. -/
lemma log_inv_eq {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) :
    Real.log p⁻¹ = Real.log (1 + (1 - p) / (1 + p)) - Real.log (1 - (1 - p) / (1 + p)) := by
  have hp' : p ≠ 0 := hp0.ne'
  have hp1' : 1 + p ≠ 0 := by linarith
  have h3 : 1 - (1 - p) / (1 + p) = 2 * p / (1 + p) := by field_simp; ring
  have h4 : 1 + (1 - p) / (1 + p) = 2 / (1 + p) := by field_simp; ring
  have hpos : 0 < 1 + p := by linarith
  rw [← Real.log_div (by rw [h4]; positivity) (by rw [h3]; positivity), h3, h4]
  congr 1
  field_simp

theorem binEntropy_lim_lt :
    Real.binEntropy (19159 / 50000) < (480129 / 500000) * Real.log 2 := by
  have hp : Real.binEntropy (19159 / 50000)
      = (19159 / 50000 : ℝ) * Real.log (19159 / 50000 : ℝ)⁻¹
        + (30841 / 50000 : ℝ) * Real.log (30841 / 50000 : ℝ)⁻¹ := by
    unfold Real.binEntropy
    norm_num
  have h1 := log_inv_eq (p := 19159 / 50000) (by norm_num) (by norm_num)
  have h2 := log_inv_eq (p := 30841 / 50000) (by norm_num) (by norm_num)
  have e1 := log_ratio_le (x := (1 - (19159 / 50000 : ℝ)) / (1 + 19159 / 50000)) (by norm_num) (by norm_num) 10
  have e2 := log_ratio_le (x := (1 - (30841 / 50000 : ℝ)) / (1 + 30841 / 50000)) (by norm_num) (by norm_num) 7
  rw [← h1] at e1
  rw [← h2] at e2
  have hl2 := Real.log_two_gt_d9
  rw [hp]
  simp only [Finset.sum_range_succ, Finset.sum_range_zero] at e1 e2
  norm_num at e1 e2 hl2 ⊢
  nlinarith [e1, e2, hl2]

end UCFormal
