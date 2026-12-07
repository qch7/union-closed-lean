module

public import Mathlib
public import UCFormal.HbBound

@[expose] public section

/-!
# Rigorous rational bounds for `Real.log q`, `0 < q < 1`

`log_between q K`: with `x = (1-q)/(1+q)`, `S = Σ_{k<K} x^(2k+1)/(2k+1)`,
   `-2 (S + x^(2K+1)/((2K+1)(1-x²))) ≤ log q ≤ -2 S`.
Individual numerical instances are produced by `norm_num [Finset.sum_range_succ]` (see `TailNum.lean`).  No `sorry`.
-/

open Finset

namespace UCFormal

lemma log_between {q : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (K : ℕ) :
    -2 * (∑ k ∈ Finset.range K, (1 / (2 * (k : ℝ) + 1)) * ((1 - q) / (1 + q)) ^ (2 * k + 1)
        + 1 / (2 * (K : ℝ) + 1) * ((1 - q) / (1 + q)) ^ (2 * K + 1) * (1 - ((1 - q) / (1 + q)) ^ 2)⁻¹)
      ≤ Real.log q ∧
    Real.log q ≤ -2 * ∑ k ∈ Finset.range K, (1 / (2 * (k : ℝ) + 1)) * ((1 - q) / (1 + q)) ^ (2 * k + 1) := by
  set x := (1 - q) / (1 + q) with hx
  have hx0 : 0 ≤ x := div_nonneg (by linarith) (by linarith)
  have hx1 : x < 1 := by rw [hx, div_lt_one (by linarith)]; linarith
  have hlog : Real.log q⁻¹ = Real.log (1 + x) - Real.log (1 - x) := log_inv_eq hq0 hq1
  have hlq : Real.log q = -(Real.log (1 + x) - Real.log (1 - x)) := by
    rw [← hlog, Real.log_inv, neg_neg]
  have hup := log_ratio_le hx0 hx1 K
  have hs := Real.hasSum_log_sub_log_of_abs_lt_one (x := x) (by rw [abs_of_nonneg hx0]; exact hx1)
  have hpart : ∑ k ∈ Finset.range K, 2 * (1 / (2 * (k : ℝ) + 1)) * x ^ (2 * k + 1)
      ≤ Real.log (1 + x) - Real.log (1 - x) :=
    sum_le_hasSum (Finset.range K) (fun n _ => by positivity) hs
  have e : ∑ k ∈ Finset.range K, 2 * (1 / (2 * (k : ℝ) + 1)) * x ^ (2 * k + 1)
      = 2 * ∑ k ∈ Finset.range K, (1 / (2 * (k : ℝ) + 1)) * x ^ (2 * k + 1) := by
    rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro k _; ring
  rw [e] at hpart hup
  rw [hlq]
  constructor
  · have : 2 / (2 * (K : ℝ) + 1) * x ^ (2 * K + 1) * (1 - x ^ 2)⁻¹
        = 2 * (1 / (2 * (K : ℝ) + 1) * x ^ (2 * K + 1) * (1 - x ^ 2)⁻¹) := by ring
    rw [this] at hup
    linarith
  · linarith

end UCFormal
