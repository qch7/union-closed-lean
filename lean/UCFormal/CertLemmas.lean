module

public import Mathlib
public import UCFormal.Dual

@[expose] public section

/-!
# Turning an integer-power inequality into `c ≤ c_N(m,k)` (Blueprint 4.4)

For a rational `c`, the condition `c ≤ 1 - (1 - k/N)^(N/m)` follows from the purely rational statement
`(1 - k/N)^N ≤ (1 - c)^m`.  This is what makes the 1299 finite-N certificates checkable by `norm_num`.
-/

namespace UCFormal

lemma c_le_cN {N m k : ℕ} {c : ℝ} (hN : 0 < N) (hm : 1 ≤ m) (hk : k ≤ N) (hc : c ≤ 1)
    (hpow : (1 - (k : ℝ) / N) ^ N ≤ (1 - c) ^ m) : c ≤ cN N m k := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have ha0 : 0 ≤ 1 - (k : ℝ) / N := by
    have : (k : ℝ) ≤ N := by exact_mod_cast hk
    rw [sub_nonneg, div_le_one hNr]; exact this
  have hc0 : 0 ≤ 1 - c := by linarith
  have hm0 : m ≠ 0 := by omega
  unfold cN
  have key : (1 - (k : ℝ) / N) ^ ((N : ℝ) / m) ≤ 1 - c := by
    have e1 : (1 - (k : ℝ) / N) ^ ((N : ℝ) / m)
        = ((1 - (k : ℝ) / N) ^ N) ^ ((m : ℝ)⁻¹) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul ha0]
      congr 1
    rw [e1]
    calc ((1 - (k : ℝ) / N) ^ N) ^ ((m : ℝ)⁻¹) ≤ ((1 - c) ^ m) ^ ((m : ℝ)⁻¹) :=
          Real.rpow_le_rpow (pow_nonneg ha0 N) hpow (by positivity)
      _ = 1 - c := Real.pow_rpow_inv_natCast hc0 hm0
  linarith

end UCFormal
