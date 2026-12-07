module

public import Mathlib
public import UCFormal.Numerics
public import UCFormal.K2Series
import all Mathlib.Analysis.SpecialFunctions.BinaryEntropy

@[expose] public section

/-!
# Boundary zones of Lemma L1.4 (`F42 ≥ 0`)

Zones B1 (`y ≤ 1e-3`), B2 (`x ≤ 1e-4`, `1e-3 ≤ y ≤ 1 - 1e-3`), B3 (`y ≥ 1 - 1e-3`).
Everything is done with natural logarithms and `Real.binEntropy`; the only numerical input
is `Real.log_two_gt_d9` (and `log 2 > 0`).
-/

open Finset

namespace UCFormal

lemma hb_eq_F (x : ℝ) : hb x = Real.binEntropy x / Real.log 2 := by
  unfold hb Real.binEntropy
  rw [Real.log_inv, Real.log_inv]
  simp only [Real.logb]
  ring

lemma L_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)

lemma hb_nonneg_F {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) : 0 ≤ hb t := by
  rw [hb_eq_F]
  exact div_nonneg (Real.binEntropy_nonneg h0 h1) L_pos.le

lemma Hent_eq (p : ℝ) :
    Real.binEntropy p = -(p * Real.log p) - (1 - p) * Real.log (1 - p) := by
  unfold Real.binEntropy
  rw [Real.log_inv, Real.log_inv]
  ring

theorem F42_symm (x y : ℝ) : F42 x y = F42 y x := by
  unfold F42 K2
  have h1 : y + x - y * x = x + y - x * y := by ring
  rw [h1, max_comm y x]
  ring

/-- `h(q) ≥ 9 log 2 · q` for `0 < q ≤ 1/1000`. -/
lemma H_ge_small {q : ℝ} (hq0 : 0 < q) (hq : q ≤ 1 / 1000) :
    9 * Real.log 2 * q ≤ Real.binEntropy q := by
  have hq1 : q < 1 := by linarith
  have h1 : Real.log q ≤ -(9 * Real.log 2) := by
    have h := Real.log_le_log hq0 (show q ≤ 1 / 512 by linarith)
    have e : Real.log (1 / 512 : ℝ) = -(9 * Real.log 2) := by
      rw [one_div, Real.log_inv, show (512 : ℝ) = 2 ^ 9 by norm_num, Real.log_pow]
      push_cast; ring
    linarith
  have h2 : Real.log (1 - q) ≤ 0 := Real.log_nonpos (by linarith) (by linarith)
  rw [Hent_eq]
  nlinarith [mul_le_mul_of_nonneg_left h1 hq0.le,
    mul_nonneg (sub_nonneg.2 hq1.le) (neg_nonneg.2 h2)]

lemma H_mono {a r : ℝ} (ha : 0 ≤ a) (har : a ≤ r) (hr : r ≤ 1 / 2) :
    Real.binEntropy a ≤ Real.binEntropy r := by
  apply Real.binEntropy_strictMonoOn.monotoneOn
  · exact ⟨ha, by norm_num; linarith⟩
  · exact ⟨by linarith, by norm_num; linarith⟩
  · exact har

lemma H_ge_mid {a r : ℝ} (ha : 0 < a) (ha2 : a ≤ 1 / 2) (h1 : a ≤ r) (h2 : r ≤ 1 - a) :
    Real.binEntropy a ≤ Real.binEntropy r := by
  by_cases hr : r ≤ 1 / 2
  · exact H_mono ha.le h1 hr
  · have e : Real.binEntropy r = Real.binEntropy (1 - r) := (Real.binEntropy_one_sub r).symm
    rw [e]
    exact H_mono ha.le (by linarith) (by linarith)

/-- natural-log version of `K2`. -/
noncomputable def natK (x y : ℝ) : ℝ :=
  Real.binEntropy (x + y - x * y) - (1 - y) * Real.binEntropy x - (1 - x) * Real.binEntropy y

lemma LK2 (x y : ℝ) : Real.log 2 * K2 x y = natK x y := by
  have hL : Real.log 2 ≠ 0 := L_pos.ne'
  unfold K2 natK
  simp only [hb_eq_F]
  field_simp

lemma LF42 {x y : ℝ} (hxy : x ≤ y) :
    Real.log 2 * F42 x y = lam42 * natK x y
      + (1 - lam42) * Real.binEntropy (theta42 * y + (1 - theta42) * (x + y - x * y)) := by
  have hL : Real.log 2 ≠ 0 := L_pos.ne'
  have h := LK2 x y
  unfold F42
  rw [max_eq_right hxy, hb_eq_F, ← h]
  field_simp

lemma natK_eq {x y : ℝ} (hx : 0 < x) (hx1 : x < 1) (hy : 0 < y) (hy1 : y < 1) :
    natK x y = -((x + y - x * y) * Real.log (x + y - x * y)) + (1 - y) * (x * Real.log x)
      + (1 - x) * (y * Real.log y) := by
  have h1 : 1 - (x + y - x * y) = (1 - x) * (1 - y) := by ring
  have hl : Real.log ((1 - x) * (1 - y)) = Real.log (1 - x) + Real.log (1 - y) :=
    Real.log_mul (by linarith) (by linarith)
  unfold natK
  simp only [Hent_eq]
  rw [h1, hl]
  ring

/-- (A) `natK ≥ -(x+y) log 2`. -/
lemma natK_ge_A {x y : ℝ} (hx : 0 < x) (hx1 : x < 1) (hy : 0 < y) (hy1 : y < 1) :
    -((x + y) * Real.log 2) ≤ natK x y := by
  rw [natK_eq hx hx1 hy hy1]
  obtain ⟨s, hs⟩ : ∃ s, s = x + y - x * y := ⟨_, rfl⟩
  rw [← hs]
  have hxs : x < s := by rw [hs]; nlinarith
  have hys : y < s := by rw [hs]; nlinarith
  have hs1 : s < 1 := by rw [hs]; nlinarith
  have hs0 : 0 < s := by linarith
  have hσ : s < x + y := by rw [hs]; nlinarith [mul_pos hx hy]
  have hσ0 : 0 < x + y := by linarith
  have hA : Real.log x - Real.log s ≤ 0 := by
    have := Real.log_le_log hx hxs.le; linarith
  have hB : Real.log y - Real.log s ≤ 0 := by
    have := Real.log_le_log hy hys.le; linarith
  have hlogs : Real.log s ≤ Real.log (x + y) := Real.log_le_log hs0 hσ.le
  have hls : Real.log s ≤ 0 := Real.log_nonpos hs0.le hs1.le
  have e1 : -(s * Real.log s) + (1 - y) * (x * Real.log x) + (1 - x) * (y * Real.log y)
      = (1 - y) * x * (Real.log x - Real.log s) + (1 - x) * y * (Real.log y - Real.log s)
        + (x * y) * (-Real.log s) := by
    rw [hs]; ring
  have t1 : x * (Real.log x - Real.log s) ≤ (1 - y) * x * (Real.log x - Real.log s) := by
    nlinarith [mul_nonneg (mul_nonneg hy.le hx.le) (neg_nonneg.2 hA)]
  have t2 : y * (Real.log y - Real.log s) ≤ (1 - x) * y * (Real.log y - Real.log s) := by
    nlinarith [mul_nonneg (mul_nonneg hx.le hy.le) (neg_nonneg.2 hB)]
  have t3 : 0 ≤ (x * y) * (-Real.log s) := mul_nonneg (mul_pos hx hy).le (neg_nonneg.2 hls)
  have t4 : x * (Real.log x - Real.log (x + y)) + y * (Real.log y - Real.log (x + y))
      ≤ x * (Real.log x - Real.log s) + y * (Real.log y - Real.log s) := by
    nlinarith [mul_nonneg hσ0.le (sub_nonneg.2 hlogs)]
  have t5 : -((x + y) * Real.log 2)
      ≤ x * (Real.log x - Real.log (x + y)) + y * (Real.log y - Real.log (x + y)) := by
    have hp := Real.binEntropy_le_log_two (p := x / (x + y))
    rw [Hent_eq] at hp
    have h1 : 1 - x / (x + y) = y / (x + y) := by field_simp; ring
    rw [h1, Real.log_div hx.ne' hσ0.ne', Real.log_div hy.ne' hσ0.ne'] at hp
    have h2 := mul_le_mul_of_nonneg_left hp hσ0.le
    have e : (x + y) * (-(x / (x + y) * (Real.log x - Real.log (x + y)))
        - y / (x + y) * (Real.log y - Real.log (x + y)))
        = -(x * (Real.log x - Real.log (x + y)) + y * (Real.log y - Real.log (x + y))) := by
      field_simp
      ring
    linarith
  rw [e1]
  linarith

/-- (B) `natK ≥ (1-y) x log x`  and  `x log x ≥ -(1-x)`. -/
lemma natK_ge_B {x y : ℝ} (hx : 0 < x) (hx1 : x < 1) (hy : 0 < y) (hy1 : y < 1) :
    (1 - y) * (x * Real.log x) ≤ natK x y := by
  have hS := K2_hasSum hx.le hx1.le hy.le hy1.le
  rw [neg_mul, LK2] at hS
  have hu0 : 0 < 1 - x := by linarith
  have hu1 : 1 - x < 1 := by linarith
  have hU := hasSum_pow_div_mul hu0.le hu1
  have hone := hasSum_inv_mul_succ
  have hT := ((hone.mul_left (1 - x)).sub hU).mul_left (1 - y)
  have hle := hasSum_le (f := fun m : ℕ => (((1 - x) - (1 - x) ^ (m + 2)) * ((1 - y) - (1 - y) ^ (m + 2)))
        / (((m : ℝ) + 2) * ((m : ℝ) + 1))) (g := fun m : ℕ => (1 - y) * ((1 - x) * (1 / (((m : ℝ) + 2) * ((m : ℝ) + 1)))
          - (1 - x) ^ (m + 2) / (((m : ℝ) + 2) * ((m : ℝ) + 1)))) ?_ hS hT
  · have e : 1 - (1 - x) = x := by ring
    rw [e] at hle
    nlinarith
  · intro m
    have hD : 0 < ((m : ℝ) + 2) * ((m : ℝ) + 1) := by positivity
    have hum : (1 - x) ^ (m + 2) ≤ 1 - x := pow_le_of_le_one hu0.le hu1.le (by omega)
    have hvm : 0 ≤ (1 - y) ^ (m + 2) := pow_nonneg (by linarith) _
    have e : (1 - y) * ((1 - x) * (1 / (((m : ℝ) + 2) * ((m : ℝ) + 1)))
          - (1 - x) ^ (m + 2) / (((m : ℝ) + 2) * ((m : ℝ) + 1)))
        = ((1 - y) * ((1 - x) - (1 - x) ^ (m + 2))) / (((m : ℝ) + 2) * ((m : ℝ) + 1)) := by
      field_simp
    simp only [e]
    apply div_le_div_of_nonneg_right _ hD.le
    nlinarith [mul_nonneg (sub_nonneg.2 hum) hvm]

lemma xlogx_ge {x : ℝ} (hx : 0 < x) : -(1 - x) ≤ x * Real.log x := by
  have h := Real.one_sub_inv_le_log_of_pos hx
  have := mul_le_mul_of_nonneg_left h hx.le
  have e : x * (1 - x⁻¹) = x - 1 := by field_simp
  linarith

lemma natK_ge_B' {x y : ℝ} (hx : 0 < x) (hx1 : x < 1) (hy : 0 < y) (hy1 : y < 1) :
    -((1 - y) * (1 - x)) ≤ natK x y := by
  have h1 := natK_ge_B hx hx1 hy hy1
  have h2 := xlogx_ge hx
  have := mul_le_mul_of_nonneg_left h2 (show 0 ≤ 1 - y by linarith)
  linarith

/-- `-(1/10000)·14·log 2 ≤ x log x` for `0 < x ≤ 1/10000`. -/
lemma xlogx_ge_small {x : ℝ} (hx : 0 < x) (hxc : x ≤ 1 / 10000) :
    -(1 / 10000 * 14 * Real.log 2) ≤ x * Real.log x := by
  have hL := Real.log_two_gt_d9
  have h1 := Real.log_le_sub_one_of_pos (show 0 < (1 / 10000 : ℝ) / x by positivity)
  have h2 : Real.log ((1 / 10000 : ℝ) / x) = Real.log (1 / 10000) - Real.log x :=
    Real.log_div (by norm_num) hx.ne'
  have h3 : Real.log (1 / 10000 : ℝ) ≥ -(14 * Real.log 2) := by
    rw [one_div, Real.log_inv]
    have h := Real.log_le_log (show (0 : ℝ) < 10000 by norm_num) (show (10000 : ℝ) ≤ 2 ^ 14 by norm_num)
    rw [Real.log_pow] at h
    push_cast at h
    linarith
  rw [h2] at h1
  have h4 : x * (Real.log (1 / 10000) - Real.log x) ≤ x * ((1 / 10000) / x - 1) :=
    mul_le_mul_of_nonneg_left h1 hx.le
  have h5 : x * ((1 / 10000 : ℝ) / x - 1) = 1 / 10000 - x := by field_simp
  have h6 := mul_le_mul_of_nonneg_left h3 hx.le
  nlinarith

lemma lam_eq : lam42 = 500000000 / 617114741 := rfl
lemma theta_eq : theta42 = 5302282237 / 50000000000 := rfl

lemma nonneg_of_L_mul {z : ℝ} (h : 0 ≤ Real.log 2 * z) : 0 ≤ z :=
  (mul_nonneg_iff_of_pos_left L_pos).1 h

/-- Zone B1 -/
lemma zone1 {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) (hy : y ≤ 1 / 1000) : 0 ≤ F42 x y := by
  have hL := L_pos
  have hy0 : 0 < y := lt_of_lt_of_le hx hxy
  have hy1 : y < 1 := by linarith
  have hx1 : x < 1 := by linarith
  have hA := natK_ge_A hx hx1 hy0 hy1
  have hs1 : y ≤ x + y - x * y := by nlinarith
  have hs2 : x + y - x * y ≤ x + y := by nlinarith [mul_pos hx hy0]
  have hr1 : y ≤ theta42 * y + (1 - theta42) * (x + y - x * y) := by
    rw [theta_eq]; nlinarith
  have hr2 : theta42 * y + (1 - theta42) * (x + y - x * y) ≤ 1 / 2 := by
    rw [theta_eq]; nlinarith
  have hHr := H_mono hy0.le hr1 hr2
  have hHy := H_ge_small hy0 hy
  have h3 : (x + y) * Real.log 2 ≤ 2 * y * Real.log 2 := by nlinarith
  have h4 : 0 < y * Real.log 2 := mul_pos hy0 hL
  apply nonneg_of_L_mul
  rw [LF42 hxy, lam_eq]
  nlinarith

/-- Zone B3 -/
lemma zone3 {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) (hy1 : y < 1) (hy : 1 - 1 / 1000 ≤ y) :
    0 ≤ F42 x y := by
  have hL := L_pos
  have hL2 := Real.log_two_gt_d9
  have hy0 : 0 < y := lt_of_lt_of_le hx hxy
  have hx1 : x < 1 := by linarith
  have hB := natK_ge_B' hx hx1 hy0 hy1
  have hw : 0 < (1 - y) * (1 - x) := mul_pos (by linarith) (by linarith)
  obtain ⟨q, hq⟩ : ∃ q, q = 1 - (theta42 * y + (1 - theta42) * (x + y - x * y)) := ⟨_, rfl⟩
  have hq1 : (1 - theta42) * ((1 - y) * (1 - x)) ≤ q := by
    rw [hq, theta_eq]; nlinarith
  have hq0 : 0 < q := by
    have : 0 < (1 - theta42) * ((1 - y) * (1 - x)) := by rw [theta_eq]; positivity
    linarith
  have hq2 : q ≤ 1 / 1000 := by
    rw [hq, theta_eq]; nlinarith
  have hHq := H_ge_small hq0 hq2
  have hr : theta42 * y + (1 - theta42) * (x + y - x * y) = 1 - q := by rw [hq]; ring
  have h5 : 9 * Real.log 2 * ((1 - theta42) * ((1 - y) * (1 - x))) ≤ 9 * Real.log 2 * q :=
    mul_le_mul_of_nonneg_left hq1 (by positivity)
  have hLw : 0.6931471803 * ((1 - y) * (1 - x)) ≤ Real.log 2 * ((1 - y) * (1 - x)) := by
    nlinarith
  apply nonneg_of_L_mul
  rw [LF42 hxy, lam_eq, hr, Real.binEntropy_one_sub]
  rw [theta_eq] at h5
  nlinarith

/-- Zone B2 -/
lemma zone2 {x y : ℝ} (hx : 0 < x) (hx' : x ≤ 1 / 10000) (hxy : x ≤ y) (hy1 : 1 / 1000 ≤ y)
    (hy2 : y ≤ 1 - 1 / 1000) : 0 ≤ F42 x y := by
  have hL := L_pos
  have hL2 := Real.log_two_gt_d9
  have hy0 : 0 < y := lt_of_lt_of_le hx hxy
  have hx1 : x < 1 := by linarith
  have hyl : y < 1 := by linarith
  have hB := natK_ge_B hx hx1 hy0 hyl
  have hxl := xlogx_ge_small hx hx'
  have hlog0 : Real.log x ≤ 0 := Real.log_nonpos hx.le hx1.le
  have hxlx : x * Real.log x ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hx.le hlog0
  have hK : -(1 / 10000 * 14 * Real.log 2) ≤ natK x y := by
    nlinarith [mul_nonneg hy0.le (neg_nonneg.2 hxlx)]
  have ha : (0 : ℝ) < 9999 / 10 ^ 7 := by norm_num
  have hs1 : y ≤ x + y - x * y := by nlinarith
  have hr1 : 9999 / 10 ^ 7 ≤ theta42 * y + (1 - theta42) * (x + y - x * y) := by
    rw [theta_eq]; nlinarith
  have hr2 : theta42 * y + (1 - theta42) * (x + y - x * y) ≤ 1 - 9999 / 10 ^ 7 := by
    rw [theta_eq]
    nlinarith [mul_nonneg (show 0 ≤ (1 - x) - 9999 / 10000 by linarith) (show 0 ≤ (1 - y) - 1 / 1000 by linarith)]
  have hHr := H_ge_mid ha (by norm_num) hr1 hr2
  have hHa := H_ge_small ha (by norm_num)
  apply nonneg_of_L_mul
  rw [LF42 hxy, lam_eq]
  nlinarith

theorem F42_bdry (x y : ℝ) (hx : 0 ≤ x) (hxy : x ≤ y) (hy : y ≤ 1)
    (hz : x ≤ 1 / 10000 ∨ 1 - 1 / 10000 ≤ y) : 0 ≤ F42 x y := by
  have hy0 : 0 ≤ y := le_trans hx hxy
  have hb0 : hb 0 = 0 := by simp [hb]
  have hb1 : hb 1 = 0 := by simp [hb]
  by_cases h0 : x = 0 ∨ y = 1
  · have hK : K2 x y = 0 := by
      rcases h0 with rfl | rfl
      · simp [K2, hb0]
      · simp [K2, hb0, hb1]
    have hlam : 0 < 1 - lam42 := by rw [lam_eq]; norm_num
    unfold F42
    rw [hK, max_eq_right hxy]
    have hh : 0 ≤ hb (theta42 * y + (1 - theta42) * (x + y - x * y)) := by
      apply hb_nonneg_F
      · rw [theta_eq]; nlinarith
      · rw [theta_eq]; nlinarith
    nlinarith
  · push_neg at h0
    have hxp : 0 < x := lt_of_le_of_ne hx (Ne.symm h0.1)
    have hy1 : y < 1 := lt_of_le_of_ne hy h0.2
    by_cases hA : 1 - 1 / 1000 ≤ y
    · exact zone3 hxp hxy hy1 hA
    · push_neg at hA
      have hx' : x ≤ 1 / 10000 := by
        rcases hz with h | h
        · exact h
        · linarith
      by_cases hB : y ≤ 1 / 1000
      · exact zone1 hxp hxy hB
      · push_neg at hB
        exact zone2 hxp hx' hxy hB.le hA.le

end UCFormal
