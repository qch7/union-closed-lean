module

public import Mathlib
public import UCFormal.F42Comp
public import UCFormal.F42Bdry
public import UCFormal.HbBound

@[expose] public section

/-!
# Soundness of the kernel interval checker `F42Comp` (part 1: arithmetic and logarithms)

`Mem X v` : the fixed-point interval `X` (units `2^-80`) contains the real `v`.
-/

open Finset

namespace UCFormal.FC

/-- `2^80` (written as a literal: `norm_num` on `0 < 2^80` hits the recursion limit) -/
noncomputable def O : ℝ := 1208925819614629174706176

lemma O_pos : 0 < O := by unfold O; norm_num

lemma one_cast : ((one : ℤ) : ℝ) = O := by unfold one O; norm_num

lemma oneN_cast : ((oneN : ℕ) : ℝ) = O := by unfold oneN O; norm_num

def Mem (X : I) (v : ℝ) : Prop := ((X.1 : ℤ) : ℝ) ≤ v * O ∧ v * O ≤ ((X.2 : ℤ) : ℝ)

lemma Mem.congr {X : I} {v w : ℝ} (h : Mem X v) (e : v = w) : Mem X w := e ▸ h

lemma mem_add {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) : Mem (add X Y) (x + y) := by
  obtain ⟨h1, h2⟩ := hx; obtain ⟨h3, h4⟩ := hy
  simp only [Mem, add]; push_cast
  constructor <;> nlinarith

lemma mem_sub {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) : Mem (sub X Y) (x - y) := by
  obtain ⟨h1, h2⟩ := hx; obtain ⟨h3, h4⟩ := hy
  simp only [Mem, sub]; push_cast
  constructor <;> nlinarith

lemma mem_neg {X : I} {x : ℝ} (hx : Mem X x) : Mem (neg X) (-x) := by
  obtain ⟨h1, h2⟩ := hx
  simp only [Mem, neg]; push_cast
  constructor <;> nlinarith

lemma mem_oneI : Mem oneI 1 := by
  simp only [Mem, oneI, one_cast]; simp

lemma imin_eq (a b : ℤ) : imin a b = min a b := by
  unfold imin; rw [Int.min_def]

lemma imax_eq (a b : ℤ) : imax a b = max a b := by
  unfold imax; rw [Int.max_def]

lemma corner_lo {a1 a2 b1 b2 a b : ℝ} (ha1 : a1 ≤ a) (ha2 : a ≤ a2) (hb1 : b1 ≤ b) (hb2 : b ≤ b2) :
    min (min (a1 * b1) (a1 * b2)) (min (a2 * b1) (a2 * b2)) ≤ a * b := by
  have h1 : min (a1 * b) (a2 * b) ≤ a * b := by
    rcases le_total 0 b with hb | hb
    · exact (min_le_left _ _).trans (by nlinarith)
    · exact (min_le_right _ _).trans (by nlinarith)
  have h2 : min (a1 * b1) (a1 * b2) ≤ a1 * b := by
    rcases le_total 0 a1 with h | h
    · exact (min_le_left _ _).trans (by nlinarith)
    · exact (min_le_right _ _).trans (by nlinarith)
  have h3 : min (a2 * b1) (a2 * b2) ≤ a2 * b := by
    rcases le_total 0 a2 with h | h
    · exact (min_le_left _ _).trans (by nlinarith)
    · exact (min_le_right _ _).trans (by nlinarith)
  exact (min_le_min h2 h3).trans h1

lemma corner_hi {a1 a2 b1 b2 a b : ℝ} (ha1 : a1 ≤ a) (ha2 : a ≤ a2) (hb1 : b1 ≤ b) (hb2 : b ≤ b2) :
    a * b ≤ max (max (a1 * b1) (a1 * b2)) (max (a2 * b1) (a2 * b2)) := by
  have h1 : a * b ≤ max (a1 * b) (a2 * b) := by
    rcases le_total 0 b with hb | hb
    · exact (by nlinarith : a * b ≤ a2 * b).trans (le_max_right _ _)
    · exact (by nlinarith : a * b ≤ a1 * b).trans (le_max_left _ _)
  have h2 : a1 * b ≤ max (a1 * b1) (a1 * b2) := by
    rcases le_total 0 a1 with h | h
    · exact (by nlinarith : a1 * b ≤ a1 * b2).trans (le_max_right _ _)
    · exact (by nlinarith : a1 * b ≤ a1 * b1).trans (le_max_left _ _)
  have h3 : a2 * b ≤ max (a2 * b1) (a2 * b2) := by
    rcases le_total 0 a2 with h | h
    · exact (by nlinarith : a2 * b ≤ a2 * b2).trans (le_max_right _ _)
    · exact (by nlinarith : a2 * b ≤ a2 * b1).trans (le_max_left _ _)
  exact h1.trans (max_le_max h2 h3)

lemma one_ne : (one : ℤ) ≠ 0 := by unfold one; norm_num

lemma ediv_le (a : ℤ) : (((a / one : ℤ)) : ℝ) * O ≤ (a : ℝ) := by
  have h := Int.ediv_mul_le a one_ne
  have h' : (((a / one) * one : ℤ) : ℝ) ≤ (a : ℝ) := by exact_mod_cast h
  rw [Int.cast_mul, one_cast] at h'; exact h'

lemma cdiv_ge (a : ℤ) : (a : ℝ) ≤ ((cdiv a one : ℤ) : ℝ) * O := by
  have h := Int.ediv_mul_le (-a) one_ne
  have h' : ((((-a) / one) * one : ℤ) : ℝ) ≤ ((-a : ℤ) : ℝ) := by exact_mod_cast h
  rw [Int.cast_mul, one_cast, Int.cast_neg] at h'
  unfold cdiv; rw [Int.cast_neg]; linarith

lemma mem_mul {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) : Mem (mul X Y) (x * y) := by
  obtain ⟨h1, h2⟩ := hx; obtain ⟨h3, h4⟩ := hy
  have hO := O_pos
  have lo := corner_lo h1 h2 h3 h4
  have hi := corner_hi h1 h2 h3 h4
  have e : x * O * (y * O) = (x * y * O) * O := by ring
  rw [e] at lo hi
  simp only [Mem, mul, imin_eq, imax_eq]
  constructor
  · have := ediv_le (min (min (X.1 * Y.1) (X.1 * Y.2)) (min (X.2 * Y.1) (X.2 * Y.2)))
    push_cast at this
    exact le_of_mul_le_mul_right (this.trans lo) hO
  · have := cdiv_ge (max (max (X.1 * Y.1) (X.1 * Y.2)) (max (X.2 * Y.1) (X.2 * Y.2)))
    push_cast at this
    exact le_of_mul_le_mul_right (hi.trans this) hO

/-! ## Logarithms -/

/-- the atanh series terms -/
noncomputable def tm (z : ℝ) (k : ℕ) : ℝ := 2 * (1 / (2 * (k : ℝ) + 1)) * z ^ (2 * k + 1)

lemma floorN_le (a b : ℕ) : ((a / b : ℕ) : ℝ) ≤ (a : ℝ) / b := Nat.cast_div_le

lemma cdivN_eq (a b : ℕ) : cdivN a b = (a + b - 1) / b := rfl

lemma cdivN_ge (a b : ℕ) (hb : 0 < b) : (a : ℝ) / b ≤ ((cdivN a b : ℕ) : ℝ) := by
  have hb' : (0 : ℝ) < b := by exact_mod_cast hb
  rw [div_le_iff₀ hb', cdivN_eq]
  have h := Nat.lt_div_mul_add (a := a + b - 1) hb
  have h2 : a ≤ (a + b - 1) / b * b := by omega
  have h3 : ((a : ℕ) : ℝ) ≤ (((a + b - 1) / b * b : ℕ) : ℝ) := by exact_mod_cast h2
  rw [Nat.cast_mul] at h3; exact h3

lemma term_eq (A B : ℕ) (hB : 0 < B) (j : ℕ) :
    ((oneN * (2 * A ^ (2 * j + 1)) : ℕ) : ℝ) / ((B ^ (2 * j + 1) * (2 * j + 1) : ℕ) : ℝ)
      = O * tm ((A : ℝ) / B) j := by
  have hB' : (B : ℝ) ≠ 0 := by exact_mod_cast hB.ne'
  have h2 : (2 * (j : ℝ) + 1) ≠ 0 := by positivity
  unfold tm; rw [Nat.cast_mul, Nat.cast_mul, oneN_cast]; push_cast; rw [div_pow]; field_simp

lemma lnLoop_succ (n j num den A2 B2 lo hi : ℕ) :
    lnLoop (n + 1) j num den A2 B2 lo hi =
      lnLoop n (j + 1) (A2 * num) (B2 * den) A2 B2
        (lo + oneN * (2 * num) / (den * (2 * j + 1)))
        (hi + cdivN (oneN * (2 * num)) (den * (2 * j + 1))) := rfl

lemma lnLoop_spec (A B : ℕ) (hB : 0 < B) : ∀ n j lo hi : ℕ,
    let r := lnLoop n j (A ^ (2 * j + 1)) (B ^ (2 * j + 1)) (A * A) (B * B) lo hi
    (r.1 : ℝ) ≤ lo + O * ∑ k ∈ range n, tm ((A : ℝ) / B) (j + k) ∧
    (hi : ℝ) + O * ∑ k ∈ range n, tm ((A : ℝ) / B) (j + k) ≤ r.2.1 ∧
    r.2.2.1 = A ^ (2 * (j + n) + 1) ∧ r.2.2.2 = B ^ (2 * (j + n) + 1) := by
  intro n
  induction n with
  | zero => intro j lo hi; simp [lnLoop]
  | succ n ih =>
    intro j lo hi
    have hden : 0 < B ^ (2 * j + 1) * (2 * j + 1) := by positivity
    have hA : A * A * A ^ (2 * j + 1) = A ^ (2 * (j + 1) + 1) := by ring
    have hB2 : B * B * B ^ (2 * j + 1) = B ^ (2 * (j + 1) + 1) := by ring
    rw [lnLoop_succ, hA, hB2]
    obtain ⟨i1, i2, i3, i4⟩ := ih (j + 1)
      (lo + oneN * (2 * A ^ (2 * j + 1)) / (B ^ (2 * j + 1) * (2 * j + 1)))
      (hi + cdivN (oneN * (2 * A ^ (2 * j + 1))) (B ^ (2 * j + 1) * (2 * j + 1)))
    have fl := floorN_le (oneN * (2 * A ^ (2 * j + 1))) (B ^ (2 * j + 1) * (2 * j + 1))
    have cl := cdivN_ge (oneN * (2 * A ^ (2 * j + 1))) (B ^ (2 * j + 1) * (2 * j + 1)) hden
    rw [term_eq A B hB j] at fl cl
    have hs : ∑ k ∈ range (n + 1), tm ((A : ℝ) / B) (j + k)
        = tm ((A : ℝ) / B) j + ∑ k ∈ range n, tm ((A : ℝ) / B) (j + 1 + k) := by
      rw [sum_range_succ']; simp only [add_zero]; rw [add_comm]
      congr 1; apply sum_congr rfl; intro k _; congr 1; ring
    simp only [Nat.cast_add] at i1 i2
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [hs]; linarith
    · rw [hs]; linarith
    · rw [i3]; congr 1; ring
    · rw [i4]; congr 1; ring

lemma tm_nonneg {z : ℝ} (hz : 0 ≤ z) (k : ℕ) : 0 ≤ tm z k := by unfold tm; positivity

def lnwTail (A B : ℕ) (r : ℕ × ℕ × ℕ × ℕ) : ℕ × ℕ :=
  (r.1, r.2.1 + cdivN (oneN * (B * B * (2 * r.2.2.1))) ((B * B - A * A) * (r.2.2.2 * (2 * K + 1))))

lemma lnw_eq (A B : ℕ) : lnw A B = lnwTail A B (lnLoop K 0 A B (A * A) (B * B) 0 0) := by
  show lnw A B = lnwTail A B (lnLoop K 0 A B (Nat.mul A A) (Nat.mul B B) 0 0)
  unfold lnw
  generalize lnLoop K 0 A B (Nat.mul A A) (Nat.mul B B) 0 0 = r
  rcases r with ⟨lo, hi, num, den⟩
  rfl

/-- the two-sided bound for `lnw` -/
lemma lnw_spec (A B : ℕ) (hAB : A < B) :
    ((lnw A B).1 : ℝ) ≤ O * (Real.log (1 + (A : ℝ) / B) - Real.log (1 - (A : ℝ) / B)) ∧
    O * (Real.log (1 + (A : ℝ) / B) - Real.log (1 - (A : ℝ) / B)) ≤ ((lnw A B).2 : ℝ) := by
  have hB : 0 < B := by omega
  have hB' : (0 : ℝ) < B := by exact_mod_cast hB
  set z : ℝ := (A : ℝ) / B with hzdef
  have hz0 : 0 ≤ z := by positivity
  have hz1 : z < 1 := by rw [div_lt_one hB']; exact_mod_cast hAB
  obtain ⟨i1, i2, i3, i4⟩ := lnLoop_spec A B hB K 0 0 0
  simp only [Nat.cast_zero, zero_add, mul_zero, pow_one] at i1 i2 i3 i4
  have hO := O_pos
  have hsum := Real.hasSum_log_sub_log_of_abs_lt_one (x := z) (by rw [abs_of_nonneg hz0]; exact hz1)
  rw [lnw_eq]
  rcases hr : lnLoop K 0 A B (A * A) (B * B) 0 0 with ⟨lo, hi, num, den⟩
  rw [hr] at i1 i2 i3 i4
  simp only [lnwTail] at i1 i2 i3 i4 ⊢
  constructor
  · refine i1.trans (mul_le_mul_of_nonneg_left ?_ hO.le)
    exact sum_le_hasSum (range K) (fun k _ => tm_nonneg hz0 k) hsum
  · have hup := log_ratio_le hz0 hz1 K
    -- tail term
    have hden : 0 < (B * B - A * A) * (den * (2 * K + 1)) := by
      rw [i4]; have : A * A < B * B := Nat.mul_self_lt_mul_self hAB
      have : 0 < B * B - A * A := by omega
      positivity
    have tl := cdivN_ge (oneN * (B * B * (2 * num))) ((B * B - A * A) * (den * (2 * K + 1))) hden
    have hle : A * A ≤ B * B := Nat.mul_self_le_mul_self hAB.le
    have htail : ((oneN * (B * B * (2 * num)) : ℕ) : ℝ) / (((B * B - A * A) * (den * (2 * K + 1)) : ℕ) : ℝ)
        = O * (2 / (2 * (K : ℝ) + 1) * z ^ (2 * K + 1) * (1 - z ^ 2)⁻¹) := by
      have hAB' : (A : ℝ) < B := by exact_mod_cast hAB
      have hA0 : (0 : ℝ) ≤ A := by positivity
      have hB0 : (B : ℝ) ≠ 0 := hB'.ne'
      have hAA : (A : ℝ) * A < (B : ℝ) * B := mul_self_lt_mul_self hA0 hAB'
      have hBA : (B : ℝ) * B - (A : ℝ) * A ≠ 0 := (sub_pos.mpr hAA).ne'
      have hK : (2 * (K : ℝ) + 1) ≠ 0 := by positivity
      have h1z : 1 - z ^ 2 = ((B : ℝ) * B - (A : ℝ) * A) / ((B : ℝ) * B) := by
        rw [hzdef]; field_simp
      rw [h1z, i3, i4, hzdef]
      push_cast [Nat.cast_sub hle]
      rw [oneN_cast, div_pow, inv_div]
      field_simp
    rw [htail] at tl
    have : O * (Real.log (1 + z) - Real.log (1 - z)) ≤
        O * (∑ k ∈ range K, tm z k) + O * (2 / (2 * (K : ℝ) + 1) * z ^ (2 * K + 1) * (1 - z ^ 2)⁻¹) := by
      rw [← mul_add]; exact mul_le_mul_of_nonneg_left hup hO.le
    push_cast
    linarith

end UCFormal.FC
