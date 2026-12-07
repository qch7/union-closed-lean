module

public import UCFormal.PcDefs
public import UCFormal.PcPsdData

@[expose] public section

/-!
# `P_r, S_r ⪰ 0`: exact certificates `M · 2^96 = L D Lᵀ + N` (integers), `D ≥ 0`, `N` diagonally dominant

`L` (unit lower triangular, scale `2^64`), `D` (scale `2^64`) come from a rounded Cholesky factorisation;
`N` is the exact remainder.  Every identity is checked by the kernel (`decide +kernel`, one row at a time).
-/

open Finset

namespace UCFormal.PC

def two96 : ℤ := 79228162514264337593543950336

lemma two96_eq : (two96 : ℝ) = 2 ^ 96 := by unfold two96; norm_num

def zabs (x : ℤ) : ℤ := if 0 ≤ x then x else -x

lemma zabs_eq (x : ℤ) : zabs x = |x| := by
  unfold zabs; split_ifs with h
  · exact (abs_of_nonneg h).symm
  · exact (abs_of_neg (not_le.mp h)).symm

def lsum (f : ℕ → ℤ) : ℤ := ((List.range 45).map f).sum

lemma lsum_eq_aux (f : ℕ → ℤ) : ∀ n, ((List.range n).map f).sum = ∑ k ∈ range n, f k := by
  intro n
  induction n with
  | zero => simp
  | succ n ih => rw [List.range_succ, List.map_append, List.sum_append, ih, Finset.sum_range_succ]; simp

lemma lsum_eq (f : ℕ → ℤ) : lsum f = ∑ k ∈ range 45, f k := lsum_eq_aux f 45

/-- row `a` of the certificate -/
def rowOK (M L N : List (List ℤ)) (D : List ℤ) (a : ℕ) : Bool :=
  (List.range 45).all (fun b =>
      decide ((M.getD a []).getD b 0 * two96
        = lsum (fun k => (L.getD a []).getD k 0 * D.getD k 0 * (L.getD b []).getD k 0) + (N.getD a []).getD b 0)
      && decide ((M.getD a []).getD b 0 = (M.getD b []).getD a 0)
      && decide ((N.getD a []).getD b 0 = (N.getD b []).getD a 0))
    && decide (lsum (fun b => if b = a then 0 else zabs ((N.getD a []).getD b 0)) ≤ (N.getD a []).getD a 0)

def dOK (D : List ℤ) : Bool := (List.range 45).all fun k => decide (0 ≤ D.getD k 0)

/-! ## diagonal dominance ⇒ PSD -/

lemma dd_psd (n : ℕ → ℕ → ℝ) (hsym : ∀ a ∈ range 45, ∀ b ∈ range 45, n a b = n b a)
    (hdd : ∀ a ∈ range 45, ∑ b ∈ range 45, (if b = a then 0 else |n a b|) ≤ n a a) (v : ℕ → ℝ) :
    0 ≤ ∑ a ∈ range 45, ∑ b ∈ range 45, v a * n a b * v b := by
  set e : ℕ → ℝ := fun a => ∑ b ∈ range 45, (if b = a then 0 else |n a b|) with he
  have term : ∀ a ∈ range 45, ∀ b ∈ range 45,
      (if b = a then n a a * v a ^ 2 else 0) - (if b = a then 0 else |n a b|) * v a ^ 2 / 2
        - (if b = a then 0 else |n a b|) * v b ^ 2 / 2 ≤ v a * n a b * v b := by
    intro a _ b _
    split_ifs with h
    · subst h; nlinarith
    · have h1 : -(|n a b| * |v a| * |v b|) ≤ v a * n a b * v b := by
        have := neg_abs_le (v a * n a b * v b)
        rwa [abs_mul, abs_mul, mul_comm |v a| |n a b|] at this
      have h2 : |v a| * |v b| ≤ (v a ^ 2 + v b ^ 2) / 2 := by
        nlinarith [sq_abs (v a), sq_abs (v b), sq_nonneg (|v a| - |v b|)]
      have h3 := mul_le_mul_of_nonneg_left h2 (abs_nonneg (n a b))
      nlinarith
  have hsum := Finset.sum_le_sum fun a ha => Finset.sum_le_sum fun b hb => term a ha b hb
  refine le_trans ?_ hsum
  -- evaluate the lower bound
  have s1 : ∀ a ∈ range 45, ∑ b ∈ range 45, (if b = a then n a a * v a ^ 2 else 0) = n a a * v a ^ 2 := by
    intro a ha; rw [Finset.sum_ite_eq']; simp [ha]
  have s2 : ∀ a ∈ range 45, ∑ b ∈ range 45, (if b = a then 0 else |n a b|) * v a ^ 2 / 2 = e a * v a ^ 2 / 2 := by
    intro a _; rw [he]; simp only; rw [← Finset.sum_div, ← Finset.sum_mul]
  have s3 : ∑ a ∈ range 45, ∑ b ∈ range 45, (if b = a then 0 else |n a b|) * v b ^ 2 / 2
      = ∑ a ∈ range 45, e a * v a ^ 2 / 2 := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro b hb
    rw [he]; simp only; rw [← Finset.sum_div, ← Finset.sum_mul]
    refine congrArg (fun s => s * v b ^ 2 / 2) (Finset.sum_congr rfl ?_)
    intro a ha
    by_cases hab : a = b
    · subst hab; simp
    · simp only [hab, Ne.symm hab, if_false, hsym a ha b hb]
  have total : ∑ a ∈ range 45, ∑ b ∈ range 45,
      ((if b = a then n a a * v a ^ 2 else 0) - (if b = a then 0 else |n a b|) * v a ^ 2 / 2
        - (if b = a then 0 else |n a b|) * v b ^ 2 / 2)
      = ∑ a ∈ range 45, (n a a - e a) * v a ^ 2 := by
    simp only [Finset.sum_sub_distrib]
    rw [Finset.sum_congr rfl s1, Finset.sum_congr rfl s2, s3, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro a _; ring
  rw [total]
  apply Finset.sum_nonneg; intro a ha
  exact mul_nonneg (by linarith [hdd a ha]) (sq_nonneg _)

/-! ## an `L D Lᵀ + N` decomposition ⇒ PSD (real version) -/

lemma psd_real (m l nn : ℕ → ℕ → ℝ) (d : ℕ → ℝ) (c : ℝ) (hc : 0 < c)
    (hid : ∀ a ∈ range 45, ∀ b ∈ range 45, m a b * c = ∑ k ∈ range 45, l a k * d k * l b k + nn a b)
    (hd : ∀ k ∈ range 45, 0 ≤ d k)
    (hsym : ∀ a ∈ range 45, ∀ b ∈ range 45, nn a b = nn b a)
    (hdd : ∀ a ∈ range 45, ∑ b ∈ range 45, (if b = a then 0 else |nn a b|) ≤ nn a a) (v : ℕ → ℝ) :
    0 ≤ ∑ a ∈ range 45, ∑ b ∈ range 45, v a * m a b * v b := by
  have quad : ∑ a ∈ range 45, ∑ b ∈ range 45, v a * (∑ k ∈ range 45, l a k * d k * l b k) * v b
      = ∑ k ∈ range 45, d k * (∑ a ∈ range 45, l a k * v a) ^ 2 := by
    have hk : ∀ k, d k * (∑ a ∈ range 45, l a k * v a) ^ 2
        = ∑ a ∈ range 45, ∑ b ∈ range 45, v a * (l a k * d k * l b k) * v b := by
      intro k
      rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl; intro a _
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro b _
      ring
    rw [Finset.sum_congr rfl (fun k _ => hk k)]
    simp only [Finset.mul_sum, Finset.sum_mul]
    calc ∑ a ∈ range 45, ∑ b ∈ range 45, ∑ k ∈ range 45, v a * (l a k * d k * l b k) * v b
        = ∑ a ∈ range 45, ∑ k ∈ range 45, ∑ b ∈ range 45, v a * (l a k * d k * l b k) * v b := by
          apply Finset.sum_congr rfl; intro a _; exact Finset.sum_comm
      _ = _ := Finset.sum_comm
  have hsum : (∑ a ∈ range 45, ∑ b ∈ range 45, v a * m a b * v b) * c
      = ∑ k ∈ range 45, d k * (∑ a ∈ range 45, l a k * v a) ^ 2
        + ∑ a ∈ range 45, ∑ b ∈ range 45, v a * nn a b * v b := by
    rw [← quad, ← Finset.sum_add_distrib, Finset.sum_mul]
    apply Finset.sum_congr rfl; intro a ha
    rw [← Finset.sum_add_distrib, Finset.sum_mul]
    apply Finset.sum_congr rfl; intro b hb
    have := hid a ha b hb
    linear_combination (v a * v b) * this
  have h0 : 0 ≤ (∑ a ∈ range 45, ∑ b ∈ range 45, v a * m a b * v b) * c := by
    rw [hsum]
    apply add_nonneg
    · exact Finset.sum_nonneg fun k hk => mul_nonneg (hd k hk) (sq_nonneg _)
    · exact dd_psd nn hsym hdd v
  exact nonneg_of_mul_nonneg_left h0 hc

/-! ## the integer certificate ⇒ `PsdKernel (matF M)` -/

theorem psd_of_cert {M L N : List (List ℤ)} {D : List ℤ}
    (hrow : ∀ a < 45, rowOK M L N D a = true) (hD : dOK D = true) : PsdKernel (matF M) := by
  have row : ∀ a ∈ range 45, _ := fun a ha => by
    have h := hrow a (Finset.mem_range.mp ha)
    simp only [rowOK, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
    exact h
  have fD : ∀ k ∈ range 45, (0 : ℝ) ≤ ((D.getD k 0 : ℤ) : ℝ) := by
    intro k hk
    simp only [dOK, List.all_eq_true, List.mem_range, decide_eq_true_eq] at hD
    exact_mod_cast hD k (Finset.mem_range.mp hk)
  have symM : ∀ a ∈ range 45, ∀ b ∈ range 45, ent M a b = ent M b a := by
    intro a ha b hb
    unfold ent; rw [((row a ha).1 b (Finset.mem_range.mp hb)).1.2]
  unfold matF
  refine psdKernel_of symM ?_
  intro v
  refine psd_real (ent M) (fun a k => (((L.getD a []).getD k 0 : ℤ) : ℝ))
    (fun a b => (((N.getD a []).getD b 0 : ℤ) : ℝ)) (fun k => ((D.getD k 0 : ℤ) : ℝ))
    (2 ^ 96 * 2 ^ 96) (by positivity) ?_ fD ?_ ?_ v
  · intro a ha b hb
    have h := ((row a ha).1 b (Finset.mem_range.mp hb)).1.1
    rw [lsum_eq] at h
    have h' := congrArg (fun z : ℤ => (z : ℝ)) h
    simp only [Int.cast_mul, Int.cast_add, Int.cast_sum, two96_eq] at h'
    unfold ent val
    rw [← h']
    field_simp
  · intro a ha b hb
    rw [((row a ha).1 b (Finset.mem_range.mp hb)).2]
  · intro a ha
    have h := (row a ha).2
    rw [lsum_eq] at h
    have hc : ((∑ b ∈ range 45, (if b = a then 0 else zabs ((N.getD a []).getD b 0)) : ℤ) : ℝ)
        ≤ (((N.getD a []).getD a 0 : ℤ) : ℝ) := by exact_mod_cast h
    push_cast at hc
    refine le_trans (le_of_eq ?_) hc
    apply Finset.sum_congr rfl; intro b _
    split_ifs <;> simp [zabs_eq]

end UCFormal.PC

namespace UCFormal.PC

theorem psd_of_all {M L N : List (List ℤ)} {D : List ℤ}
    (h : (List.range 45).all (rowOK M L N D) = true) (hD : dOK D = true) : PsdKernel (matF M) :=
  psd_of_cert (fun a ha => List.all_eq_true.mp h a (List.mem_range.mpr ha)) hD

end UCFormal.PC
