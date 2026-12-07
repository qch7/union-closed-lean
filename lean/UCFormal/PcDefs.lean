module

public import Mathlib
public import UCFormal.Numerics
public import UCFormal.F42Bdry
public import UCFormal.PcData

@[expose] public section

/-!
# The concrete witnesses of the four continuous certificates (Blueprint §2.1–2.2)

Grid `g_0 < … < g_44`, cell index `cellOf x` (largest `k ≤ 43` with `g_k ≤ x`), interpolation coordinates
`t_lin` (linear in `x` on cells 32, 33, linear in `h(x)` elsewhere), `t_psd = √t_lin` on cell 0,
basis vectors `e_lin`, `e_psd`, and the functions `φ(x) = φᵀ e_lin(x)`, `P(x,y) = e_psd(x)ᵀ P e_psd(y)`.
Data: `PcData.lean` (exact integers `m` meaning `m / 2^96`).
-/

open Real Finset

namespace UCFormal.PC

def gList : List ℚ := [0, 1/500, 1/100, 3/100, 3/50, 9/100, 23/200, 29/200, 9/50, 43/200, 49/200, 27/100,
  143/500, 587/2000, 301/1000, 617/2000, 79/250, 647/2000, 331/1000, 83/250, 677/2000, 173/500, 707/2000,
  361/1000, 737/2000, 47/125, 767/2000, 391/1000, 797/2000, 203/500, 52/125, 87/200, 23/50, 1/2, 27/50,
  3/5, 17/25, 19/25, 21/25, 9/10, 19/20, 49/50, 199/200, 999/1000, 1]

/-- grid node `g_k` (`= 1` beyond the end) -/
noncomputable def g (k : ℕ) : ℝ := ((gList.getD k 1 : ℚ) : ℝ)

open Classical in
/-- cell index of `x`: the largest `k ≤ 43` with `g_k ≤ x` -/
noncomputable def cellOf (x : ℝ) : ℕ := Nat.findGreatest (fun k => g k ≤ x) 43

noncomputable def tlin (i : ℕ) (x : ℝ) : ℝ :=
  if i = 32 ∨ i = 33 then (x - g i) / (g (i + 1) - g i)
  else (hb x - hb (g i)) / (hb (g (i + 1)) - hb (g i))

noncomputable def tpsd (i : ℕ) (x : ℝ) : ℝ := if i = 0 then Real.sqrt (tlin 0 x) else tlin i x

/-- hat-function basis vector built from an interpolation coordinate `t` -/
noncomputable def bas (t : ℕ → ℝ → ℝ) (x : ℝ) (k : ℕ) : ℝ :=
  if k = cellOf x then 1 - t (cellOf x) x else if k = cellOf x + 1 then t (cellOf x) x else 0

noncomputable def elin : ℝ → ℕ → ℝ := bas tlin
noncomputable def epsd : ℝ → ℕ → ℝ := bas tpsd

/-- `m / 2^96` -/
noncomputable def val (m : ℤ) : ℝ := (m : ℝ) / 2 ^ 96

noncomputable def ent (M : List (List ℤ)) (a b : ℕ) : ℝ := val ((M.getD a []).getD b 0)
noncomputable def cof (c : List ℤ) (k : ℕ) : ℝ := val (c.getD k 0)

/-- `φ(x) = φᵀ e_lin(x)` -/
noncomputable def vecF (c : List ℤ) (x : ℝ) : ℝ := ∑ k ∈ range 45, cof c k * elin x k

/-- `P(x,y) = e_psd(x)ᵀ P e_psd(y)` -/
noncomputable def matF (M : List (List ℤ)) (x y : ℝ) : ℝ :=
  ∑ a ∈ range 45, ∑ b ∈ range 45, epsd x a * ent M a b * epsd y b

/-! ## grid facts -/

lemma g_strict : ∀ k < 44, g k < g (k + 1) := by
  intro k hk
  interval_cases k <;> norm_num [g, gList]

lemma g_zero : g 0 = 0 := by norm_num [g, gList]
lemma g_44 : g 44 = 1 := by norm_num [g, gList]

lemma g_mono {i j : ℕ} (hij : i ≤ j) (hj : j ≤ 44) : g i ≤ g j := by
  induction j with
  | zero => obtain rfl : i = 0 := by omega
            exact le_refl _
  | succ j ih =>
    rcases Nat.lt_or_ge i (j + 1) with h | h
    · exact (ih (by omega) (by omega)).trans (g_strict j (by omega)).le
    · obtain rfl : i = j + 1 := by omega
      exact le_refl _

lemma cellOf_le (x : ℝ) : cellOf x ≤ 43 := by
  classical
  unfold cellOf; exact Nat.findGreatest_le _

lemma cellOf_spec {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    g (cellOf x) ≤ x ∧ x ≤ g (cellOf x + 1) := by
  classical
  constructor
  · unfold cellOf
    exact Nat.findGreatest_spec (P := fun k => g k ≤ x) (m := 0) (Nat.zero_le _) (by rw [g_zero]; exact hx0)
  · by_cases hc : cellOf x = 43
    · rw [hc, show 43 + 1 = 44 from rfl, g_44]; exact hx1
    · have hlt : cellOf x < 43 := lt_of_le_of_ne (cellOf_le x) hc
      have := Nat.findGreatest_is_greatest (P := fun k => g k ≤ x) (n := 43)
        (k := cellOf x + 1) (by unfold cellOf; omega) (by omega)
      exact (not_le.mp this).le

/-! ## `t_lin ∈ [0,1]` on the cell of `x` -/

lemma frac_mem_inc {a b c : ℝ} (h1 : a ≤ b) (h2 : b ≤ c) (h3 : a < c) :
    0 ≤ (b - a) / (c - a) ∧ (b - a) / (c - a) ≤ 1 := by
  constructor
  · exact div_nonneg (by linarith) (by linarith)
  · rw [div_le_one (by linarith)]; linarith

lemma frac_mem_dec {a b c : ℝ} (h1 : b ≤ a) (h2 : c ≤ b) (h3 : c < a) :
    0 ≤ (b - a) / (c - a) ∧ (b - a) / (c - a) ≤ 1 := by
  have e : (b - a) / (c - a) = (a - b) / (a - c) := by
    rw [← neg_sub a b, ← neg_sub a c, neg_div_neg_eq]
  rw [e]
  constructor
  · exact div_nonneg (by linarith) (by linarith)
  · rw [div_le_one (by linarith)]; linarith

lemma hb_mono {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb' : b ≤ 1 / 2) : hb a ≤ hb b := by
  rw [UCFormal.hb_eq_F, UCFormal.hb_eq_F]
  apply div_le_div_of_nonneg_right _ UCFormal.L_pos.le
  exact Real.binEntropy_strictMonoOn.monotoneOn ⟨ha, by linarith⟩ ⟨by linarith, by norm_num; linarith⟩ hab

lemma hb_smono {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) (hb' : b ≤ 1 / 2) : hb a < hb b := by
  rw [UCFormal.hb_eq_F, UCFormal.hb_eq_F]
  apply div_lt_div_of_pos_right _ UCFormal.L_pos
  exact Real.binEntropy_strictMonoOn ⟨ha, by linarith⟩ ⟨by linarith, by norm_num; linarith⟩ hab

lemma hb_anti {a b : ℝ} (ha : 1 / 2 ≤ a) (hab : a ≤ b) (hb' : b ≤ 1) : hb b ≤ hb a := by
  rw [UCFormal.hb_eq_F, UCFormal.hb_eq_F]
  apply div_le_div_of_nonneg_right _ UCFormal.L_pos.le
  exact Real.binEntropy_strictAntiOn.antitoneOn ⟨by norm_num; linarith, by linarith⟩ ⟨by norm_num; linarith, hb'⟩ hab

lemma hb_santi {a b : ℝ} (ha : 1 / 2 ≤ a) (hab : a < b) (hb' : b ≤ 1) : hb b < hb a := by
  rw [UCFormal.hb_eq_F, UCFormal.hb_eq_F]
  apply div_lt_div_of_pos_right _ UCFormal.L_pos
  exact Real.binEntropy_strictAntiOn ⟨by norm_num; linarith, by linarith⟩ ⟨by norm_num; linarith, hb'⟩ hab

lemma g_cases (i : ℕ) (hi : i ≤ 43) :
    (i = 32 ∨ i = 33) ∨ (i ≤ 31 ∧ 0 ≤ g i ∧ g (i + 1) ≤ 1 / 2) ∨ (34 ≤ i ∧ 1 / 2 ≤ g i ∧ g (i + 1) ≤ 1) := by
  interval_cases i <;> norm_num [g, gList]

lemma tlin_mem {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    0 ≤ tlin (cellOf x) x ∧ tlin (cellOf x) x ≤ 1 := by
  obtain ⟨c1, c2⟩ := cellOf_spec hx0 hx1
  have hlt := g_strict (cellOf x) (by have := cellOf_le x; omega)
  unfold tlin
  rcases g_cases (cellOf x) (cellOf_le x) with h | ⟨_, h0, h1⟩ | ⟨_, h0, h1⟩
  · rw [if_pos h]; exact frac_mem_inc c1 c2 hlt
  · rw [if_neg (by omega)]
    exact frac_mem_inc (hb_mono h0 c1 (by linarith)) (hb_mono (by linarith) c2 h1)
      (hb_smono h0 hlt h1)
  · rw [if_neg (by omega)]
    exact frac_mem_dec (hb_anti h0 c1 (by linarith)) (hb_anti (by linarith) c2 h1)
      (hb_santi h0 hlt h1)

lemma tpsd_mem {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    0 ≤ tpsd (cellOf x) x ∧ tpsd (cellOf x) x ≤ 1 := by
  obtain ⟨t0, t1⟩ := tlin_mem hx0 hx1
  unfold tpsd
  split_ifs with h
  · rw [h] at t0 t1
    exact ⟨Real.sqrt_nonneg _, Real.sqrt_le_one.mpr t1⟩
  · exact ⟨t0, t1⟩

lemma bas_nonneg {t : ℕ → ℝ → ℝ} {x : ℝ} (h : 0 ≤ t (cellOf x) x ∧ t (cellOf x) x ≤ 1) (k : ℕ) :
    0 ≤ bas t x k := by
  unfold bas
  split_ifs <;> linarith [h.1, h.2]

lemma elin_nonneg {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (k : ℕ) : 0 ≤ elin x k :=
  bas_nonneg (tlin_mem hx0 hx1) k

/-! ## nonnegative coefficient vectors give nonnegative functions -/

def allNonneg (c : List ℤ) : Bool := (List.range 45).all fun k => decide (0 ≤ c.getD k 0)

lemma vecF_nonneg {c : List ℤ} (hc : allNonneg c = true) {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    0 ≤ vecF c x := by
  unfold vecF
  apply Finset.sum_nonneg
  intro k hk
  apply mul_nonneg _ (elin_nonneg hx0 hx1 k)
  have := List.all_eq_true.mp hc k (List.mem_range.mpr (Finset.mem_range.mp hk))
  have h' : (0 : ℤ) ≤ c.getD k 0 := by simpa using this
  unfold cof val
  exact div_nonneg (by exact_mod_cast h') (by positivity)

/-! ## a PSD matrix gives a PSD kernel -/

lemma psdKernel_of {M : ℕ → ℕ → ℝ} (hsym : ∀ a ∈ range 45, ∀ b ∈ range 45, M a b = M b a)
    (hpsd : ∀ v : ℕ → ℝ, 0 ≤ ∑ a ∈ range 45, ∑ b ∈ range 45, v a * M a b * v b) :
    PsdKernel (fun x y => ∑ a ∈ range 45, ∑ b ∈ range 45, epsd x a * M a b * epsd y b) := by
  constructor
  · intro x y
    simp only []
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro a ha
    apply Finset.sum_congr rfl; intro b hb
    rw [hsym a ha b hb]
    ring
  · intro m x _ c
    have key : ∑ i, ∑ j, c i * (∑ a ∈ range 45, ∑ b ∈ range 45, epsd (x i) a * M a b * epsd (x j) b) * c j
        = ∑ a ∈ range 45, ∑ b ∈ range 45,
            (∑ i, c i * epsd (x i) a) * M a b * (∑ j, c j * epsd (x j) b) := by
      simp only [Finset.sum_mul, Finset.mul_sum]
      calc ∑ i, ∑ j, ∑ a ∈ range 45, ∑ b ∈ range 45, c i * (epsd (x i) a * M a b * epsd (x j) b) * c j
          = ∑ i, ∑ a ∈ range 45, ∑ j, ∑ b ∈ range 45, c i * (epsd (x i) a * M a b * epsd (x j) b) * c j := by
            apply Finset.sum_congr rfl; intro i _; exact Finset.sum_comm
        _ = ∑ a ∈ range 45, ∑ i, ∑ j, ∑ b ∈ range 45, c i * (epsd (x i) a * M a b * epsd (x j) b) * c j :=
            Finset.sum_comm
        _ = ∑ a ∈ range 45, ∑ i, ∑ b ∈ range 45, ∑ j, c i * (epsd (x i) a * M a b * epsd (x j) b) * c j := by
            apply Finset.sum_congr rfl; intro a _
            apply Finset.sum_congr rfl; intro i _; exact Finset.sum_comm
        _ = ∑ a ∈ range 45, ∑ b ∈ range 45, ∑ i, ∑ j, c i * (epsd (x i) a * M a b * epsd (x j) b) * c j := by
            apply Finset.sum_congr rfl; intro a _; exact Finset.sum_comm
        _ = _ := by
            apply Finset.sum_congr rfl; intro a _
            apply Finset.sum_congr rfl; intro b _
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl; intro i _
            apply Finset.sum_congr rfl; intro j _
            ring
    rw [key]
    exact hpsd _

end UCFormal.PC
