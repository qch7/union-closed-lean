module

public import Mathlib
public import UCFormal.CoupleDef
public import UCFormal.EntStep
public import UCFormal.Statements

@[expose] public section

/-!
# The uniform prefix chain: `W^0 = π ⊗ π`, entropy as a sum of `negMulLog` of class probabilities,
# one-step entropy increment `Σ_a π(a) h(x(a))`.   No `sorry`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

/-! ### class counts under inserting a coordinate -/

lemma inter_ins_true {S a B : Finset (Fin n)} {e : Fin n} (heS : e ∉ S) (hea : e ∉ a) :
    B ∩ insert e S = insert e a ↔ (B ∩ S = a ∧ e ∈ B) := by
  constructor
  · intro h
    have he : e ∈ B ∩ insert e S := by rw [h]; exact Finset.mem_insert_self _ _
    refine ⟨?_, (Finset.mem_inter.mp he).1⟩
    ext x
    have hx := Finset.ext_iff.mp h x
    simp only [Finset.mem_inter, Finset.mem_insert] at hx ⊢
    by_cases hxe : x = e
    · subst hxe; simp [heS, hea]
    · constructor
      · rintro ⟨hB, hS⟩
        rcases hx.mp ⟨hB, Or.inr hS⟩ with h1 | h1
        · exact absurd h1 hxe
        · exact h1
      · intro ha
        rcases hx.mpr (Or.inr ha) with ⟨hB, h1 | h1⟩
        · exact absurd h1 hxe
        · exact ⟨hB, h1⟩
  · rintro ⟨h, heB⟩
    ext x
    have hx := Finset.ext_iff.mp h x
    simp only [Finset.mem_inter, Finset.mem_insert] at hx ⊢
    by_cases hxe : x = e
    · subst hxe; simp [heB]
    · constructor
      · rintro ⟨hB, h1 | h1⟩
        · exact absurd h1 hxe
        · exact Or.inr (hx.mp ⟨hB, h1⟩)
      · rintro (h1 | h1)
        · exact absurd h1 hxe
        · have := hx.mpr h1
          exact ⟨this.1, Or.inr this.2⟩

lemma inter_ins_false {S a B : Finset (Fin n)} {e : Fin n} (heS : e ∉ S) (hea : e ∉ a) :
    B ∩ insert e S = a ↔ (B ∩ S = a ∧ e ∉ B) := by
  constructor
  · intro h
    have heB : e ∉ B := by
      intro heB
      have : e ∈ B ∩ insert e S := Finset.mem_inter.mpr ⟨heB, Finset.mem_insert_self _ _⟩
      rw [h] at this; exact hea this
    refine ⟨?_, heB⟩
    ext x
    have hx := Finset.ext_iff.mp h x
    simp only [Finset.mem_inter, Finset.mem_insert] at hx ⊢
    constructor
    · rintro ⟨hB, hS⟩; exact hx.mp ⟨hB, Or.inr hS⟩
    · intro ha
      have := hx.mpr ha
      rcases this.2 with h1 | h1
      · subst h1; exact absurd ha hea
      · exact ⟨this.1, h1⟩
  · rintro ⟨h, heB⟩
    ext x
    have hx := Finset.ext_iff.mp h x
    simp only [Finset.mem_inter, Finset.mem_insert] at hx ⊢
    constructor
    · rintro ⟨hB, h1 | h1⟩
      · subst h1; exact absurd hB heB
      · exact hx.mp ⟨hB, h1⟩
    · intro ha
      have := hx.mpr ha
      exact ⟨this.1, Or.inr this.2⟩

lemma cnt_ins_true (F : Finset (Finset (Fin n))) {S a : Finset (Fin n)} {e : Fin n} (heS : e ∉ S)
    (hea : e ∉ a) : cnt F (insert e S) (insert e a) = cnt1 F S e a := by
  unfold cnt cnt1
  congr 1
  apply Finset.filter_congr
  intro B _
  exact inter_ins_true heS hea

lemma cnt_ins_false (F : Finset (Finset (Fin n))) {S a : Finset (Fin n)} {e : Fin n} (heS : e ∉ S)
    (hea : e ∉ a) : cnt F (insert e S) a + cnt1 F S e a = cnt F S a := by
  have h := Finset.card_filter_add_card_filter_not (s := F.filter fun B => B ∩ S = a) (fun B => e ∈ B)
  unfold cnt cnt1
  rw [Finset.filter_filter, Finset.filter_filter] at h
  have h1 : (F.filter fun B => B ∩ insert e S = a) = F.filter fun B => B ∩ S = a ∧ ¬ e ∈ B := by
    apply Finset.filter_congr; intro B _; exact inter_ins_false heS hea
  rw [h1, ← h]
  ring

lemma pr_mul_xr (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) (e : Fin n) (a : Finset (Fin n)) :
    pr F S a * xr F S e a = (cnt1 F S e a : ℝ) / F.card := by
  unfold pr xr
  rcases Nat.eq_zero_or_pos (cnt F S a) with h | h
  · have : cnt1 F S e a = 0 := Nat.le_zero.mp (h ▸ cnt1_le F S e a)
    simp [h, this]
  · have : (cnt F S a : ℝ) ≠ 0 := by exact_mod_cast h.ne'
    field_simp

lemma pr_ins_true (F : Finset (Finset (Fin n))) {S a : Finset (Fin n)} {e : Fin n} (heS : e ∉ S)
    (hea : e ∉ a) : pr F (insert e S) (insert e a) = pr F S a * xr F S e a := by
  rw [pr_mul_xr]; unfold pr; rw [cnt_ins_true F heS hea]

lemma pr_ins_false (F : Finset (Finset (Fin n))) {S a : Finset (Fin n)} {e : Fin n} (heS : e ∉ S)
    (hea : e ∉ a) : pr F (insert e S) a = pr F S a * (1 - xr F S e a) := by
  rw [mul_sub, mul_one, pr_mul_xr]
  unfold pr
  have := cnt_ins_false F heS hea
  have h2 : (cnt F (insert e S) a : ℝ) = cnt F S a - cnt1 F S e a := by
    rw [← this]; push_cast; ring
  rw [h2]; ring

lemma pr_ext (F : Finset (Finset (Fin n))) {S a : Finset (Fin n)} {e : Fin n} (heS : e ∉ S)
    (hea : e ∉ a) (α : Bool) :
    pr F (insert e S) (ext e α a) = pr F S a * Px (xr F S e a) α := by
  cases α
  · simp [ext, Px, pr_ins_false F heS hea]
  · simp [ext, Px, pr_ins_true F heS hea]

lemma pr_zero_of_mem (F : Finset (Finset (Fin n))) {S a : Finset (Fin n)} {e : Fin n} (heS : e ∉ S)
    (hea : e ∈ a) : pr F S a = 0 := by
  unfold pr cnt
  have : (F.filter fun B => B ∩ S = a) = ∅ := by
    apply Finset.filter_eq_empty_iff.mpr
    intro B _ h
    have : e ∈ B ∩ S := by rw [h]; exact hea
    exact heS (Finset.mem_inter.mp this).2
  rw [this]; simp

lemma ext_erase (e : Fin n) (a : Finset (Fin n)) : ext e (decide (e ∈ a)) (a.erase e) = a := by
  by_cases h : e ∈ a
  · simp [ext, h, Finset.insert_erase h]
  · simp [ext, h, Finset.erase_eq_of_notMem h]

/-- at level `0`, `π` is the point mass at `∅` -/
lemma pr_zero_level (F : Finset (Finset (Fin n))) (hF : F.Nonempty) (a : Finset (Fin n)) :
    pr F ∅ a = if a = ∅ then 1 else 0 := by
  unfold pr cnt
  have hN : (F.card : ℝ) ≠ 0 := by exact_mod_cast hF.card_pos.ne'
  by_cases ha : a = ∅
  · subst ha; simp [hN]
  · have : (F.filter fun B => B ∩ ∅ = a) = ∅ := by
      apply Finset.filter_eq_empty_iff.mpr
      intro B _ h; apply ha; simpa using h.symm
    rw [this, if_neg ha]; simp

/-- `W^0 = π ⊗ π` -/
theorem W_zero_eq {F : Finset (Finset (Fin n))} (hF : F.Nonempty) {j : ℕ → Fin n}
    (hj : Set.InjOn j (Finset.range n : Set ℕ)) :
    ∀ k, k ≤ n → ∀ a b : Finset (Fin n), W F j 0 k a b = pr F (T j k) a * pr F (T j k) b := by
  intro k
  induction k with
  | zero =>
    intro _ a b
    rw [T_zero, pr_zero_level F hF, pr_zero_level F hF]
    simp only [W]
    by_cases ha : a = ∅ <;> by_cases hb : b = ∅ <;> simp [ha, hb]
  | succ k ih =>
    intro hk a b
    have hek : j k ∉ T j k := j_not_mem_T hj (by omega)
    have e1 : a = ext (j k) (decide (j k ∈ a)) (a.erase (j k)) := (ext_erase _ _).symm
    have e2 : b = ext (j k) (decide (j k ∈ b)) (b.erase (j k)) := (ext_erase _ _).symm
    have hkT : ∀ c : Finset (Fin n), pr F (T j (k + 1)) c
        = pr F (T j k) (c.erase (j k)) * Px (xr F (T j k) (j k) (c.erase (j k))) (decide (j k ∈ c)) := by
      intro c
      conv_lhs => rw [show c = ext (j k) (decide (j k ∈ c)) (c.erase (j k)) from (ext_erase _ _).symm]
      rw [T_succ]
      exact pr_ext F hek (Finset.notMem_erase _ _) _
    rw [hkT a, hkT b]
    simp only [W]
    rw [ih (by omega)]
    simp only [Tk, zero_mul, add_zero]
    ring

/-! ### entropy of a prefix as a sum of `negMulLog` -/

lemma negMulLog_div (c N : ℝ) (hN : 0 < N) (hc : 0 ≤ c) :
    Real.negMulLog (c / N) = c * Real.log (N / c) / N := by
  rcases hc.eq_or_lt with h | h
  · simp [← h]
  · simp only [Real.negMulLog]
    rw [← inv_div, Real.log_inv]
    field_simp

theorem Ent_eq_sum {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (S : Finset (Fin n)) :
    Ent F S = ∑ a : Finset (Fin n), Real.negMulLog (pr F S a) := by
  have hN : (0 : ℝ) < F.card := by exact_mod_cast hF.card_pos
  have h1 : ∑ A ∈ F, Real.log ((F.card : ℝ) / cls F S A)
      = ∑ a : Finset (Fin n), (cnt F S a : ℝ) * Real.log ((F.card : ℝ) / cnt F S a) := by
    rw [← Finset.sum_fiberwise_of_maps_to (s := F) (t := Finset.univ) (g := fun A => A ∩ S)
      (fun _ _ => Finset.mem_univ _)]
    apply Finset.sum_congr rfl
    intro a _
    have : ∀ A ∈ F.filter (fun A => A ∩ S = a), Real.log ((F.card : ℝ) / cls F S A)
        = Real.log ((F.card : ℝ) / cnt F S a) := by
      intro A hA
      have := (Finset.mem_filter.mp hA).2
      simp only [cls, cnt, this]
    rw [Finset.sum_congr rfl this, Finset.sum_const, nsmul_eq_mul]
    rfl
  unfold Ent
  rw [h1, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro a _
  unfold pr
  rw [negMulLog_div _ _ hN (Nat.cast_nonneg _)]

theorem Ent_step {F : Finset (Finset (Fin n))} (hF : F.Nonempty) {S : Finset (Fin n)} {e : Fin n}
    (heS : e ∉ S) :
    Ent F (insert e S) = Ent F S + ∑ a : Finset (Fin n), pr F S a * Real.binEntropy (xr F S e a) := by
  rw [Ent_eq_sum hF, Ent_eq_sum hF, sum_split e]
  have hterm : ∀ a ∈ (Finset.univ.filter fun a : Finset (Fin n) => e ∉ a),
      (Real.negMulLog (pr F (insert e S) a) + Real.negMulLog (pr F (insert e S) (insert e a)))
        = Real.negMulLog (pr F S a) + pr F S a * Real.binEntropy (xr F S e a) := by
    intro a ha
    have hea : e ∉ a := (Finset.mem_filter.mp ha).2
    rw [pr_ins_false F heS hea, pr_ins_true F heS hea, Real.negMulLog_mul, Real.negMulLog_mul,
      Real.binEntropy_eq_negMulLog_add_negMulLog_one_sub]
    ring
  rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib]
  have hz : ∀ f : Finset (Fin n) → ℝ, (∀ a, e ∈ a → f a = 0) →
      ∑ a ∈ (Finset.univ.filter fun a : Finset (Fin n) => e ∉ a), f a = ∑ a, f a := by
    intro f hf
    apply Finset.sum_subset (Finset.filter_subset _ _)
    intro a _ ha
    apply hf
    by_contra h; exact ha (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩)
  rw [hz (fun a => Real.negMulLog (pr F S a)) (fun a ha => by simp [pr_zero_of_mem F heS ha]),
    hz (fun a => pr F S a * Real.binEntropy (xr F S e a)) (fun a ha => by simp [pr_zero_of_mem F heS ha])]

/-- `Σ_a π(a) = 1` -/
theorem pr_sum {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (S : Finset (Fin n)) :
    ∑ a : Finset (Fin n), pr F S a = 1 := by
  have hN : (F.card : ℝ) ≠ 0 := by exact_mod_cast hF.card_pos.ne'
  unfold pr cnt
  rw [← Finset.sum_div]
  have h := Finset.card_eq_sum_card_fiberwise (s := F) (t := Finset.univ) (f := fun A => A ∩ S)
    (fun _ _ => Finset.mem_univ _)
  rw [div_eq_one_iff_eq hN]
  exact_mod_cast h.symm

/-- `Σ_a π(a) x(a) = p_e` -/
theorem pr_xr_sum {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (S : Finset (Fin n)) (e : Fin n) :
    ∑ a : Finset (Fin n), pr F S a * xr F S e a = freq F e := by
  simp only [pr_mul_xr]
  unfold freq
  rw [← Finset.sum_div]
  congr 1
  have h := Finset.card_eq_sum_card_fiberwise (s := F.filter fun A => e ∈ A) (t := Finset.univ)
    (f := fun A => A ∩ S) (fun _ _ => Finset.mem_univ _)
  rw [h]
  push_cast
  apply Finset.sum_congr rfl
  intro a _
  unfold cnt1
  rw [Finset.filter_filter]
  congr 2
  apply Finset.filter_congr
  intro B _
  tauto

end UCFormal
