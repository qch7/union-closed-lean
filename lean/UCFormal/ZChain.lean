module

public import Mathlib
public import UCFormal.CoupleDef
public import UCFormal.EntStep
public import UCFormal.UniChain

@[expose] public section

/-!
# Entropy of the union process `Z = A ∨ B` along the mixing coupling (Blueprint Lemma L1.3)

`qz k z` = law of the level-`k` prefix of `A ∨ B`.  One step refines it by one bit, the new bit has conditional
law `rr(x_a, x_b)` given the pair-prefix `(a,b)`; by concavity of the binary entropy
`H(Z_{≤k+1}) - H(Z_{≤k}) ≥ Σ_{a,b} W_k(a,b) h(rr(x_a,x_b))`.  Since `Z ∈ F` (union-closed), `H(Z) ≤ log |F|`.
No `sorry`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

noncomputable def qz (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (θ : ℝ) (k : ℕ) (z : Finset (Fin n)) : ℝ :=
  ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), if a ∪ b = z then W F j θ k a b else 0

noncomputable def Hz (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (θ : ℝ) (k : ℕ) : ℝ :=
  ∑ z : Finset (Fin n), Real.negMulLog (qz F j θ k z)

section basic

variable {F : Finset (Finset (Fin n))} {j : ℕ → Fin n} {θ : ℝ}

lemma qz_nonneg (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (k : ℕ) (z : Finset (Fin n)) : 0 ≤ qz F j θ k z := by
  unfold qz
  apply Finset.sum_nonneg; intro a _
  apply Finset.sum_nonneg; intro b _
  split_ifs
  · exact W_nonneg hθ0 hθ1 k a b
  · exact le_rfl

lemma qz_sum (k : ℕ) : ∑ z : Finset (Fin n), qz F j θ k z
    = ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b := by
  unfold qz
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro a _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro b _
  simp

lemma qz_zero_of_mem (k : ℕ) {z : Finset (Fin n)} {e : Fin n} (he : e ∉ T j k) (hez : e ∈ z) :
    qz F j θ k z = 0 := by
  unfold qz
  apply Finset.sum_eq_zero; intro a _
  apply Finset.sum_eq_zero; intro b _
  split_ifs with h
  · by_contra hW
    obtain ⟨ha, hb⟩ := W_support F j θ k a b hW
    rw [← h] at hez
    rcases Finset.mem_union.mp hez with h1 | h1
    · exact he (ha h1)
    · exact he (hb h1)
  · rfl

lemma qz_zero_level (z : Finset (Fin n)) : qz F j θ 0 z = if z = ∅ then 1 else 0 := by
  unfold qz
  by_cases hz : z = ∅
  · subst hz; rw [if_pos rfl]; simp [W, ite_and]
  · rw [if_neg hz]
    apply Finset.sum_eq_zero; intro a _
    apply Finset.sum_eq_zero; intro b _
    simp only [W]
    split_ifs with h1 h2 <;> first | rfl | exact absurd (by rw [← h1, h2.1, h2.2]; simp) hz

lemma Hz_zero : Hz F j θ 0 = 0 := by
  unfold Hz
  apply Finset.sum_eq_zero; intro z _
  rw [qz_zero_level]; split_ifs <;> simp

end basic

/-! ### union of extended prefixes -/

lemma ext_union (e : Fin n) (a b : Finset (Fin n)) (α β : Bool) :
    ext e α a ∪ ext e β b = ext e (α || β) (a ∪ b) := by
  cases α <;> cases β <;> (ext x; simp only [ext, Finset.mem_union, Finset.mem_insert]; simp; try tauto)

lemma ext_eq_false {e : Fin n} {c z : Finset (Fin n)} (hc : e ∉ c) (hz : e ∉ z) (γ : Bool) :
    ext e γ c = z ↔ (γ = false ∧ c = z) := by
  cases γ
  · simp [ext]
  · simp only [ext, if_true, Bool.true_eq_false, false_and, iff_false]
    intro h; exact hz (h ▸ Finset.mem_insert_self e c)

lemma ext_eq_true {e : Fin n} {c z : Finset (Fin n)} (hc : e ∉ c) (hz : e ∉ z) (γ : Bool) :
    ext e γ c = insert e z ↔ (γ = true ∧ c = z) := by
  cases γ
  · simp only [ext, Bool.false_eq_true, if_false, false_and, iff_false]
    intro h; exact hc (h ▸ Finset.mem_insert_self e z)
  · simp only [ext, if_true, true_and]
    constructor
    · intro h
      have := congrArg (fun s => s.erase e) h
      simpa [Finset.erase_insert hc, Finset.erase_insert hz] using this
    · rintro rfl; rfl

/-- the law of the next level of `Z`, restricted to a fixed prefix `z ∌ e` -/
lemma qz_succ (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (θ : ℝ) {k : ℕ} (hek : j k ∉ T j k)
    {z : Finset (Fin n)} (hz : j k ∉ z) :
    (qz F j θ (k + 1) z = ∑ a : Finset (Fin n), ∑ b : Finset (Fin n),
        if a ∪ b = z then W F j θ k a b * Tk θ (xr F (T j k) (j k) a) (xr F (T j k) (j k) b) false false else 0)
    ∧ (qz F j θ (k + 1) (insert (j k) z) = ∑ a : Finset (Fin n), ∑ b : Finset (Fin n),
        if a ∪ b = z then W F j θ k a b * (1 - Tk θ (xr F (T j k) (j k) a) (xr F (T j k) (j k) b) false false)
        else 0) := by
  have key : ∀ z' : Finset (Fin n), qz F j θ (k + 1) z' = ∑ a : Finset (Fin n), ∑ b : Finset (Fin n),
      W F j θ k a b * ∑ α : Bool, ∑ β : Bool, Tk θ (xr F (T j k) (j k) a) (xr F (T j k) (j k) b) α β *
        (if ext (j k) α a ∪ ext (j k) β b = z' then 1 else 0) := by
    intro z'
    rw [← step_expand F j θ hek (fun a b => if a ∪ b = z' then 1 else 0)]
    unfold qz
    apply Finset.sum_congr rfl; intro a _
    apply Finset.sum_congr rfl; intro b _
    split_ifs <;> simp
  have hsupp : ∀ a b : Finset (Fin n), W F j θ k a b ≠ 0 → j k ∉ a ∧ j k ∉ b := by
    intro a b hW
    obtain ⟨ha, hb⟩ := W_support F j θ k a b hW
    exact ⟨fun h => hek (ha h), fun h => hek (hb h)⟩
  constructor
  · rw [key]
    apply Finset.sum_congr rfl; intro a _
    apply Finset.sum_congr rfl; intro b _
    by_cases hW : W F j θ k a b = 0
    · simp [hW]
    · obtain ⟨ha, hb⟩ := hsupp a b hW
      have hc : j k ∉ a ∪ b := by simp [ha, hb]
      simp only [ext_union, ext_eq_false hc hz, Fintype.sum_bool]
      by_cases hab : a ∪ b = z <;> simp [hab]
  · rw [key]
    apply Finset.sum_congr rfl; intro a _
    apply Finset.sum_congr rfl; intro b _
    by_cases hW : W F j θ k a b = 0
    · simp [hW]
    · obtain ⟨ha, hb⟩ := hsupp a b hW
      have hc : j k ∉ a ∪ b := by simp [ha, hb]
      simp only [ext_union, ext_eq_true hc hz, Fintype.sum_bool]
      by_cases hab : a ∪ b = z
      · have := Tk_sum θ (xr F (T j k) (j k) a) (xr F (T j k) (j k) b)
        simp only [Fintype.sum_bool] at this
        simp [hab]
        left
        linarith
      · simp [hab]

lemma sum_filter_union (e : Fin n) (v : Finset (Fin n) → Finset (Fin n) → ℝ)
    (hv : ∀ a b, e ∈ a ∪ b → v a b = 0) :
    ∑ z ∈ (Finset.univ.filter fun z : Finset (Fin n) => e ∉ z), ∑ a : Finset (Fin n), ∑ b : Finset (Fin n),
        (if a ∪ b = z then v a b else 0) = ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), v a b := by
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro a _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro b _
  rw [Finset.sum_ite_eq]
  by_cases h : e ∈ a ∪ b
  · rw [hv a b h]; simp
  · rw [if_pos (by simp [h])]

lemma Hz_step {F : Finset (Finset (Fin n))} {j : ℕ → Fin n} {θ : ℝ} (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hj : Set.InjOn j (Finset.range n : Set ℕ)) {k : ℕ} (hk : k < n) :
    ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b *
        Real.binEntropy (rr θ (xr F (T j k) (j k) a) (xr F (T j k) (j k) b))
      ≤ Hz F j θ (k + 1) - Hz F j θ k := by
  have hek : j k ∉ T j k := j_not_mem_T hj hk
  set e := j k with he
  have hsupp : ∀ a b : Finset (Fin n), e ∈ a ∪ b → W F j θ k a b = 0 := by
    intro a b hab
    by_contra hW
    obtain ⟨ha, hb⟩ := W_support F j θ k a b hW
    rcases Finset.mem_union.mp hab with h | h
    · exact hek (ha h)
    · exact hek (hb h)
  -- per-prefix inequality
  have hper : ∀ z ∈ (Finset.univ.filter fun z : Finset (Fin n) => e ∉ z),
      (∑ a : Finset (Fin n), ∑ b : Finset (Fin n), (if a ∪ b = z then W F j θ k a b *
          Real.binEntropy (rr θ (xr F (T j k) e a) (xr F (T j k) e b)) else 0))
        + Real.negMulLog (qz F j θ k z)
      ≤ Real.negMulLog (qz F j θ (k + 1) z) + Real.negMulLog (qz F j θ (k + 1) (insert e z)) := by
    intro z hz
    have hz' : e ∉ z := (Finset.mem_filter.mp hz).2
    obtain ⟨q1, q2⟩ := qz_succ F j θ hek hz'
    let w : Finset (Fin n) × Finset (Fin n) → ℝ := fun p => if p.1 ∪ p.2 = z then W F j θ k p.1 p.2 else 0
    let r : Finset (Fin n) × Finset (Fin n) → ℝ :=
      fun p => rr θ (xr F (T j k) e p.1) (xr F (T j k) e p.2)
    have hw : ∀ p, 0 ≤ w p := by
      intro p; simp only [w]; split_ifs
      · exact W_nonneg hθ0 hθ1 k _ _
      · exact le_rfl
    have hr : ∀ p, 0 ≤ r p ∧ r p ≤ 1 := fun p =>
      rr_mem hθ0 hθ1 (xr_nonneg _ _ _ _) (xr_le_one _ _ _ _) (xr_nonneg _ _ _ _) (xr_le_one _ _ _ _)
    have h := log_sum_step w r hw (fun p => (hr p).1) (fun p => (hr p).2)
    have s1 : ∑ p, w p = qz F j θ k z := by
      simp only [w, qz]; rw [Fintype.sum_prod_type]
    have s2 : ∑ p, w p * r p = qz F j θ (k + 1) (insert e z) := by
      rw [q2, Fintype.sum_prod_type]
      apply Finset.sum_congr rfl; intro a _
      apply Finset.sum_congr rfl; intro b _
      simp only [w, r, Tk_false_false]
      split_ifs
      · ring
      · simp
    have s3 : ∑ p, w p * (1 - r p) = qz F j θ (k + 1) z := by
      rw [q1, Fintype.sum_prod_type]
      apply Finset.sum_congr rfl; intro a _
      apply Finset.sum_congr rfl; intro b _
      simp only [w, r, Tk_false_false]
      split_ifs
      · ring
      · simp
    have s4 : ∑ p, w p * Real.binEntropy (r p) = ∑ a : Finset (Fin n), ∑ b : Finset (Fin n),
        (if a ∪ b = z then W F j θ k a b *
          Real.binEntropy (rr θ (xr F (T j k) e a) (xr F (T j k) e b)) else 0) := by
      rw [Fintype.sum_prod_type]
      apply Finset.sum_congr rfl; intro a _
      apply Finset.sum_congr rfl; intro b _
      simp only [w, r]
      split_ifs <;> simp
    rw [s1, s2, s3, s4] at h
    linarith
  -- sum over prefixes
  have hH : Hz F j θ (k + 1) = ∑ z ∈ (Finset.univ.filter fun z : Finset (Fin n) => e ∉ z),
      (Real.negMulLog (qz F j θ (k + 1) z) + Real.negMulLog (qz F j θ (k + 1) (insert e z))) := by
    unfold Hz
    rw [sum_split e]
  have hH0 : Hz F j θ k = ∑ z ∈ (Finset.univ.filter fun z : Finset (Fin n) => e ∉ z),
      Real.negMulLog (qz F j θ k z) := by
    unfold Hz
    symm
    apply Finset.sum_subset (Finset.filter_subset _ _)
    intro z _ hz
    have : e ∈ z := by
      by_contra h; exact hz (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩)
    rw [qz_zero_of_mem k hek this]; simp
  have hsum := Finset.sum_le_sum hper
  rw [Finset.sum_add_distrib, sum_filter_union e
    (fun a b => W F j θ k a b * Real.binEntropy (rr θ (xr F (T j k) e a) (xr F (T j k) e b)))
    (fun a b hab => by rw [hsupp a b hab]; simp)] at hsum
  rw [hH, hH0]
  linarith

/-! ### positivity of class sizes along the support of `W` -/

lemma cnt_pos_ext (F : Finset (Finset (Fin n))) {S a0 : Finset (Fin n)} {e : Fin n} (heS : e ∉ S)
    (hea : e ∉ a0) (hc : 0 < cnt F S a0) (α : Bool)
    (hx : xr F S e a0 ≠ if α then 0 else 1) : 0 < cnt F (insert e S) (ext e α a0) := by
  cases α
  · simp only [ext, Bool.false_eq_true, if_false] at hx ⊢
    have h := cnt_ins_false F heS hea
    have hne : cnt1 F S e a0 ≠ cnt F S a0 := by
      intro h1
      apply hx
      unfold xr
      rw [h1]
      exact div_self (by exact_mod_cast hc.ne')
    have := cnt1_le F S e a0
    omega
  · simp only [ext, if_true] at hx ⊢
    rw [cnt_ins_true F heS hea]
    rcases Nat.eq_zero_or_pos (cnt1 F S e a0) with h0 | h0
    · exfalso; apply hx; unfold xr; rw [h0]; simp
    · exact h0

lemma W_pos_support {F : Finset (Finset (Fin n))} (hF : F.Nonempty) {j : ℕ → Fin n} {θ : ℝ}
    (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hj : Set.InjOn j (Finset.range n : Set ℕ)) :
    ∀ k, k ≤ n → ∀ a b : Finset (Fin n), W F j θ k a b ≠ 0 →
      0 < cnt F (T j k) a ∧ 0 < cnt F (T j k) b := by
  intro k
  induction k with
  | zero =>
    intro _ a b h
    simp only [W] at h
    split_ifs at h with hab
    · rw [T_zero, hab.1, hab.2]
      have : cnt F ∅ ∅ = F.card := by simp [cnt]
      rw [this]; exact ⟨hF.card_pos, hF.card_pos⟩
    · exact absurd rfl h
  | succ k ih =>
    intro hk a b h
    have hek : j k ∉ T j k := j_not_mem_T hj (by omega)
    have h' : W F j θ k (a.erase (j k)) (b.erase (j k)) *
        Tk θ (xr F (T j k) (j k) (a.erase (j k))) (xr F (T j k) (j k) (b.erase (j k)))
          (decide (j k ∈ a)) (decide (j k ∈ b)) ≠ 0 := h
    obtain ⟨h1, h2⟩ := mul_ne_zero_iff.mp h'
    obtain ⟨c1, c2⟩ := ih (by omega) _ _ h1
    have hx0 := xr_nonneg F (T j k) (j k) (a.erase (j k))
    have hx1 := xr_le_one F (T j k) (j k) (a.erase (j k))
    have hy0 := xr_nonneg F (T j k) (j k) (b.erase (j k))
    have hy1 := xr_le_one F (T j k) (j k) (b.erase (j k))
    rw [T_succ]
    constructor
    · suffices key : 0 < cnt F (insert (j k) (T j k)) (ext (j k) (decide (j k ∈ a)) (a.erase (j k))) by
        rwa [ext_erase] at key
      apply cnt_pos_ext F hek (Finset.notMem_erase _ _) c1
      cases hα : decide (j k ∈ a)
      · simp only [Bool.false_eq_true, if_false]
        intro hx1'
        rw [hα] at h2
        cases hβ : decide (j k ∈ b)
        · rw [hβ] at h2; rw [hx1'] at h2; exact h2 (Tk_x1 hy1 false)
        · rw [hβ] at h2; rw [hx1'] at h2; exact h2 (Tk_x1 hy1 true)
      · simp only [if_true]
        intro hx0'
        rw [hα] at h2
        cases hβ : decide (j k ∈ b)
        · rw [hβ] at h2; rw [hx0'] at h2; exact h2 (Tk_x0 hy0 false)
        · rw [hβ] at h2; rw [hx0'] at h2; exact h2 (Tk_x0 hy0 true)
    · suffices key : 0 < cnt F (insert (j k) (T j k)) (ext (j k) (decide (j k ∈ b)) (b.erase (j k))) by
        rwa [ext_erase] at key
      apply cnt_pos_ext F hek (Finset.notMem_erase _ _) c2
      cases hβ : decide (j k ∈ b)
      · simp only [Bool.false_eq_true, if_false]
        intro hy1'
        rw [hβ] at h2
        cases hα : decide (j k ∈ a)
        · rw [hα] at h2; rw [hy1'] at h2; exact h2 (Tk_y1 hx1 false)
        · rw [hα] at h2; rw [hy1'] at h2; exact h2 (Tk_y1 hx1 true)
      · simp only [if_true]
        intro hy0'
        rw [hβ] at h2
        cases hα : decide (j k ∈ a)
        · rw [hα] at h2; rw [hy0'] at h2; exact h2 (Tk_y0 hx0 false)
        · rw [hα] at h2; rw [hy0'] at h2; exact h2 (Tk_y0 hx0 true)

lemma T_full {j : ℕ → Fin n} (hj : Set.InjOn j (Finset.range n : Set ℕ)) : T j n = Finset.univ := by
  apply Finset.eq_univ_of_card
  rw [card_T hj le_rfl]; simp

lemma cnt_univ_pos {F : Finset (Finset (Fin n))} {a : Finset (Fin n)} (h : 0 < cnt F Finset.univ a) : a ∈ F := by
  unfold cnt at h
  obtain ⟨B, hB⟩ := Finset.card_pos.mp h
  simp only [Finset.mem_filter, Finset.inter_univ] at hB
  rw [← hB.2]; exact hB.1

lemma qz_support {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (hU : UnionClosed F) {j : ℕ → Fin n} {θ : ℝ}
    (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hj : Set.InjOn j (Finset.range n : Set ℕ)) (z : Finset (Fin n))
    (hz : qz F j θ n z ≠ 0) : z ∈ F := by
  unfold qz at hz
  obtain ⟨a, _, ha⟩ := Finset.exists_ne_zero_of_sum_ne_zero hz
  obtain ⟨b, _, hb⟩ := Finset.exists_ne_zero_of_sum_ne_zero ha
  by_cases hab : a ∪ b = z
  · rw [if_pos hab] at hb
    obtain ⟨c1, c2⟩ := W_pos_support hF hθ0 hθ1 hj n le_rfl a b hb
    rw [T_full hj] at c1 c2
    rw [← hab]
    exact hU a (cnt_univ_pos c1) b (cnt_univ_pos c2)
  · rw [if_neg hab] at hb; exact absurd rfl hb

/-- **Lemma L1.3 (coupling entropy inequality).** -/
theorem coupling_bound {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (hU : UnionClosed F) {j : ℕ → Fin n}
    {θ : ℝ} (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hj : Set.InjOn j (Finset.range n : Set ℕ)) :
    ∑ k ∈ Finset.range n, ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b *
        Real.binEntropy (rr θ (xr F (T j k) (j k) a) (xr F (T j k) (j k) b))
      ≤ Real.log F.card := by
  have h1 : ∀ m, m ≤ n → ∑ k ∈ Finset.range m, ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b *
        Real.binEntropy (rr θ (xr F (T j k) (j k) a) (xr F (T j k) (j k) b)) ≤ Hz F j θ m - Hz F j θ 0 := by
    intro m
    induction m with
    | zero => intro _; simp
    | succ m ih =>
      intro hm
      rw [Finset.sum_range_succ]
      have := Hz_step (F := F) (j := j) hθ0 hθ1 hj (k := m) (by omega)
      have := ih (by omega)
      linarith
  have h2 := h1 n le_rfl
  rw [Hz_zero] at h2
  have h3 : Hz F j θ n ≤ Real.log F.card := by
    unfold Hz
    apply ent_le_log_card hF
    · intro z; exact qz_nonneg hθ0 hθ1 n z
    · intro z hz; exact qz_support hF hU hθ0 hθ1 hj z hz
    · rw [qz_sum]; exact W_mass hθ0 hθ1 hj n le_rfl
  linarith

end UCFormal
