module

public import Mathlib
public import UCFormal.Entropy
public import UCFormal.Thm46

@[expose] public section

/-!
# The causal mixing coupling `mix(θ)` as a finite Markov chain on pairs of prefixes (Blueprint 1.2)

State at level `k`: a pair `(a, b)` of subsets of `Fin n` (the prefixes `A ∩ P_k`, `B ∩ P_k`), `P_k = T j k`.
`W F j θ k a b` is the probability of the state `(a,b)`.  One step reveals coordinate `e = j k`; with
`x = P[A_e = 1 | A ∩ P_k = a]`, `y` likewise for `b`, the pair of new bits `(α, β)` has law
`Tk θ x y α β = P_x(α) P_y(β) + θ κ(x,y) s(α) s(β)`  (`κ = min - xy`, `s(true)=1, s(false)=-1`),
i.e. `θ`-mixture of independent and comonotone steps.
No `sorry`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

/-! ### class counts -/

def cnt (F : Finset (Finset (Fin n))) (S a : Finset (Fin n)) : ℕ := (F.filter fun B => B ∩ S = a).card

def cnt1 (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) (e : Fin n) (a : Finset (Fin n)) : ℕ :=
  (F.filter fun B => B ∩ S = a ∧ e ∈ B).card

/-- `P[A_e = 1 | A ∩ S = a]` (`0` if the class is empty) -/
noncomputable def xr (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) (e : Fin n) (a : Finset (Fin n)) : ℝ :=
  (cnt1 F S e a : ℝ) / (cnt F S a : ℝ)

/-- `P[A ∩ S = a]` -/
noncomputable def pr (F : Finset (Finset (Fin n))) (S a : Finset (Fin n)) : ℝ :=
  (cnt F S a : ℝ) / (F.card : ℝ)

lemma cnt1_le (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) (e : Fin n) (a : Finset (Fin n)) :
    cnt1 F S e a ≤ cnt F S a := by
  apply Finset.card_le_card
  intro B hB
  simp only [Finset.mem_filter] at hB ⊢
  exact ⟨hB.1, hB.2.1⟩

lemma xr_nonneg (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) (e : Fin n) (a : Finset (Fin n)) :
    0 ≤ xr F S e a := by
  unfold xr; positivity

lemma xr_le_one (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) (e : Fin n) (a : Finset (Fin n)) :
    xr F S e a ≤ 1 := by
  unfold xr
  rcases Nat.eq_zero_or_pos (cnt F S a) with h | h
  · rw [h]; simp
  · rw [div_le_one (by exact_mod_cast h)]; exact_mod_cast cnt1_le F S e a

lemma pr_nonneg (F : Finset (Finset (Fin n))) (S a : Finset (Fin n)) : 0 ≤ pr F S a := by
  unfold pr; positivity

/-! ### the one-step kernel -/

noncomputable def Px (x : ℝ) (α : Bool) : ℝ := if α then x else 1 - x

def sg (α : Bool) : ℝ := if α then 1 else -1

noncomputable def kap (x y : ℝ) : ℝ := min x y - x * y

noncomputable def Tk (θ x y : ℝ) (α β : Bool) : ℝ := Px x α * Px y β + θ * kap x y * sg α * sg β

/-- `P[α ∨ β]` -/
noncomputable def rr (θ x y : ℝ) : ℝ := θ * max x y + (1 - θ) * (x + y - x * y)

section kernel

variable {θ x y : ℝ}

lemma kap_nonneg (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (hy0 : 0 ≤ y) (hy1 : y ≤ 1) : 0 ≤ kap x y := by
  unfold kap
  rcases le_total x y with h | h
  · rw [min_eq_left h]; nlinarith
  · rw [min_eq_right h]; nlinarith

lemma kap_le_x (hy0 : 0 ≤ y) (hy1 : y ≤ 1) : kap x y ≤ x * (1 - y) := by
  unfold kap
  have := min_le_left x y
  nlinarith

lemma kap_le_y (hx0 : 0 ≤ x) (hx1 : x ≤ 1) : kap x y ≤ y * (1 - x) := by
  unfold kap
  have := min_le_right x y
  nlinarith

lemma Tk_nonneg (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (hy0 : 0 ≤ y) (hy1 : y ≤ 1)
    (α β : Bool) : 0 ≤ Tk θ x y α β := by
  have hk := kap_nonneg hx0 hx1 hy0 hy1
  have h1 := kap_le_x (x := x) hy0 hy1
  have h2 := kap_le_y (y := y) hx0 hx1
  cases α <;> cases β <;> simp only [Tk, Px, sg] <;> simp <;> nlinarith [mul_nonneg hθ0 hk, mul_nonneg (sub_nonneg.2 hθ1) hk]

lemma Tk_sum (θ x y : ℝ) : ∑ α : Bool, ∑ β : Bool, Tk θ x y α β = 1 := by
  simp only [Fintype.sum_bool, Tk, Px, sg]
  simp
  ring

lemma Tk_sum_beta (θ x y : ℝ) (α : Bool) : ∑ β : Bool, Tk θ x y α β = Px x α := by
  simp only [Fintype.sum_bool, Tk, Px, sg]
  cases α <;> simp <;> ring

lemma Tk_sum_alpha (θ x y : ℝ) (β : Bool) : ∑ α : Bool, Tk θ x y α β = Px y β := by
  simp only [Fintype.sum_bool, Tk, Px, sg]
  cases β <;> simp <;> ring

lemma Tk_false_false (θ x y : ℝ) : Tk θ x y false false = 1 - rr θ x y := by
  unfold Tk rr kap Px sg
  simp
  rcases le_total x y with h | h
  · rw [min_eq_left h, max_eq_right h]; ring
  · rw [min_eq_right h, max_eq_left h]; ring

lemma rr_mem (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (hy0 : 0 ≤ y) (hy1 : y ≤ 1) :
    0 ≤ rr θ x y ∧ rr θ x y ≤ 1 := by
  have h := Tk_nonneg hθ0 hθ1 hx0 hx1 hy0 hy1 false false
  have h2 := Tk_false_false θ x y
  have h3 : 0 ≤ rr θ x y := by
    unfold rr
    have : 0 ≤ max x y := le_trans hx0 (le_max_left _ _)
    have : 0 ≤ x + y - x * y := by nlinarith
    nlinarith [mul_nonneg hθ0 (le_trans hx0 (le_max_left x y)), mul_nonneg (sub_nonneg.2 hθ1) this]
  constructor
  · exact h3
  · linarith

lemma Tk_x0 (hy0 : 0 ≤ y) (β : Bool) : Tk θ 0 y true β = 0 := by
  have : kap 0 y = 0 := by unfold kap; simp [min_eq_left hy0]
  cases β <;> simp [Tk, Px, sg, this]

lemma Tk_x1 (hy1 : y ≤ 1) (β : Bool) : Tk θ 1 y false β = 0 := by
  have : kap 1 y = 0 := by unfold kap; simp [min_eq_right hy1]
  cases β <;> simp [Tk, Px, sg, this]

lemma Tk_y0 (hx0 : 0 ≤ x) (α : Bool) : Tk θ x 0 α true = 0 := by
  have : kap x 0 = 0 := by unfold kap; simp [min_eq_right hx0]
  cases α <;> simp [Tk, Px, sg, this]

lemma Tk_y1 (hx1 : x ≤ 1) (α : Bool) : Tk θ x 1 α false = 0 := by
  have : kap x 1 = 0 := by unfold kap; simp [min_eq_left hx1]
  cases α <;> simp [Tk, Px, sg, this]

end kernel

/-! ### splitting sums over `Finset (Fin n)` by membership of one element -/

lemma sum_split (e : Fin n) (g : Finset (Fin n) → ℝ) :
    ∑ a : Finset (Fin n), g a
      = ∑ a ∈ (Finset.univ.filter fun a : Finset (Fin n) => e ∉ a), (g a + g (insert e a)) := by
  rw [Finset.sum_add_distrib]
  have h2 : ∑ a ∈ Finset.univ.filter (fun a : Finset (Fin n) => ¬ (e ∉ a)), g a
      = ∑ a ∈ Finset.univ.filter (fun a : Finset (Fin n) => e ∉ a), g (insert e a) := by
    apply Finset.sum_nbij' (fun a => a.erase e) (fun a => insert e a)
    · intro a ha; simp
    · intro a ha; simp
    · intro a ha; simp at ha; exact Finset.insert_erase ha
    · intro a ha; simp at ha; exact Finset.erase_insert ha
    · intro a ha; simp at ha; rw [Finset.insert_erase ha]
  rw [← h2]
  exact (Finset.sum_filter_add_sum_filter_not Finset.univ (fun a : Finset (Fin n) => e ∉ a) g).symm

/-- insert `e` iff `α` -/
def ext (e : Fin n) (α : Bool) (a : Finset (Fin n)) : Finset (Fin n) := if α then insert e a else a

/-! ### the chain `W` -/

noncomputable def W (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (θ : ℝ) :
    ℕ → Finset (Fin n) → Finset (Fin n) → ℝ
  | 0, a, b => if a = ∅ ∧ b = ∅ then 1 else 0
  | k + 1, a, b =>
      W F j θ k (a.erase (j k)) (b.erase (j k)) *
        Tk θ (xr F (T j k) (j k) (a.erase (j k))) (xr F (T j k) (j k) (b.erase (j k)))
          (decide (j k ∈ a)) (decide (j k ∈ b))

lemma W_succ_ext (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (θ : ℝ) (k : ℕ)
    {a b : Finset (Fin n)} (ha : j k ∉ a) (hb : j k ∉ b) (α β : Bool) :
    W F j θ (k + 1) (ext (j k) α a) (ext (j k) β b)
      = W F j θ k a b * Tk θ (xr F (T j k) (j k) a) (xr F (T j k) (j k) b) α β := by
  cases α <;> cases β <;>
    simp [W, ext, Finset.erase_insert ha, Finset.erase_insert hb, Finset.erase_eq_of_notMem ha,
      Finset.erase_eq_of_notMem hb, ha, hb]

lemma W_support (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (θ : ℝ) :
    ∀ (k : ℕ) (a b : Finset (Fin n)), W F j θ k a b ≠ 0 → a ⊆ T j k ∧ b ⊆ T j k := by
  intro k
  induction k with
  | zero =>
    intro a b h
    simp only [W] at h
    split_ifs at h with hab
    · simp [T_zero, hab.1, hab.2]
    · exact absurd rfl h
  | succ k ih =>
    intro a b h
    have h1 : W F j θ k (a.erase (j k)) (b.erase (j k)) ≠ 0 := by
      intro h0; apply h; simp [W, h0]
    obtain ⟨ha, hb⟩ := ih _ _ h1
    rw [T_succ]
    constructor
    · intro x hx
      by_cases hxe : x = j k
      · simp [hxe]
      · exact Finset.mem_insert_of_mem (ha (Finset.mem_erase.mpr ⟨hxe, hx⟩))
    · intro x hx
      by_cases hxe : x = j k
      · simp [hxe]
      · exact Finset.mem_insert_of_mem (hb (Finset.mem_erase.mpr ⟨hxe, hx⟩))

lemma W_nonneg {F : Finset (Finset (Fin n))} {j : ℕ → Fin n} {θ : ℝ} (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) :
    ∀ (k : ℕ) (a b : Finset (Fin n)), 0 ≤ W F j θ k a b := by
  intro k
  induction k with
  | zero => intro a b; simp only [W]; split_ifs <;> norm_num
  | succ k ih =>
    intro a b
    simp only [W]
    exact mul_nonneg (ih _ _) (Tk_nonneg hθ0 hθ1 (xr_nonneg _ _ _ _) (xr_le_one _ _ _ _)
      (xr_nonneg _ _ _ _) (xr_le_one _ _ _ _) _ _)

/-- one-step expansion of a weighted sum over level `k+1` states -/
lemma step_expand (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (θ : ℝ) {k : ℕ} (hek : j k ∉ T j k)
    (G : Finset (Fin n) → Finset (Fin n) → ℝ) :
    ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ (k + 1) a b * G a b
      = ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b *
          ∑ α : Bool, ∑ β : Bool, Tk θ (xr F (T j k) (j k) a) (xr F (T j k) (j k) b) α β *
            G (ext (j k) α a) (ext (j k) β b) := by
  set e := j k with he
  -- left side: split both sums
  have hL : ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ (k + 1) a b * G a b
      = ∑ a ∈ (Finset.univ.filter fun a : Finset (Fin n) => e ∉ a),
          ∑ b ∈ (Finset.univ.filter fun b : Finset (Fin n) => e ∉ b),
            ((W F j θ (k + 1) a b * G a b + W F j θ (k + 1) a (insert e b) * G a (insert e b))
             + (W F j θ (k + 1) (insert e a) b * G (insert e a) b
                + W F j θ (k + 1) (insert e a) (insert e b) * G (insert e a) (insert e b))) := by
    rw [sum_split e]
    apply Finset.sum_congr rfl
    intro a _
    rw [sum_split e (fun b => W F j θ (k + 1) a b * G a b),
      sum_split e (fun b => W F j θ (k + 1) (insert e a) b * G (insert e a) b),
      ← Finset.sum_add_distrib]
  -- right side: restrict to a, b not containing e (the others have W = 0)
  have hsupp : ∀ a b : Finset (Fin n), e ∈ a → W F j θ k a b = 0 := by
    intro a b hea
    by_contra h
    exact hek ((W_support F j θ k a b h).1 hea)
  have hsupp' : ∀ a b : Finset (Fin n), e ∈ b → W F j θ k a b = 0 := by
    intro a b heb
    by_contra h
    exact hek ((W_support F j θ k a b h).2 heb)
  have hR : ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b *
          ∑ α : Bool, ∑ β : Bool, Tk θ (xr F (T j k) e a) (xr F (T j k) e b) α β *
            G (ext e α a) (ext e β b)
      = ∑ a ∈ (Finset.univ.filter fun a : Finset (Fin n) => e ∉ a),
          ∑ b ∈ (Finset.univ.filter fun b : Finset (Fin n) => e ∉ b), W F j θ k a b *
          ∑ α : Bool, ∑ β : Bool, Tk θ (xr F (T j k) e a) (xr F (T j k) e b) α β *
            G (ext e α a) (ext e β b) := by
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun a : Finset (Fin n) => e ∉ a)]
    have h0 : ∑ a ∈ Finset.univ.filter (fun a : Finset (Fin n) => ¬ (e ∉ a)), ∑ b : Finset (Fin n),
        W F j θ k a b * ∑ α : Bool, ∑ β : Bool, Tk θ (xr F (T j k) e a) (xr F (T j k) e b) α β *
            G (ext e α a) (ext e β b) = 0 := by
      apply Finset.sum_eq_zero
      intro a ha
      apply Finset.sum_eq_zero
      intro b _
      simp at ha
      rw [hsupp a b ha]; simp
    rw [h0, add_zero]
    apply Finset.sum_congr rfl
    intro a _
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun b : Finset (Fin n) => e ∉ b)]
    have h1 : ∑ b ∈ Finset.univ.filter (fun b : Finset (Fin n) => ¬ (e ∉ b)),
        W F j θ k a b * ∑ α : Bool, ∑ β : Bool, Tk θ (xr F (T j k) e a) (xr F (T j k) e b) α β *
            G (ext e α a) (ext e β b) = 0 := by
      apply Finset.sum_eq_zero
      intro b hb
      simp at hb
      rw [hsupp' a b hb]; simp
    rw [h1, add_zero]
  rw [hL, hR]
  apply Finset.sum_congr rfl
  intro a ha
  apply Finset.sum_congr rfl
  intro b hb
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ha hb
  have e1 : W F j θ (k + 1) (insert e a) (insert e b)
      = W F j θ k a b * Tk θ (xr F (T j k) e a) (xr F (T j k) e b) true true := by
    simpa [ext] using W_succ_ext F j θ k ha hb true true
  have e2 : W F j θ (k + 1) (insert e a) b
      = W F j θ k a b * Tk θ (xr F (T j k) e a) (xr F (T j k) e b) true false := by
    simpa [ext] using W_succ_ext F j θ k ha hb true false
  have e3 : W F j θ (k + 1) a (insert e b)
      = W F j θ k a b * Tk θ (xr F (T j k) e a) (xr F (T j k) e b) false true := by
    simpa [ext] using W_succ_ext F j θ k ha hb false true
  have e4 : W F j θ (k + 1) a b
      = W F j θ k a b * Tk θ (xr F (T j k) e a) (xr F (T j k) e b) false false := by
    simpa [ext] using W_succ_ext F j θ k ha hb false false
  simp only [Fintype.sum_bool, ext, Bool.false_eq_true, ite_true, ite_false, if_true, if_false]
  rw [e4, e3, e2, e1]
  ring

lemma W_mass {F : Finset (Finset (Fin n))} {j : ℕ → Fin n} {θ : ℝ} (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hj : Set.InjOn j (Finset.range n : Set ℕ)) :
    ∀ k, k ≤ n → ∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b = 1 := by
  intro k
  induction k with
  | zero =>
    intro _
    simp [W, ite_and, Finset.sum_ite_eq']
  | succ k ih =>
    intro hk
    have hek : j k ∉ T j k := j_not_mem_T hj (by omega)
    have := step_expand F j θ hek (fun _ _ => 1)
    simp only [mul_one] at this
    rw [this]
    have h2 : ∀ a b : Finset (Fin n), W F j θ k a b *
        ∑ α : Bool, ∑ β : Bool, Tk θ (xr F (T j k) (j k) a) (xr F (T j k) (j k) b) α β
          = W F j θ k a b := by
      intro a b
      rw [Tk_sum, mul_one]
    simp only [h2]
    exact ih (by omega)

end UCFormal
