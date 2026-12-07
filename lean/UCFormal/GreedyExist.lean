module

public import Mathlib
public import UCFormal.Thm46

@[expose] public section

/-!
# Existence of a threshold-greedy universe (generic set function on a finite nonempty index type)

`exists_greedy_generic`: for every set function `f` and threshold `δ` there are `N` and `j : ℕ → ι` such that
`j 0, …, j (N-1)` is a (global-argmax) threshold-greedy ordering (`Greedy f j N δ`) and no remaining element has
marginal gain `> δ` (the stopping rule).  No `sorry`.
-/

open Finset

namespace UCFormal

variable {ι : Type*} [DecidableEq ι] [Fintype ι]

/-- greedy-prefix invariant -/
def GoodPre (f : Finset ι → ℝ) (δ : ℝ) (j : ℕ → ι) (s : ℕ) : Prop :=
  Set.InjOn j (Finset.range s : Set ℕ) ∧
  (∀ t < s, ∀ x, x ∉ T j t → f (insert x (T j t)) - f (T j t) ≤ f (insert (j t) (T j t)) - f (T j t)) ∧
  (∀ t < s, δ < f (insert (j t) (T j t)) - f (T j t))

omit [Fintype ι] in
lemma T_congr {j j' : ℕ → ι} {s : ℕ} (h : ∀ i < s, j i = j' i) : T j s = T j' s := by
  unfold T
  apply Finset.image_congr
  intro i hi
  exact h i (by simpa using hi)

lemma goodPre_succ [Nonempty ι] (f : Finset ι → ℝ) (δ : ℝ) {j : ℕ → ι} {s : ℕ} (hg : GoodPre f δ j s) :
    (∀ x, x ∉ T j s → f (insert x (T j s)) - f (T j s) ≤ δ) ∨ ∃ j', GoodPre f δ j' (s + 1) := by
  by_cases hstop : ∀ x, x ∉ T j s → f (insert x (T j s)) - f (T j s) ≤ δ
  · exact Or.inl hstop
  · right
    push_neg at hstop
    obtain ⟨x0, hx0, hx0δ⟩ := hstop
    obtain ⟨x, hxmem, hxmax⟩ := Finset.exists_max_image (Finset.univ.filter (fun x => x ∉ T j s))
      (fun x => f (insert x (T j s)) - f (T j s)) ⟨x0, by simp [hx0]⟩
    have hxn : x ∉ T j s := (Finset.mem_filter.mp hxmem).2
    have hmax : ∀ y, y ∉ T j s →
        f (insert y (T j s)) - f (T j s) ≤ f (insert x (T j s)) - f (T j s) :=
      fun y hy => hxmax y (by simp [hy])
    have hgain : δ < f (insert x (T j s)) - f (T j s) := lt_of_lt_of_le hx0δ (hmax x0 hx0)
    refine ⟨Function.update j s x, ?_⟩
    have hT : ∀ t ≤ s, T (Function.update j s x) t = T j t := fun t ht =>
      T_congr (fun i hi => by rw [Function.update_of_ne (by omega)])
    have hj : ∀ t < s, Function.update j s x t = j t := fun t ht => by
      rw [Function.update_of_ne (by omega)]
    obtain ⟨hinj, hmx, hgn⟩ := hg
    refine ⟨?_, ?_, ?_⟩
    · intro a ha b hb hab
      simp only [Finset.coe_range, Set.mem_Iio] at ha hb
      by_cases h1 : a = s <;> by_cases h2 : b = s
      · omega
      · rw [h1] at hab
        rw [Function.update_self, hj b (by omega)] at hab
        have hm : j b ∈ T j s := Finset.mem_image_of_mem j (Finset.mem_range.mpr (by omega))
        rw [← hab] at hm
        exact absurd hm hxn
      · rw [h2] at hab
        rw [Function.update_self, hj a (by omega)] at hab
        have hm : j a ∈ T j s := Finset.mem_image_of_mem j (Finset.mem_range.mpr (by omega))
        rw [hab] at hm
        exact absurd hm hxn
      · rw [hj a (by omega), hj b (by omega)] at hab
        exact hinj (by simpa using (by omega : a < s)) (by simpa using (by omega : b < s)) hab
    · intro t ht y hy
      by_cases hts : t < s
      · rw [hT t hts.le] at hy ⊢
        rw [hj t hts]
        exact hmx t hts y hy
      · have : t = s := by omega
        rw [this, hT s le_rfl] at hy ⊢
        rw [Function.update_self]
        exact hmax y hy
    · intro t ht
      by_cases hts : t < s
      · rw [hT t hts.le, hj t hts]
        exact hgn t hts
      · have : t = s := by omega
        rw [this, hT s le_rfl, Function.update_self]
        exact hgain

/-- every `GoodPre` prefix has length at most `|ι|` -/
lemma goodPre_le {f : Finset ι → ℝ} {δ : ℝ} {j : ℕ → ι} {s : ℕ} (hg : GoodPre f δ j s) :
    s ≤ Fintype.card ι := by
  have h := card_T hg.1 le_rfl
  have h2 := Finset.card_le_univ (T j s)
  omega

theorem exists_greedy_generic [Nonempty ι] (f : Finset ι → ℝ) (δ : ℝ) :
    ∃ (N : ℕ) (j : ℕ → ι), Greedy f j N δ ∧
      ∀ x, x ∉ T j N → f (insert x (T j N)) - f (T j N) ≤ δ := by
  have key : ∀ k : ℕ, (∃ (N : ℕ) (j : ℕ → ι), Greedy f j N δ ∧
      ∀ x, x ∉ T j N → f (insert x (T j N)) - f (T j N) ≤ δ) ∨ ∃ j, GoodPre f δ j k := by
    intro k
    induction k with
    | zero =>
      right
      obtain ⟨x⟩ := ‹Nonempty ι›
      exact ⟨fun _ => x, by simp [GoodPre], by simp, by simp⟩
    | succ k ih =>
      rcases ih with h | ⟨j, hj⟩
      · exact Or.inl h
      · rcases goodPre_succ f δ hj with hs | hs
        · left
          exact ⟨k, j, ⟨hj.1, fun s hs x _ hxs => hj.2.1 s hs x hxs, hj.2.2⟩, hs⟩
        · exact Or.inr hs
  rcases key (Fintype.card ι + 1) with h | ⟨j, hj⟩
  · exact h
  · have := goodPre_le hj
    omega

end UCFormal
