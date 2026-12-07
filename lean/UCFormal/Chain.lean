module

public import Mathlib
public import UCFormal.Thm46

@[expose] public section

/-!
# Chain rule for averages over random subsets (Blueprint Theorem 46 / Lemma L3.1)

For a set function `f` and a finite set `T` with `|T| = N`:
`avgSub f T (m+1) = avgSub f T m + condAvg f T m`, where `condAvg f T m` is the average marginal gain
`f(S ∪ {e}) - f(S)` over `S ∈ C(T,m)` and `e ∈ T \ S`.  Hence `F_m = Σ_{j<m} h_j` (when `f ∅ = 0`).
No `sorry` in this file.
-/

open Finset

namespace UCFormal

variable {ι : Type*} [DecidableEq ι]

/-- average marginal gain at level `k`:  `h_k` -/
noncomputable def condAvg (f : Finset ι → ℝ) (T : Finset ι) (k : ℕ) : ℝ :=
  (∑ S ∈ T.powersetCard k, ∑ e ∈ T \ S, (f (insert e S) - f S))
    / ((T.card.choose k : ℝ) * ((T.card : ℝ) - k))

/-- double counting of pairs `(S, e)` ↔ `(R, e)` with `R = S ∪ {e}` -/
lemma sum_pairs (f : Finset ι → ℝ) (T : Finset ι) (m : ℕ) :
    ∑ S ∈ T.powersetCard m, ∑ e ∈ T \ S, f (insert e S)
      = ((m : ℝ) + 1) * ∑ R ∈ T.powersetCard (m + 1), f R := by
  have h1 : ((m : ℝ) + 1) * ∑ R ∈ T.powersetCard (m + 1), f R
      = ∑ R ∈ T.powersetCard (m + 1), ∑ e ∈ R, f R := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro R hR
    rw [Finset.sum_const, nsmul_eq_mul, (Finset.mem_powersetCard.mp hR).2]
    push_cast; ring
  rw [h1]
  have hL := Finset.sum_comm' (s := T.powersetCard m) (t := fun S => T \ S) (t' := T)
    (s' := fun e => (T.powersetCard m).filter (fun S => e ∉ S)) (f := fun S e => f (insert e S))
    (by
      intro S e
      simp only [Finset.mem_sdiff, Finset.mem_filter]
      tauto)
  have hR := Finset.sum_comm' (s := T.powersetCard (m + 1)) (t := fun R => R) (t' := T)
    (s' := fun e => (T.powersetCard (m + 1)).filter (fun R => e ∈ R)) (f := fun R e => f R)
    (by
      intro R e
      simp only [Finset.mem_filter, Finset.mem_powersetCard]
      constructor
      · rintro ⟨hRT, heR⟩; exact ⟨⟨hRT, heR⟩, (hRT.1) heR⟩
      · rintro ⟨⟨hRT, heR⟩, _⟩; exact ⟨hRT, heR⟩)
  rw [hL, hR]
  apply Finset.sum_congr rfl
  intro e he
  apply Finset.sum_nbij' (fun S => insert e S) (fun R => R.erase e)
  · intro S hS
    simp only [Finset.mem_filter, Finset.mem_powersetCard] at hS ⊢
    obtain ⟨⟨hST, hSc⟩, heS⟩ := hS
    refine ⟨⟨?_, ?_⟩, Finset.mem_insert_self _ _⟩
    · exact Finset.insert_subset he hST
    · rw [Finset.card_insert_of_notMem heS, hSc]
  · intro R hR
    simp only [Finset.mem_filter, Finset.mem_powersetCard] at hR ⊢
    obtain ⟨⟨hRT, hRc⟩, heR⟩ := hR
    refine ⟨⟨(Finset.erase_subset _ _).trans hRT, ?_⟩, Finset.notMem_erase _ _⟩
    rw [Finset.card_erase_of_mem heR, hRc]; rfl
  · intro S hS
    simp only [Finset.mem_filter] at hS
    exact Finset.erase_insert hS.2
  · intro R hR
    simp only [Finset.mem_filter] at hR
    exact Finset.insert_erase hR.2
  · intro S hS
    rfl

/-- **Chain rule for subset averages.** -/
theorem avgSub_succ (f : Finset ι → ℝ) (T : Finset ι) {m : ℕ} (hm : m < T.card) :
    avgSub f T (m + 1) = avgSub f T m + condAvg f T m := by
  have hN : (0 : ℝ) < (T.card : ℝ) - m := by
    have : (m : ℝ) < T.card := by exact_mod_cast hm
    linarith
  have hc0 : (0 : ℝ) < (T.card.choose m : ℝ) := by exact_mod_cast Nat.choose_pos hm.le
  have hc1 : (0 : ℝ) < (T.card.choose (m + 1) : ℝ) := by exact_mod_cast Nat.choose_pos hm
  have hrel : (T.card.choose (m + 1) : ℝ) * ((m : ℝ) + 1)
      = (T.card.choose m : ℝ) * ((T.card : ℝ) - m) := by
    have := Nat.choose_succ_right_eq T.card m
    have e : ((T.card - m : ℕ) : ℝ) = (T.card : ℝ) - m := Nat.cast_sub hm.le
    rw [← e]; exact_mod_cast this
  have hsub : ∀ S ∈ T.powersetCard m, ∑ e ∈ T \ S, f S = ((T.card : ℝ) - m) * f S := by
    intro S hS
    have hST := Finset.mem_powersetCard.mp hS
    rw [Finset.sum_const, Finset.card_sdiff_of_subset hST.1, hST.2, nsmul_eq_mul, Nat.cast_sub hm.le]
  have hnum : ∑ S ∈ T.powersetCard m, ∑ e ∈ T \ S, (f (insert e S) - f S)
      = ((m : ℝ) + 1) * ∑ R ∈ T.powersetCard (m + 1), f R
        - ((T.card : ℝ) - m) * ∑ S ∈ T.powersetCard m, f S := by
    simp only [Finset.sum_sub_distrib]
    rw [sum_pairs, Finset.sum_congr rfl hsub, ← Finset.mul_sum]
  unfold condAvg avgSub
  rw [hnum]
  have hmm : (0 : ℝ) < (m : ℝ) + 1 := by positivity
  have hc1' : (T.card.choose (m + 1) : ℝ)
      = (T.card.choose m : ℝ) * ((T.card : ℝ) - m) / ((m : ℝ) + 1) := by
    rw [eq_div_iff hmm.ne']; exact hrel
  rw [hc1']
  field_simp
  ring

end UCFormal
