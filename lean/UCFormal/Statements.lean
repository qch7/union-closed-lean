module

public import Mathlib

@[expose] public section

/-!
# Statements for the Frankl union-closed sets problem (CP19 target)

REVIEW CHECKLIST (human): the definitions below must be faithful to the textbook notions.
This file contains only definitions and sanity lemmas, no proof of the claimed bound; the headline
statement `Thm48Claim` is proved as `UCFormal.thm48` in `Thm48.lean`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

/-- A finite family of subsets of `Fin n` is union-closed. -/
def UnionClosed (F : Finset (Finset (Fin n))) : Prop :=
  ∀ A ∈ F, ∀ B ∈ F, A ∪ B ∈ F

/-- Frequency of the element `i` in the family `F`: the fraction of members containing `i`. -/
noncomputable def freq (F : Finset (Finset (Fin n))) (i : Fin n) : ℝ :=
  ((F.filter (fun A => i ∈ A)).card : ℝ) / F.card

/-- Frankl's conjecture: some element lies in at least half of the sets. -/
def FranklConjecture : Prop :=
  ∀ (n : ℕ) (F : Finset (Finset (Fin n))), UnionClosed F → F.Nonempty → F ≠ {∅} →
    ∃ i : Fin n, (1 / 2 : ℝ) ≤ freq F i

/-- The headline claim of Checkpoint 19 (proved as `UCFormal.thm48` in `Thm48.lean`). -/
def Thm48Claim : Prop :=
  ∀ (n : ℕ) (F : Finset (Finset (Fin n))), UnionClosed F → 2 ≤ F.card →
    ∃ i : Fin n, (383180000 / 1000000000 : ℝ) ≤ freq F i

/-! ### Sanity lemmas (must be provable, otherwise the definitions are wrong) -/

/-- The power set is union-closed. -/
lemma unionClosed_univ : UnionClosed (Finset.univ : Finset (Finset (Fin n))) := by
  intro A _ B _; exact Finset.mem_univ _

/-- In the full power set of `Fin n` (`n ≥ 1`), element `0` has frequency exactly `1/2`. -/
lemma freq_univ (n : ℕ) :
    freq (Finset.univ : Finset (Finset (Fin (n + 1)))) 0 = 1 / 2 := by
  have hb : ((Finset.univ : Finset (Finset (Fin (n + 1)))).filter (fun A => (0 : Fin (n + 1)) ∈ A)).card
      = ((Finset.univ : Finset (Finset (Fin (n + 1)))).filter (fun A => ¬ (0 : Fin (n + 1)) ∈ A)).card := by
    apply Finset.card_nbij' (fun A => A.erase 0) (fun A => insert 0 A)
    · intro A _; simp
    · intro A _; simp
    · intro A hA
      exact Finset.insert_erase (by simpa using hA)
    · intro A hA
      exact Finset.erase_insert (by simpa using hA)
  have hs := Finset.card_filter_add_card_filter_not
    (s := (Finset.univ : Finset (Finset (Fin (n + 1))))) (fun A => (0 : Fin (n + 1)) ∈ A)
  have hu : (Finset.univ : Finset (Finset (Fin (n + 1)))).card = 2 ^ (n + 1) := by simp
  rw [hu, ← hb] at hs
  unfold freq
  rw [hu]
  have h2 : (((Finset.univ : Finset (Finset (Fin (n + 1)))).filter (fun A => (0 : Fin (n + 1)) ∈ A)).card : ℝ)
      = 2 ^ n := by
    have : 2 * ((Finset.univ : Finset (Finset (Fin (n + 1)))).filter (fun A => (0 : Fin (n + 1)) ∈ A)).card
        = 2 ^ (n + 1) := by omega
    have h3 : ((Finset.univ : Finset (Finset (Fin (n + 1)))).filter (fun A => (0 : Fin (n + 1)) ∈ A)).card
        = 2 ^ n := by rw [pow_succ] at this; omega
    exact_mod_cast h3
  rw [h2]
  push_cast
  rw [pow_succ]
  field_simp

/-- `{∅, {0}}` is union-closed. -/
lemma unionClosed_pair : UnionClosed ({∅, {0}} : Finset (Finset (Fin 1))) := by
  intro A hA B hB
  simp only [Finset.mem_insert, Finset.mem_singleton] at hA hB ⊢
  rcases hA with rfl | rfl <;> rcases hB with rfl | rfl <;> simp

/-- In `{∅, {0}}` the element `0` has frequency `1/2`. -/
lemma freq_pair : freq ({∅, {0}} : Finset (Finset (Fin 1))) 0 = 1 / 2 := by
  have h1 : (({∅, {0}} : Finset (Finset (Fin 1))).filter (fun A => (0 : Fin 1) ∈ A)).card = 1 := by decide
  have h2 : ({∅, {0}} : Finset (Finset (Fin 1))).card = 2 := by decide
  unfold freq
  rw [h1, h2]
  norm_num

end UCFormal
