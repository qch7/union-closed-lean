module

public import Mathlib
public import UCFormal.Thm46

@[expose] public section

/-!
# Joint entropy of coordinate subsets under the uniform measure on a finite family

For `F : Finset (Finset (Fin n))` (nonempty) and `S : Finset (Fin n)`, the class of `A ∈ F` for `S` is
`{B ∈ F | B ∩ S = A ∩ S}` with cardinality `cls F S A`.  The joint entropy (in nats) of the coordinates `S` of a
uniformly random member of `F` is
    `Ent F S = (1/|F|) Σ_{A ∈ F} log(|F| / cls F S A)`,
and in bits `jointEnt F S = Ent F S / log 2`.  This is exactly `H(A_S)`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

/-- size of the `S`-class of `A` in `F` -/
def cls (F : Finset (Finset (Fin n))) (S A : Finset (Fin n)) : ℕ :=
  (F.filter fun B => B ∩ S = A ∩ S).card

/-- joint entropy in nats -/
noncomputable def Ent (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) : ℝ :=
  (∑ A ∈ F, Real.log ((F.card : ℝ) / cls F S A)) / F.card

/-- joint entropy in bits -/
noncomputable def jointEnt (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) : ℝ :=
  Ent F S / Real.log 2

lemma cls_pos {F : Finset (Finset (Fin n))} {A : Finset (Fin n)} (hA : A ∈ F) (S : Finset (Fin n)) :
    0 < cls F S A :=
  Finset.card_pos.mpr ⟨A, by simp [hA]⟩

lemma cls_le_card (F : Finset (Finset (Fin n))) (S A : Finset (Fin n)) : cls F S A ≤ F.card :=
  Finset.card_filter_le _ _

/-- a finer class is smaller -/
lemma inter_sub_eq {X S U : Finset (Fin n)} (h : S ⊆ U) : X ∩ S = (X ∩ U) ∩ S := by
  ext x
  simp only [mem_inter]
  constructor
  · intro hx; exact ⟨⟨hx.1, h hx.2⟩, hx.2⟩
  · intro hx; exact ⟨hx.1.1, hx.2⟩

lemma cls_anti {F : Finset (Finset (Fin n))} {S U : Finset (Fin n)} (h : S ⊆ U) (A : Finset (Fin n)) :
    cls F U A ≤ cls F S A := by
  apply Finset.card_le_card
  intro B hB
  simp only [mem_filter] at hB ⊢
  refine ⟨hB.1, ?_⟩
  rw [inter_sub_eq h, hB.2, ← inter_sub_eq h]

lemma Ent_empty {F : Finset (Finset (Fin n))} (hF : F.Nonempty) : Ent F ∅ = 0 := by
  unfold Ent
  have : ∀ A ∈ F, Real.log ((F.card : ℝ) / cls F ∅ A) = 0 := by
    intro A _
    have : cls F ∅ A = F.card := by simp [cls]
    rw [this, div_self (by exact_mod_cast hF.card_pos.ne')]; simp
  rw [Finset.sum_eq_zero this]; simp

lemma Ent_mono {F : Finset (Finset (Fin n))} (hF : F.Nonempty) {S U : Finset (Fin n)} (h : S ⊆ U) :
    Ent F S ≤ Ent F U := by
  unfold Ent
  have hn : (0 : ℝ) < F.card := by exact_mod_cast hF.card_pos
  apply div_le_div_of_nonneg_right _ hn.le
  apply Finset.sum_le_sum
  intro A hA
  have h1 : (0 : ℝ) < cls F U A := by exact_mod_cast cls_pos hA U
  have h2 : (cls F U A : ℝ) ≤ cls F S A := by exact_mod_cast cls_anti h A
  apply Real.log_le_log (div_pos hn (lt_of_lt_of_le h1 h2))
  exact div_le_div_of_nonneg_left hn.le h1 h2

lemma Ent_nonneg {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (S : Finset (Fin n)) : 0 ≤ Ent F S := by
  rw [← Ent_empty hF]; exact Ent_mono hF (Finset.empty_subset S)

end UCFormal
