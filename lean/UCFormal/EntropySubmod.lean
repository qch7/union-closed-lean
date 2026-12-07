module

public import Mathlib
public import UCFormal.Entropy
public import UCFormal.Ratio
public import UCFormal.Thm46

@[expose] public section

/-!
# Shannon entropy of coordinate subsets is a normalised monotone submodular set function
(strong subadditivity), i.e. `Submod (jointEnt F)` -- the hypothesis of the abstract Theorem 46.
No `sorry` in this file.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

lemma inter_insert_iff (B A S : Finset (Fin n)) (j : Fin n) :
    B ∩ insert j S = A ∩ insert j S ↔ (B ∩ S = A ∩ S ∧ (j ∈ B ↔ j ∈ A)) := by
  constructor
  · intro h
    refine ⟨?_, ?_⟩
    · ext x
      have hx := Finset.ext_iff.mp h x
      simp only [mem_inter, mem_insert] at hx ⊢
      constructor
      · rintro ⟨h1, h2⟩; exact ⟨(hx.mp ⟨h1, Or.inr h2⟩).1, h2⟩
      · rintro ⟨h1, h2⟩; exact ⟨(hx.mpr ⟨h1, Or.inr h2⟩).1, h2⟩
    · have hj := Finset.ext_iff.mp h j
      simpa using hj
  · rintro ⟨h1, h2⟩
    ext x
    simp only [mem_inter, mem_insert]
    constructor
    · rintro ⟨hxB, hx⟩
      rcases hx with rfl | hxS
      · exact ⟨h2.mp hxB, Or.inl rfl⟩
      · have := (Finset.ext_iff.mp h1 x).mp (mem_inter.mpr ⟨hxB, hxS⟩)
        exact ⟨(mem_inter.mp this).1, Or.inr hxS⟩
    · rintro ⟨hxA, hx⟩
      rcases hx with rfl | hxS
      · exact ⟨h2.mpr hxA, Or.inl rfl⟩
      · have := (Finset.ext_iff.mp h1 x).mpr (mem_inter.mpr ⟨hxA, hxS⟩)
        exact ⟨(mem_inter.mp this).1, Or.inr hxS⟩

/-- `cls` for the observation `A ∩ S` is `cn1`, and for `A ∩ insert j S` it is `cn2` with the bit `j ∈ A`. -/
lemma cls_eq_cn1 (F : Finset (Finset (Fin n))) (S A : Finset (Fin n)) :
    cls F S A = cn1 F (fun B => B ∩ S) A := rfl

lemma cls_insert_eq_cn2 (F : Finset (Finset (Fin n))) (S A : Finset (Fin n)) (j : Fin n) :
    cls F (insert j S) A = cn2 F (fun B => decide (j ∈ B)) (fun B => B ∩ S) A := by
  unfold cls cn2
  congr 1
  apply Finset.filter_congr
  intro B _
  rw [inter_insert_iff]
  simp [decide_eq_decide]

lemma Ent_eq {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (X : Finset (Fin n)) :
    Ent F X = Real.log F.card - (∑ A ∈ F, Real.log (cls F X A)) / F.card := by
  unfold Ent
  have hn : (0 : ℝ) < F.card := by exact_mod_cast hF.card_pos
  have : ∀ A ∈ F, Real.log ((F.card : ℝ) / cls F X A) = Real.log F.card - Real.log (cls F X A) := by
    intro A hA
    have hc : (0 : ℝ) < cls F X A := by exact_mod_cast cls_pos hA X
    exact Real.log_div hn.ne' hc.ne'
  rw [Finset.sum_congr rfl this, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  field_simp

/-- **Strong subadditivity** (nats). -/
theorem Ent_submod {F : Finset (Finset (Fin n))} (hF : F.Nonempty) {S U : Finset (Fin n)}
    (h : S ⊆ U) (j : Fin n) :
    Ent F (insert j U) - Ent F U ≤ Ent F (insert j S) - Ent F S := by
  have hn : (0 : ℝ) < F.card := by exact_mod_cast hF.card_pos
  rw [Ent_eq hF, Ent_eq hF, Ent_eq hF, Ent_eq hF]
  -- reduce to  Σ_A [L(Sj) - L(S) - L(Uj) + L(U)] ≤ 0
  have key : ∑ A ∈ F, (Real.log (cls F (insert j S) A) - Real.log (cls F S A)
      - Real.log (cls F (insert j U) A) + Real.log (cls F U A)) ≤ 0 := by
    set gS : Finset (Fin n) → Finset (Fin n) := fun B => B ∩ S
    set gU : Finset (Fin n) → Finset (Fin n) := fun B => B ∩ U
    set x : Finset (Fin n) → Bool := fun B => decide (j ∈ B)
    have hSU : ∀ a b, gU a = gU b → gS a = gS b := by
      intro a b hab
      simp only [gS, gU] at hab ⊢
      rw [inter_sub_eq h (X := a), inter_sub_eq h (X := b), hab]
    have hrat := ratio_sum_le F gS gU x hSU
    have pt : ∀ A ∈ F, Real.log (cls F (insert j S) A) - Real.log (cls F S A)
        - Real.log (cls F (insert j U) A) + Real.log (cls F U A)
        ≤ ((cn2 F x gS A : ℝ) * cn1 F gU A) / ((cn1 F gS A : ℝ) * cn2 F x gU A) - 1 := by
      intro A hA
      have p1 : (0 : ℝ) < cn1 F gS A := by exact_mod_cast cn1_pos gS hA
      have p2 : (0 : ℝ) < cn2 F x gS A := by exact_mod_cast cn2_pos x gS hA
      have p3 : (0 : ℝ) < cn1 F gU A := by exact_mod_cast cn1_pos gU hA
      have p4 : (0 : ℝ) < cn2 F x gU A := by exact_mod_cast cn2_pos x gU hA
      have e1 : cls F (insert j S) A = cn2 F x gS A := cls_insert_eq_cn2 F S A j
      have e2 : cls F S A = cn1 F gS A := rfl
      have e3 : cls F (insert j U) A = cn2 F x gU A := cls_insert_eq_cn2 F U A j
      have e4 : cls F U A = cn1 F gU A := rfl
      rw [e1, e2, e3, e4]
      have hpos : 0 < ((cn2 F x gS A : ℝ) * cn1 F gU A) / ((cn1 F gS A : ℝ) * cn2 F x gU A) := by positivity
      have := Real.log_le_sub_one_of_pos hpos
      rw [Real.log_div (by positivity) (by positivity), Real.log_mul p2.ne' p3.ne',
        Real.log_mul p1.ne' p4.ne'] at this
      linarith
    calc _ ≤ ∑ A ∈ F, (((cn2 F x gS A : ℝ) * cn1 F gU A) / ((cn1 F gS A : ℝ) * cn2 F x gU A) - 1) :=
          Finset.sum_le_sum pt
      _ = (∑ A ∈ F, ((cn2 F x gS A : ℝ) * cn1 F gU A) / ((cn1 F gS A : ℝ) * cn2 F x gU A))
            - F.card := by rw [Finset.sum_sub_distrib]; simp
      _ ≤ 0 := by linarith
  have hsum : (∑ A ∈ F, (Real.log (cls F (insert j S) A) - Real.log (cls F S A)
      - Real.log (cls F (insert j U) A) + Real.log (cls F U A)))
      = (∑ A ∈ F, Real.log (cls F (insert j S) A)) - (∑ A ∈ F, Real.log (cls F S A))
        - (∑ A ∈ F, Real.log (cls F (insert j U) A)) + (∑ A ∈ F, Real.log (cls F U A)) := by
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  rw [hsum] at key
  have : ((∑ A ∈ F, Real.log (cls F (insert j S) A)) - (∑ A ∈ F, Real.log (cls F S A))
        - (∑ A ∈ F, Real.log (cls F (insert j U) A)) + (∑ A ∈ F, Real.log (cls F U A))) / F.card ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg key hn.le
  have e : ∀ a b c d : ℝ, (a - b - c + d) / (F.card : ℝ) = a / F.card - b / F.card - c / F.card + d / F.card := by
    intro a b c d; ring
  rw [e] at this
  linarith

/-- `H(A_∅) = 0`, monotone, submodular: entropy of coordinate subsets is a `Submod` set function. -/
theorem submod_jointEnt {F : Finset (Finset (Fin n))} (hF : F.Nonempty) : Submod (jointEnt F) where
  empty := by simp [jointEnt, Ent_empty hF]
  mono := by
    intro S U h
    unfold jointEnt
    exact div_le_div_of_nonneg_right (Ent_mono hF h) (Real.log_pos (by norm_num)).le
  submod := by
    intro S U j h
    unfold jointEnt
    rw [← sub_div, ← sub_div]
    exact div_le_div_of_nonneg_right (Ent_submod hF h j) (Real.log_pos (by norm_num)).le

end UCFormal
