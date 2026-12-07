module

public import Mathlib

@[expose] public section

/-!
# The counting inequality behind strong subadditivity of entropy

Abstract setting: a finite set `F` of "outcomes" `a : α`; `gS, gU : α → β` are two observations with
`gU` finer than `gS` (`gU a = gU b → gS a = gS b`), and `x : α → Bool` is a further binary observation.

    cn1 g a = #{b ∈ F | g b = g a}             (class of `a` for `g`)
    cn2 g a = #{b ∈ F | g b = g a ∧ x b = x a} (class of `a` for `(g, x)`)

**Main inequality**:  `Σ_{a ∈ F}  cn2 gS a · cn1 gU a / (cn1 gS a · cn2 gU a)  ≤ |F|`.
-/

open Finset

namespace UCFormal

section ratio

variable {α β : Type*} [DecidableEq α] [DecidableEq β]

/-- class size of `a` for the observation `g` -/
def cn1 (F : Finset α) (g : α → β) (a : α) : ℕ := (F.filter fun b => g b = g a).card

/-- class size of `a` for the observation `(g, x)` -/
def cn2 (F : Finset α) (x : α → Bool) (g : α → β) (a : α) : ℕ :=
  (F.filter fun b => g b = g a ∧ x b = x a).card

lemma cn1_pos {F : Finset α} (g : α → β) {a : α} (ha : a ∈ F) : 0 < cn1 F g a :=
  Finset.card_pos.mpr ⟨a, by simp [ha]⟩

lemma cn2_pos {F : Finset α} (x : α → Bool) (g : α → β) {a : α} (ha : a ∈ F) : 0 < cn2 F x g a :=
  Finset.card_pos.mpr ⟨a, by simp [ha]⟩

/-- Inside one `(gS,x)`-class `C` of `b`, the sum `Σ_{a ∈ C} cn1 gU a / cn2 gU a` equals the total size of the
distinct `gU`-classes met by `C`, which is at most the size of the `gS`-class of `b`. -/
lemma T_le (F : Finset α) (gS gU : α → β) (x : α → Bool)
    (hSU : ∀ a b, gU a = gU b → gS a = gS b) {b : α} (hb : b ∈ F) :
    ∑ a ∈ F.filter (fun a => gS a = gS b ∧ x a = x b), ((cn1 F gU a : ℝ) / cn2 F x gU a)
      ≤ cn1 F gS b := by
  set C := F.filter (fun a => gS a = gS b ∧ x a = x b) with hC
  have hfib := Finset.sum_fiberwise_of_maps_to (s := C) (t := C.image gU) (g := gU)
    (fun a ha => Finset.mem_image_of_mem _ ha) (fun a => ((cn1 F gU a : ℝ) / cn2 F x gU a))
  rw [← hfib]
  -- value of each fibre
  have hin : ∀ u ∈ C.image gU,
      ∑ a ∈ C.filter (fun a => gU a = u), ((cn1 F gU a : ℝ) / cn2 F x gU a)
        = ((F.filter fun c => gU c = u).card : ℝ) := by
    intro u hu
    obtain ⟨a0, ha0C, ha0u⟩ := Finset.mem_image.mp hu
    have ha0F : a0 ∈ F := (Finset.mem_filter.mp ha0C).1
    have ha0S : gS a0 = gS b ∧ x a0 = x b := (Finset.mem_filter.mp ha0C).2
    -- the fibre equals the class {c ∈ F | gU c = u ∧ x c = x b}
    have hfibre : C.filter (fun a => gU a = u) = F.filter (fun c => gU c = u ∧ x c = x b) := by
      ext c
      simp only [hC, Finset.mem_filter]
      constructor
      · rintro ⟨⟨hcF, _, hcx⟩, hcu⟩; exact ⟨hcF, hcu, hcx⟩
      · rintro ⟨hcF, hcu, hcx⟩
        refine ⟨⟨hcF, ?_, hcx⟩, hcu⟩
        have : gS c = gS a0 := hSU c a0 (by rw [hcu, ha0u])
        rw [this, ha0S.1]
    have hd : 0 < (F.filter (fun c => gU c = u ∧ x c = x b)).card :=
      Finset.card_pos.mpr ⟨a0, by simp [ha0F, ha0u, ha0S.2]⟩
    have hterm : ∀ a ∈ C.filter (fun a => gU a = u),
        ((cn1 F gU a : ℝ) / cn2 F x gU a)
          = ((F.filter fun c => gU c = u).card : ℝ)
            / ((F.filter (fun c => gU c = u ∧ x c = x b)).card : ℝ) := by
      intro a ha
      have haC := (Finset.mem_filter.mp ha).1
      have hau := (Finset.mem_filter.mp ha).2
      have hax : x a = x b := (Finset.mem_filter.mp haC).2.2
      have e1 : cn1 F gU a = (F.filter fun c => gU c = u).card := by
        unfold cn1; rw [hau]
      have e2 : cn2 F x gU a = (F.filter (fun c => gU c = u ∧ x c = x b)).card := by
        unfold cn2; rw [hau, hax]
      rw [e1, e2]
    rw [Finset.sum_congr rfl hterm, Finset.sum_const, hfibre, nsmul_eq_mul]
    have hdr : ((F.filter (fun c => gU c = u ∧ x c = x b)).card : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
    field_simp
  rw [Finset.sum_congr rfl hin]
  -- the classes {c ∈ F | gU c = u}, u ∈ image, are disjoint and contained in the gS-class of b
  have hcard : ∑ u ∈ C.image gU, (F.filter fun c => gU c = u).card
      = (F.filter fun c => gU c ∈ C.image gU).card := by
    rw [Finset.card_eq_sum_card_fiberwise (f := gU) (t := C.image gU)
      (s := F.filter fun c => gU c ∈ C.image gU) (by intro c hc; exact (Finset.mem_filter.mp hc).2)]
    apply Finset.sum_congr rfl
    intro u hu
    congr 1
    ext c
    constructor
    · intro hc
      have h1 := Finset.mem_filter.mp hc
      exact Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨h1.1, h1.2 ▸ hu⟩, h1.2⟩
    · intro hc
      have h1 := Finset.mem_filter.mp hc
      have h2 := Finset.mem_filter.mp h1.1
      exact Finset.mem_filter.mpr ⟨h2.1, h1.2⟩
  have hle : (F.filter fun c => gU c ∈ C.image gU).card ≤ cn1 F gS b := by
    apply Finset.card_le_card
    intro c hc
    simp only [Finset.mem_filter] at hc ⊢
    refine ⟨hc.1, ?_⟩
    obtain ⟨a0, ha0C, ha0u⟩ := Finset.mem_image.mp hc.2
    have : gS c = gS a0 := hSU c a0 ha0u.symm
    rw [this]
    exact (Finset.mem_filter.mp ha0C).2.1
  rw [← Nat.cast_sum, hcard]
  exact_mod_cast hle

/-- **Main counting inequality.** -/
lemma ratio_sum_le (F : Finset α) (gS gU : α → β) (x : α → Bool)
    (hSU : ∀ a b, gU a = gU b → gS a = gS b) :
    ∑ a ∈ F, ((cn2 F x gS a : ℝ) * cn1 F gU a) / ((cn1 F gS a : ℝ) * cn2 F x gU a) ≤ F.card := by
  set w : α → ℝ := fun a => (cn1 F gU a : ℝ) / ((cn1 F gS a : ℝ) * cn2 F x gU a) with hw
  have e1 : ∀ a, ((cn2 F x gS a : ℝ) * cn1 F gU a) / ((cn1 F gS a : ℝ) * cn2 F x gU a)
      = (cn2 F x gS a : ℝ) * w a := by
    intro a; simp only [hw]; ring
  have e2 : ∀ a, (cn2 F x gS a : ℝ)
      = ∑ b ∈ F, (if gS b = gS a ∧ x b = x a then (1 : ℝ) else 0) := by
    intro a
    simp only [cn2, Finset.card_filter]
    push_cast; rfl
  have key : ∀ b ∈ F, ∑ a ∈ F, (if gS b = gS a ∧ x b = x a then (1 : ℝ) else 0) * w a ≤ 1 := by
    intro b hb
    have hpos : (0 : ℝ) < cn1 F gS b := by exact_mod_cast cn1_pos gS hb
    have s1 : ∑ a ∈ F, (if gS b = gS a ∧ x b = x a then (1 : ℝ) else 0) * w a
        = ∑ a ∈ F.filter (fun a => gS a = gS b ∧ x a = x b), w a := by
      rw [Finset.sum_filter]
      apply Finset.sum_congr rfl
      intro a _
      by_cases h : gS a = gS b ∧ x a = x b
      · have h' : gS b = gS a ∧ x b = x a := ⟨h.1.symm, h.2.symm⟩
        rw [if_pos h', if_pos h, one_mul]
      · have h' : ¬ (gS b = gS a ∧ x b = x a) := fun hh => h ⟨hh.1.symm, hh.2.symm⟩
        rw [if_neg h', if_neg h, zero_mul]
    rw [s1]
    have s2 : ∀ a ∈ F.filter (fun a => gS a = gS b ∧ x a = x b),
        w a = ((cn1 F gU a : ℝ) / cn2 F x gU a) / (cn1 F gS b) := by
      intro a ha
      have hgs : gS a = gS b := (Finset.mem_filter.mp ha).2.1
      have : cn1 F gS a = cn1 F gS b := by unfold cn1; rw [hgs]
      simp only [hw, this]
      have hq : (0 : ℝ) < cn2 F x gU a := by
        exact_mod_cast cn2_pos x gU (Finset.mem_filter.mp ha).1
      field_simp
    rw [Finset.sum_congr rfl s2, ← Finset.sum_div, div_le_one hpos]
    exact T_le F gS gU x hSU hb
  calc ∑ a ∈ F, ((cn2 F x gS a : ℝ) * cn1 F gU a) / ((cn1 F gS a : ℝ) * cn2 F x gU a)
      = ∑ a ∈ F, (cn2 F x gS a : ℝ) * w a := Finset.sum_congr rfl (fun a _ => e1 a)
    _ = ∑ a ∈ F, ∑ b ∈ F, (if gS b = gS a ∧ x b = x a then (1 : ℝ) else 0) * w a := by
        apply Finset.sum_congr rfl; intro a _
        rw [e2 a, Finset.sum_mul]
    _ = ∑ b ∈ F, ∑ a ∈ F, (if gS b = gS a ∧ x b = x a then (1 : ℝ) else 0) * w a :=
        Finset.sum_comm
    _ ≤ ∑ b ∈ F, (1 : ℝ) := Finset.sum_le_sum key
    _ = F.card := by simp

end ratio

end UCFormal
