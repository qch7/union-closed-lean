module

public import UCFormal.PbComp
public import UCFormal.PcSound2

@[expose] public section

/-!
# Boundary soundness, part 1: the slope-form box test in eight atoms

`slopeLow_sound`: if the real coefficients `R` lie in the intervals `C` and the real atoms `z` in the box `Z`,
then `slopeLow C Z ≤ F_R(z) · 2^80`.  The algebra behind it is the exact telescoping identity for a
quadratic `F`: `F(z) = F(a) + Σ_k ∂_k F(w_k) (z_k − a_k)`, `w_k = (z_0..z_{k−1}, (z_k + a_k)/2, a_{k+1}..)`.
-/

open Finset Real UCFormal.FC

namespace UCFormal.PCC

def CMem8 (C : Coef) (R : RCoef) : Prop :=
  Mem C.c R.c ∧ (∀ k < 8, Mem (get C.a k) (R.a k)) ∧ ∀ k < 8, ∀ l < 8, Mem (get2 C.q k l) (R.q k l)

def LMem8 (l : List I) (f : ℕ → ℝ) : Prop := ∀ k < 8, Mem (get l k) (f k)

noncomputable def Fr8 (R : RCoef) (z : ℕ → ℝ) : ℝ :=
  R.c + (∑ k ∈ range 8, R.a k * z k
    + ∑ k ∈ range 8, ∑ l ∈ range 8, if k ≤ l then R.q k l * (z k * z l) else 0)

/-- `∂F/∂z_k` -/
noncomputable def FD8 (R : RCoef) (z : ℕ → ℝ) (k : ℕ) : ℝ := R.a k + ∑ l ∈ range 8, Mr R k l * z l

lemma sum8_mem {F : ℕ → I} {f : ℕ → ℝ} (h : ∀ k < 8, Mem (F k) (f k)) :
    Mem (sum8 F) (∑ k ∈ range 8, f k) :=
  (foldr_mem F f 8 zero 0 h mem_zero).congr (by ring)

lemma get_map8 (f : ℕ → I) {k : ℕ} (hk : k < 8) : get ((List.range 8).map f) k = f k := by
  unfold get
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hk]
  rfl

lemma mem_Mq8 {C : Coef} {R : RCoef} (hC : CMem8 C R) {k l : ℕ} (hk : k < 8) (hl : l < 8) :
    Mem (Mq C.q k l) (Mr R k l) := by
  obtain ⟨_, _, hq⟩ := hC
  unfold Mq Mr
  split_ifs with h1 h2
  · subst h1; exact mem_add (hq k hk k hk) (hq k hk k hk)
  · exact hq k hk l hl
  · exact hq l hl k hk

theorem Fval8_sound {C : Coef} {R : RCoef} (hC : CMem8 C R) {z : List I} {zr : ℕ → ℝ} (hz : LMem8 z zr) :
    Mem (Fval8 C z) (Fr8 R zr) := by
  obtain ⟨hc, ha, hq⟩ := hC
  unfold Fval8 Fr8
  refine mem_add hc (mem_add (sum8_mem fun k hk => mem_mul (ha k hk) (hz k hk))
    (sum8_mem fun k hk => sum8_mem fun l hl => ?_))
  split_ifs
  · exact mem_mul (hq k hk l hl) (mem_mul (hz k hk) (hz l hl))
  · exact mem_zero

theorem gradK_sound {C : Coef} {R : RCoef} (hC : CMem8 C R) {z : List I} {zr : ℕ → ℝ} (hz : LMem8 z zr)
    {k : ℕ} (hk : k < 8) : Mem (gradK C z k) (FD8 R zr k) :=
  mem_add (hC.2.1 k hk) (sum8_mem fun l hl => mem_mul (mem_Mq8 hC hk hl) (hz l hl))

/-! ## the telescoping identity -/

noncomputable def wR (z a : ℕ → ℝ) (k : ℕ) : ℕ → ℝ :=
  fun l => if l < k then z l else if l = k then (z l + a l) / 2 else a l

theorem slope_identity (R : RCoef) (z a : ℕ → ℝ) :
    Fr8 R z = Fr8 R a + ∑ k ∈ range 8, FD8 R (wR z a k) k * (z k - a k) := by
  simp only [Fr8, FD8, wR, Mr, Finset.sum_range_succ, Finset.sum_range_zero]
  norm_num
  ring

/-! ## interval facts -/

lemma ediv2_le (m : ℤ) : (((m / 2 : ℤ)) : ℝ) ≤ (m : ℝ) / 2 := by
  have h := Int.ediv_mul_le m (by norm_num : (2 : ℤ) ≠ 0)
  have : (((m / 2 : ℤ)) : ℝ) * 2 ≤ (m : ℝ) := by exact_mod_cast h
  linarith

lemma cdiv2_ge (m : ℤ) : (m : ℝ) / 2 ≤ ((cdiv m 2 : ℤ) : ℝ) := by
  unfold cdiv
  have h := ediv2_le (-m)
  push_cast at h ⊢
  linarith

lemma mem_halfHull {A Z : I} {a z : ℝ} (hA : Mem A a) (hZ : Mem Z z) : Mem (halfHull A Z) ((z + a) / 2) := by
  obtain ⟨a1, a2⟩ := hA
  obtain ⟨z1, z2⟩ := hZ
  have l := ediv2_le (A.1 + Z.1)
  have u := cdiv2_ge (A.2 + Z.2)
  push_cast at l u
  unfold halfHull
  constructor
  · simp only; nlinarith
  · simp only; nlinarith

lemma mem_point (p : ℤ) : Mem (p, p) ((p : ℝ) / O) := by
  have := O_pos
  constructor <;> simp only <;> rw [div_mul_cancel₀ _ this.ne']

lemma anchor_point (D Z : I) : (anchor D Z).1 = (anchor D Z).2 := by
  unfold anchor; split_ifs <;> rfl

/-! ## soundness of `slopeLow` -/

theorem slopeLow_sound {C : Coef} {R : RCoef} (hC : CMem8 C R) {Z : List I} {z : ℕ → ℝ} (hz : LMem8 Z z) :
    ((slopeLow C Z : ℤ) : ℝ) ≤ Fr8 R z * O := by
  set A := (List.range 8).map fun k => anchor (gradK C Z k) (get Z k) with hA
  set a : ℕ → ℝ := fun k => (((get A k).1 : ℤ) : ℝ) / O with ha
  have hAm : LMem8 A a := by
    intro k hk
    have e : get A k = ((get A k).1, (get A k).1) := by
      rw [hA, get_map8 _ hk]
      exact Prod.ext rfl (anchor_point _ _).symm
    rw [e]; exact mem_point _
  have hw : ∀ k < 8, LMem8 (wvec Z A k) (wR z a k) := by
    intro k _ l hl
    unfold wvec wR
    rw [get_map8 _ hl]
    split_ifs
    · exact hz l hl
    · subst l; exact mem_halfHull (hAm k hl) (hz k hl)
    · exact hAm l hl
  have hsum : Mem (sum8 fun k => mul (gradK C (wvec Z A k) k) (sub (get Z k) (get A k)))
      (∑ k ∈ range 8, FD8 R (wR z a k) k * (z k - a k)) :=
    sum8_mem fun k hk => mem_mul (gradK_sound hC (hw k hk) hk) (mem_sub (hz k hk) (hAm k hk))
  have htot := mem_add (Fval8_sound hC hAm) hsum
  rw [← slope_identity] at htot
  exact htot.1

theorem slopeLow_nonneg {C : Coef} {R : RCoef} (hC : CMem8 C R) {Z : List I} {z : ℕ → ℝ} (hz : LMem8 Z z)
    (h : 0 ≤ slopeLow C Z) : 0 ≤ Fr8 R z := by
  have h1 := slopeLow_sound hC hz
  have h2 : (0 : ℝ) ≤ ((slopeLow C Z : ℤ) : ℝ) := by exact_mod_cast h
  have := O_pos
  nlinarith

theorem passAny_sound {Cs : List Coef} {Z : List I} {z : ℕ → ℝ} {G : ℝ} (h : passAny Cs Z = true)
    (hall : ∀ C ∈ Cs, ∃ R, CMem8 C R ∧ LMem8 Z z ∧ Fr8 R z ≤ G) : 0 ≤ G := by
  unfold passAny at h
  obtain ⟨C, hC, hp⟩ := List.any_eq_true.mp h
  obtain ⟨R, hR, hZ, hle⟩ := hall C hC
  exact (slopeLow_nonneg hR hZ (by simpa using hp)).trans hle

end UCFormal.PCC
