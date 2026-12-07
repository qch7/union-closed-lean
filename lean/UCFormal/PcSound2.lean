module

public import UCFormal.PcSound1

@[expose] public section

/-!
# Soundness of `PcComp` (part 2: the quadratic form `F(z)`, its interval evaluation, chain rule)
-/

open Finset Real UCFormal.FC

namespace UCFormal.PCC

/-- real coefficients of `F(z) = c + Σ a_k z_k + Σ_{k ≤ l} q_kl z_k z_l` -/
structure RCoef where
  c : ℝ
  a : ℕ → ℝ
  q : ℕ → ℕ → ℝ

def CMem (C : Coef) (R : RCoef) : Prop :=
  Mem C.c R.c ∧ (∀ k < 6, Mem (get C.a k) (R.a k)) ∧ ∀ k < 6, ∀ l < 6, Mem (get2 C.q k l) (R.q k l)

noncomputable def Fr (R : RCoef) (z : ℕ → ℝ) : ℝ :=
  R.c + (∑ k ∈ range 6, R.a k * z k
    + ∑ k ∈ range 6, ∑ l ∈ range 6, if k ≤ l then R.q k l * (z k * z l) else 0)

noncomputable def Mr (R : RCoef) (k l : ℕ) : ℝ :=
  if k = l then R.q k k + R.q k k else if k < l then R.q k l else R.q l k

/-- `∂F/∂z_k` -/
noncomputable def FDr (R : RCoef) (z : ℕ → ℝ) (k : ℕ) : ℝ := R.a k + ∑ l ∈ range 6, Mr R k l * z l

noncomputable def D1r (Fk zu : ℕ → ℝ) : ℝ := ∑ k ∈ range 6, Fk k * zu k

noncomputable def D2r (R : RCoef) (Fk za zb zab : ℕ → ℝ) : ℝ :=
  ∑ k ∈ range 6, Fk k * zab k + ∑ k ∈ range 6, ∑ l ∈ range 6, Mr R k l * (za k * zb l)

/-! ## interval evaluation -/

lemma mem_Mq {C : Coef} {R : RCoef} (hC : CMem C R) {k l : ℕ} (hk : k < 6) (hl : l < 6) :
    Mem (Mq C.q k l) (Mr R k l) := by
  obtain ⟨_, _, hq⟩ := hC
  unfold Mq Mr
  split_ifs with h1 h2
  · subst h1; exact mem_add (hq k hk k hk) (hq k hk k hk)
  · exact hq k hk l hl
  · exact hq l hl k hk

theorem Fval_sound {C : Coef} {R : RCoef} (hC : CMem C R) {z : List I} {zr : ℕ → ℝ} (hz : LMem z zr) :
    Mem (Fval C z) (Fr R zr) := by
  obtain ⟨hc, ha, hq⟩ := hC
  unfold Fval Fr
  refine mem_add hc (mem_add (sum6_mem fun k hk => mem_mul (ha k hk) (hz k hk))
    (sum6_mem fun k hk => sum6_mem fun l hl => ?_))
  split_ifs
  · exact mem_mul (hq k hk l hl) (mem_mul (hz k hk) (hz l hl))
  · exact mem_zero

theorem Fgrad_sound {C : Coef} {R : RCoef} (hC : CMem C R) {z : List I} {zr : ℕ → ℝ} (hz : LMem z zr) :
    LMem (Fgrad C z) (FDr R zr) := by
  intro k hk
  unfold Fgrad
  rw [get_map _ hk]
  exact mem_add (hC.2.1 k hk) (sum6_mem fun l hl => mem_mul (mem_Mq hC hk hl) (hz l hl))

theorem der1_sound {Fk zu : List I} {fk u : ℕ → ℝ} (h1 : LMem Fk fk) (h2 : LMem zu u) :
    Mem (der1 Fk zu) (D1r fk u) :=
  sum6_mem fun k hk => mem_mul (h1 k hk) (h2 k hk)

theorem der2_sound {C : Coef} {R : RCoef} (hC : CMem C R) {Fk za zb zab : List I}
    {fk a b ab : ℕ → ℝ} (h1 : LMem Fk fk) (ha : LMem za a) (hb : LMem zb b) (hab : LMem zab ab) :
    Mem (der2 C Fk za zb zab) (D2r R fk a b ab) :=
  mem_add (sum6_mem fun k hk => mem_mul (h1 k hk) (hab k hk))
    (sum6_mem fun k hk => sum6_mem fun l hl => mem_mul (mem_Mq hC hk hl) (mem_mul (ha k hk) (hb l hl)))

/-! ## chain rule -/

theorem hasDerivAt_Fr (R : RCoef) {z : ℕ → ℝ → ℝ} {z' : ℕ → ℝ} {t : ℝ}
    (hz : ∀ k < 6, HasDerivAt (z k) (z' k) t) :
    HasDerivAt (fun s => Fr R (fun k => z k s)) (D1r (FDr R (fun k => z k t)) z') t := by
  have hz' : ∀ k ∈ range 6, HasDerivAt (z k) (z' k) t := fun k hk => hz k (Finset.mem_range.mp hk)
  have h1 : HasDerivAt (fun s => ∑ k ∈ range 6, R.a k * z k s) (∑ k ∈ range 6, R.a k * z' k) t :=
    HasDerivAt.fun_sum fun k hk => (hz' k hk).const_mul (R.a k)
  have h2 : HasDerivAt (fun s => ∑ k ∈ range 6, ∑ l ∈ range 6,
        if k ≤ l then R.q k l * (z k s * z l s) else 0)
      (∑ k ∈ range 6, ∑ l ∈ range 6,
        if k ≤ l then R.q k l * (z' k * z l t + z k t * z' l) else 0) t := by
    refine HasDerivAt.fun_sum fun k hk => HasDerivAt.fun_sum fun l hl => ?_
    split_ifs
    · exact ((hz' k hk).mul (hz' l hl)).const_mul _
    · exact hasDerivAt_const _ _
  have h := (h1.add h2).const_add R.c
  unfold Fr
  convert h using 1
  simp only [D1r, FDr, Mr, Finset.sum_range_succ, Finset.sum_range_zero]
  norm_num
  ring

/-- derivative of `Σ_k F_k(z) w_k` along a line -/
theorem hasDerivAt_D1 (R : RCoef) {z w : ℕ → ℝ → ℝ} {z' w' : ℕ → ℝ} {t : ℝ}
    (hz : ∀ k < 6, HasDerivAt (z k) (z' k) t) (hw : ∀ k < 6, HasDerivAt (w k) (w' k) t) :
    HasDerivAt (fun s => D1r (FDr R (fun k => z k s)) (fun k => w k s))
      (D2r R (FDr R (fun k => z k t)) z' (fun k => w k t) w') t := by
  have hz' : ∀ k ∈ range 6, HasDerivAt (z k) (z' k) t := fun k hk => hz k (Finset.mem_range.mp hk)
  have hw' : ∀ k ∈ range 6, HasDerivAt (w k) (w' k) t := fun k hk => hw k (Finset.mem_range.mp hk)
  have hF : ∀ k ∈ range 6, HasDerivAt (fun s => FDr R (fun j => z j s) k)
      (∑ l ∈ range 6, Mr R k l * z' l) t := by
    intro k _
    unfold FDr
    exact (HasDerivAt.fun_sum fun l hl => (hz' l hl).const_mul (Mr R k l)).const_add (R.a k)
  have h : HasDerivAt (fun s => ∑ k ∈ range 6, FDr R (fun j => z j s) k * w k s)
      (∑ k ∈ range 6, ((∑ l ∈ range 6, Mr R k l * z' l) * w k t + FDr R (fun j => z j t) k * w' k)) t :=
    HasDerivAt.fun_sum fun k hk => (hF k hk).mul (hw' k hk)
  unfold D1r
  convert h using 1
  simp only [D2r, Mr, Finset.sum_range_succ, Finset.sum_range_zero]
  norm_num
  ring

end UCFormal.PCC
