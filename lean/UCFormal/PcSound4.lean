module

public import UCFormal.PcSound3

@[expose] public section

/-!
# Soundness of `PcComp` (part 4: second-order Taylor bound, one box in centre/radius form)
-/

open Finset Real Set UCFormal.FC

namespace UCFormal.PCC

/-! ## one-dimensional lemmas -/

lemma contOn_of_deriv {f f1 : ℝ → ℝ} {s : Set ℝ} (h : ∀ t ∈ s, HasDerivAt f (f1 t) t) :
    ContinuousOn f s := fun t ht => (h t ht).continuousAt.continuousWithinAt

/-- `f(α) ≥ f(0) + f'(0) α − K α²/2` for `α ≥ 0` -/
lemma taylor_pos {f f1 f2 : ℝ → ℝ} {α K : ℝ} (hα : 0 ≤ α)
    (hf : ∀ t ∈ Icc 0 α, HasDerivAt f (f1 t) t) (hf1 : ∀ t ∈ Icc 0 α, HasDerivAt f1 (f2 t) t)
    (hK : ∀ t ∈ Icc 0 α, |f2 t| ≤ K) : f 0 + f1 0 * α - K * α ^ 2 / 2 ≤ f α := by
  rcases hα.eq_or_lt with h0 | hpos
  · subst h0; simp
  set g : ℝ → ℝ := fun t => f t - f1 0 * t + K * t ^ 2 / 2 with hg
  have hgd : ∀ t ∈ Icc 0 α, HasDerivAt g (f1 t - f1 0 + K * t) t := by
    intro t ht
    have h2 : HasDerivAt (fun s => f1 0 * s) (f1 0) t := by
      simpa using (hasDerivAt_id t).const_mul (f1 0)
    have h3 : HasDerivAt (fun s => K * s ^ 2 / 2) (K * t) t := by
      have := ((hasDerivAt_pow 2 t).const_mul K).div_const 2
      refine this.congr_deriv ?_
      norm_num; ring
    exact ((hf t ht).sub h2).add h3
  obtain ⟨c, hc, hcs⟩ := exists_hasDerivAt_eq_slope g (fun t => f1 t - f1 0 + K * t) hpos
    (contOn_of_deriv hgd) (fun t ht => hgd t (Ioo_subset_Icc_self ht))
  have hc0 : 0 < c := hc.1
  have hcα : c ≤ α := hc.2.le
  -- f1 c − f1 0 ≥ −K c
  obtain ⟨d, hd, hds⟩ := exists_hasDerivAt_eq_slope f1 f2 hc0
    (contOn_of_deriv fun t ht => hf1 t ⟨ht.1, ht.2.trans hcα⟩)
    (fun t ht => hf1 t ⟨ht.1.le, ht.2.le.trans hcα⟩)
  have hKd := hK d ⟨hd.1.le, hd.2.le.trans hcα⟩
  have e1 : f1 c - f1 0 = f2 d * c := by rw [hds, sub_zero]; field_simp
  have b1 : -K * c ≤ f1 c - f1 0 := by
    rw [e1]; have := neg_abs_le (f2 d); nlinarith
  have pos : 0 ≤ f1 c - f1 0 + K * c := by linarith
  have e2 : g α - g 0 = (f1 c - f1 0 + K * c) * α := by
    rw [hcs, sub_zero]; field_simp
  have : 0 ≤ g α - g 0 := by rw [e2]; exact mul_nonneg pos hpos.le
  simp only [hg] at this
  nlinarith

lemma hd_negcomp {f : ℝ → ℝ} {f' t : ℝ} (h : HasDerivAt f f' (-t)) :
    HasDerivAt (fun s => f (-s)) (-f') t := by
  have := h.comp t (hasDerivAt_neg t)
  exact this.congr_deriv (by ring)

/-- the same for any sign of `α` -/
lemma taylor_lower {f f1 f2 : ℝ → ℝ} {α K : ℝ}
    (hf : ∀ t, |t| ≤ |α| → HasDerivAt f (f1 t) t) (hf1 : ∀ t, |t| ≤ |α| → HasDerivAt f1 (f2 t) t)
    (hK : ∀ t, |t| ≤ |α| → |f2 t| ≤ K) : f 0 + f1 0 * α - K * α ^ 2 / 2 ≤ f α := by
  rcases le_or_gt 0 α with hα | hα
  · have sub : ∀ t ∈ Icc 0 α, |t| ≤ |α| := fun t ht => by
      rw [abs_of_nonneg ht.1, abs_of_nonneg hα]; exact ht.2
    exact taylor_pos hα (fun t ht => hf t (sub t ht)) (fun t ht => hf1 t (sub t ht)) (fun t ht => hK t (sub t ht))
  · have sub : ∀ t ∈ Icc 0 (-α), |-t| ≤ |α| := fun t ht => by
      rw [abs_neg, abs_of_nonneg ht.1, abs_of_neg hα]; exact ht.2
    have h := taylor_pos (f := fun t => f (-t)) (f1 := fun t => -f1 (-t)) (f2 := fun t => f2 (-t))
      (α := -α) (K := K) (by linarith)
      (fun t ht => hd_negcomp (hf (-t) (sub t ht)))
      (fun t ht => (hd_negcomp (hf1 (-t) (sub t ht))).neg.congr_deriv (neg_neg _))
      (fun t ht => hK (-t) (sub t ht))
    simp only [neg_neg, neg_zero] at h
    nlinarith

/-- mean value bound `|f α − f 0| ≤ K |α|` -/
lemma mvt_abs {f f1 : ℝ → ℝ} {α K : ℝ}
    (hf : ∀ t, |t| ≤ |α| → HasDerivAt f (f1 t) t) (hK : ∀ t, |t| ≤ |α| → |f1 t| ≤ K) :
    |f α - f 0| ≤ K * |α| := by
  rcases lt_trichotomy α 0 with hα | hα | hα
  · obtain ⟨c, hc, hcs⟩ := exists_hasDerivAt_eq_slope f f1 hα
      (contOn_of_deriv fun t ht => hf t (by rw [abs_le, abs_of_neg hα]; constructor <;> linarith [ht.1, ht.2]))
      (fun t ht => hf t (by rw [abs_le, abs_of_neg hα]; constructor <;> linarith [ht.1, ht.2]))
    have hKc := hK c (by rw [abs_le, abs_of_neg hα]; constructor <;> linarith [hc.1, hc.2])
    have e : f 0 - f α = f1 c * (0 - α) := by rw [hcs]; field_simp
    rw [abs_sub_comm, e, abs_mul, abs_of_neg hα]
    have : |0 - α| = -α := by rw [zero_sub, abs_neg, abs_of_neg hα]
    rw [this]; exact mul_le_mul_of_nonneg_right hKc (by linarith)
  · subst hα; simp
  · obtain ⟨c, hc, hcs⟩ := exists_hasDerivAt_eq_slope f f1 hα
      (contOn_of_deriv fun t ht => hf t (by rw [abs_le, abs_of_pos hα]; constructor <;> linarith [ht.1, ht.2]))
      (fun t ht => hf t (by rw [abs_le, abs_of_pos hα]; constructor <;> linarith [ht.1, ht.2]))
    have hKc := hK c (by rw [abs_le, abs_of_pos hα]; constructor <;> linarith [hc.1, hc.2])
    have e : f α - f 0 = f1 c * (α - 0) := by rw [hcs]; field_simp
    rw [e, abs_mul, sub_zero, abs_of_pos hα]
    exact mul_le_mul_of_nonneg_right hKc hα.le

/-! ## two dimensions -/

theorem taylor2d {g : ℝ → ℝ → ℝ} {gu guu guv : ℝ → ℝ} {gv gvv : ℝ → ℝ → ℝ}
    {ru rv Kuu Kuv Kvv α β : ℝ} (hα : |α| ≤ ru) (hβ : |β| ≤ rv)
    (h1 : ∀ t, |t| ≤ ru → HasDerivAt (fun s => g s 0) (gu t) t)
    (h2 : ∀ t, |t| ≤ ru → HasDerivAt gu (guu t) t)
    (h3 : ∀ t, |t| ≤ ru → |guu t| ≤ Kuu)
    (h4 : ∀ a, |a| ≤ ru → ∀ t, |t| ≤ rv → HasDerivAt (g a) (gv a t) t)
    (h5 : ∀ a, |a| ≤ ru → ∀ t, |t| ≤ rv → HasDerivAt (gv a) (gvv a t) t)
    (h6 : ∀ a, |a| ≤ ru → ∀ t, |t| ≤ rv → |gvv a t| ≤ Kvv)
    (h7 : ∀ t, |t| ≤ ru → HasDerivAt (fun s => gv s 0) (guv t) t)
    (h8 : ∀ t, |t| ≤ ru → |guv t| ≤ Kuv) :
    g 0 0 - |gu 0| * ru - |gv 0 0| * rv - Kuv * ru * rv - Kuu * ru ^ 2 / 2 - Kvv * rv ^ 2 / 2
      ≤ g α β := by
  have ru0 : 0 ≤ ru := (abs_nonneg α).trans hα
  have rv0 : 0 ≤ rv := (abs_nonneg β).trans hβ
  have Kuu0 : 0 ≤ Kuu := (abs_nonneg _).trans (h3 0 (by simpa using ru0))
  have Kvv0 : 0 ≤ Kvv := (abs_nonneg _).trans (h6 0 (by simpa using ru0) 0 (by simpa using rv0))
  have Kuv0 : 0 ≤ Kuv := (abs_nonneg _).trans (h8 0 (by simpa using ru0))
  have A := taylor_lower (f := fun s => g s 0) (f1 := gu) (f2 := guu) (α := α) (K := Kuu)
    (fun t ht => h1 t (ht.trans hα)) (fun t ht => h2 t (ht.trans hα)) (fun t ht => h3 t (ht.trans hα))
  have B := taylor_lower (f := g α) (f1 := gv α) (f2 := gvv α) (α := β) (K := Kvv)
    (fun t ht => h4 α hα t (ht.trans hβ)) (fun t ht => h5 α hα t (ht.trans hβ))
    (fun t ht => h6 α hα t (ht.trans hβ))
  have C := mvt_abs (f := fun s => gv s 0) (f1 := guv) (α := α) (K := Kuv)
    (fun t ht => h7 t (ht.trans hα)) (fun t ht => h8 t (ht.trans hα))
  -- assemble
  have a1 : -(|gu 0| * ru) ≤ gu 0 * α := by
    have := neg_abs_le (gu 0 * α); rw [abs_mul] at this
    nlinarith [mul_le_mul_of_nonneg_left hα (abs_nonneg (gu 0))]
  have a2 : -(|gv 0 0| * rv) ≤ gv 0 0 * β := by
    have := neg_abs_le (gv 0 0 * β); rw [abs_mul] at this
    nlinarith [mul_le_mul_of_nonneg_left hβ (abs_nonneg (gv 0 0))]
  have a3 : -(Kuv * ru * rv) ≤ (gv α 0 - gv 0 0) * β := by
    have h := neg_abs_le ((gv α 0 - gv 0 0) * β); rw [abs_mul] at h
    have : |gv α 0 - gv 0 0| * |β| ≤ Kuv * ru * rv := by
      calc |gv α 0 - gv 0 0| * |β| ≤ (Kuv * |α|) * |β| := mul_le_mul_of_nonneg_right C (abs_nonneg _)
        _ ≤ (Kuv * ru) * rv := mul_le_mul (mul_le_mul_of_nonneg_left hα Kuv0) hβ (abs_nonneg _)
            (mul_nonneg Kuv0 ru0)
    linarith
  have a4 : Kuu * α ^ 2 ≤ Kuu * ru ^ 2 := by
    apply mul_le_mul_of_nonneg_left _ Kuu0
    rw [← sq_abs α]; exact pow_le_pow_left₀ (abs_nonneg _) hα 2
  have a5 : Kvv * β ^ 2 ≤ Kvv * rv ^ 2 := by
    apply mul_le_mul_of_nonneg_left _ Kvv0
    rw [← sq_abs β]; exact pow_le_pow_left₀ (abs_nonneg _) hβ 2
  nlinarith

end UCFormal.PCC
