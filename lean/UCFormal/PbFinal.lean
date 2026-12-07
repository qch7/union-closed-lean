module

public import UCFormal.PbSound6
public import UCFormal.PbAll
public import UCFormal.PcSplit
public import UCFormal.PcPsdCheck

@[expose] public section

/-! # Final assembly of `PointwiseCerts`

The boundary cells (cell `0` in `x`, cell `43` in `y`, the corners) come from the kernel checks
`bdry_tasks` and the soundness theorems `taskR_sound` / `taskD_sound` / `corner_sound`.
The interior `[g_1, g_43]` is the hypothesis `InteriorOK`, discharged by `interior_all` (PcFinal)
in `Thm48.lean`; keeping it a hypothesis here lets this file build without the heavy `PcRun_*`. -/

open Finset Real UCFormal.FC UCFormal.PC

namespace UCFormal.PCC

/-! ## Decoding the boundary task table -/

lemma bdry_at {nm w u : ℕ} (hnm : nm < 4) (hw : w = 1 ∨ w = 2) (hu : u < 87) :
    ∃ T, taskK (nm * 174 + (w - 1) * 87 + u) T = true := by
  have := bdry_tasks (nm * 174 + (w - 1) * 87 + u) (by omega)
  rw [Nat.zero_add] at this
  exact this

lemma decR0 {nm w j : ℕ} (hnm : nm < 4) (hw : w = 1 ∨ w = 2) (hj1 : 1 ≤ j) (hj2 : j ≤ 43) :
    ∃ T, taskR nm w 0 j T = true := by
  obtain ⟨T, hT⟩ := bdry_at (u := j - 1) hnm hw (by omega)
  refine ⟨T, ?_⟩
  generalize hk : nm * 174 + (w - 1) * 87 + (j - 1) = k at hT
  unfold taskK at hT
  rw [if_pos (by omega), show k / 174 = nm by omega, show k / 87 % 2 + 1 = w by omega,
    show k % 87 + 1 = j by omega] at hT
  exact hT

lemma decR43 {nm w i : ℕ} (hnm : nm < 4) (hw : w = 1 ∨ w = 2) (hi1 : 1 ≤ i) (hi2 : i ≤ 42) :
    ∃ T, taskR nm w i 43 T = true := by
  obtain ⟨T, hT⟩ := bdry_at (u := i + 42) hnm hw (by omega)
  refine ⟨T, ?_⟩
  generalize hk : nm * 174 + (w - 1) * 87 + (i + 42) = k at hT
  unfold taskK at hT
  rw [if_neg (by omega), if_pos (by omega), show k / 174 = nm by omega, show k / 87 % 2 + 1 = w by omega,
    show k % 87 - 42 = i by omega] at hT
  exact hT

lemma decD43 {nm w : ℕ} (hnm : nm < 4) (hw : w = 1 ∨ w = 2) : ∃ T, taskD nm w 43 T = true := by
  obtain ⟨T, hT⟩ := bdry_at (u := 85) hnm hw (by omega)
  refine ⟨T, ?_⟩
  generalize hk : nm * 174 + (w - 1) * 87 + 85 = k at hT
  unfold taskK at hT
  rw [if_neg (by omega), if_neg (by omega), if_pos (by omega), show k / 174 = nm by omega,
    show k / 87 % 2 + 1 = w by omega] at hT
  exact hT

lemma decB {nm w : ℕ} (hnm : nm < 4) (hw : w = 1 ∨ w = 2) :
    ∃ T, taskB nm w T = true ∨ taskD nm w 0 T = true := by
  obtain ⟨T, hT⟩ := bdry_at (u := 86) hnm hw (by omega)
  refine ⟨T, ?_⟩
  generalize hk : nm * 174 + (w - 1) * 87 + 86 = k at hT
  unfold taskK at hT
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), show k / 174 = nm by omega,
    show k / 87 % 2 + 1 = w by omega] at hT
  exact Bool.or_eq_true_iff.mp hT

/-! ## Nonnegativity of `Ge` on `0 ≤ x ≤ y ≤ 1` -/

/-- the interior claim (proved in `PcFinal.interior_all`) -/
def InteriorOK : Prop :=
  ∀ nm w : ℕ, nm < 4 → (w = 1 ∨ w = 2) → ∀ x y : ℝ, g 1 ≤ x → x ≤ y → y ≤ g 43 → 0 ≤ Ge nm w x y

lemma g44' : g (43 + 1) = 1 := g_44

theorem Ge_le (hI : InteriorOK) {nm w : ℕ} (hnm : nm < 4) (hw : w = 1 ∨ w = 2) {x y : ℝ}
    (hx0 : 0 ≤ x) (hxy : x ≤ y) (hy1 : y ≤ 1) : 0 ≤ Ge nm w x y := by
  have hy0 : 0 ≤ y := hx0.trans hxy
  have hx1 : x ≤ 1 := hxy.trans hy1
  have g1 : g 1 ≤ g 43 := g_mono (by norm_num) (by norm_num)
  by_cases hyc : y ≤ g 1
  · -- corner cell `(0,0)`
    obtain ⟨T, hB | hD⟩ := decB hnm hw
    · exact corner_sound hw hB hx0 hxy hyc
    · exact taskD_sound hw (i := 0) (by norm_num) hD (by rw [g_zero]; exact hx0) (hxy.trans hyc)
        (by rw [g_zero]; exact hy0) hyc hxy
  push_neg at hyc
  by_cases hxc : x ≤ g 1
  · -- column `x ∈ cell 0`, `y ∈ cell j ≥ 1`
    obtain ⟨sj0, sj1⟩ := cellOf_spec hy0 hy1
    have hj4 := cellOf_le y
    have hj1 : 1 ≤ cellOf y := by
      by_contra h
      have h0 : cellOf y = 0 := by omega
      rw [h0] at sj1
      exact absurd sj1 (not_le.mpr hyc)
    obtain ⟨T, hT⟩ := decR0 hnm hw hj1 hj4
    exact taskR_sound hw (i := 0) (by norm_num) hj4 hT (by rw [g_zero]; exact hx0) hxc sj0 sj1 hxy
  push_neg at hxc
  by_cases hyi : y ≤ g 43
  · exact hI nm w hnm hw x y hxc.le hxy hyi
  push_neg at hyi
  -- row `y ∈ cell 43`, `x ∈ cell i ≥ 1`
  obtain ⟨si0, si1⟩ := cellOf_spec hx0 hx1
  have hi4 := cellOf_le x
  have hi1 : 1 ≤ cellOf x := by
    by_contra h
    have h0 : cellOf x = 0 := by omega
    rw [h0] at si1
    exact absurd si1 (not_le.mpr hxc)
  have hy43 : y ≤ g (43 + 1) := hy1.trans_eq g44'.symm
  by_cases hi42 : cellOf x ≤ 42
  · obtain ⟨T, hT⟩ := decR43 hnm hw hi1 hi42
    exact taskR_sound hw hi4 (le_refl 43) hT si0 si1 hyi.le hy43 hxy
  · have h43 : cellOf x = 43 := by omega
    rw [h43] at si0 si1
    obtain ⟨T, hT⟩ := decD43 hnm hw
    exact taskD_sound hw (le_refl 43) hT si0 si1 hyi.le hy43 hxy

/-! ## Symmetry -/

lemma cP_psd : ∀ nm, PsdKernel (matF (cP nm))
  | 0 => Lfl_P_psd
  | 1 => cs_P_psd
  | 2 => gt_P_psd
  | _ + 3 => chi_P_psd

lemma cS_psd : ∀ nm, PsdKernel (matF (cS nm))
  | 0 => Lfl_S_psd
  | 1 => cs_S_psd
  | 2 => gt_S_psd
  | _ + 3 => chi_S_psd

lemma Rth_symm (θ x y : ℝ) : Rth θ x y = Rth θ y x := by
  unfold Rth
  rw [max_comm]
  congr 1
  ring

theorem Ge_symm (nm w : ℕ) (x y : ℝ) : Ge nm w x y = Ge nm w y x := by
  have hP := (cP_psd nm).1 x y
  have hS := (cS_psd nm).1 x y
  have hR0 := Rth_symm 0 x y
  have hR := Rth_symm thC x y
  unfold Ge G2e G1fun Qfun
  split_ifs <;> simp only [hP, hS, hR0, hR] <;> ring

theorem Ge_all (hI : InteriorOK) {nm w : ℕ} (hnm : nm < 4) (hw : w = 1 ∨ w = 2) {x y : ℝ}
    (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (hy0 : 0 ≤ y) (hy1 : y ≤ 1) : 0 ≤ Ge nm w x y := by
  rcases le_total x y with h | h
  · exact Ge_le hI hnm hw hx0 h hy1
  · rw [Ge_symm]
    exact Ge_le hI hnm hw hy0 h hx1

/-! ## Sign conditions on `w`, `v` -/

theorem cw_nonneg : ∀ nm, nm < 4 → allNonneg (cw nm) = true := by
  intro nm hnm
  interval_cases nm <;> decide +kernel

theorem cv_nonneg : ∀ nm, 2 ≤ nm → nm < 4 → allNonneg (cv nm) = true := by
  intro nm h1 h2
  interval_cases nm <;> decide +kernel

/-! ## `PointwiseCerts` -/

theorem pointwise_of_interior (hI : InteriorOK) : PointwiseCerts := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨matF (cP 0), matF (cS 0), vecF (cphi 0), vecF (cw 0), cP_psd 0, cS_psd 0,
      fun x h0 h1 => vecF_nonneg (cw_nonneg 0 (by norm_num)) h0 h1, fun x y h0 h1 h2 h3 => ⟨?_, ?_⟩⟩
    · exact Ge_all hI (nm := 0) (w := 1) (by norm_num) (by norm_num) h0 h1 h2 h3
    · exact Ge_all hI (nm := 0) (w := 2) (by norm_num) (by norm_num) h0 h1 h2 h3
  · refine ⟨matF (cP 1), matF (cS 1), vecF (cphi 1), vecF (cw 1), cP_psd 1, cS_psd 1,
      fun x h0 h1 => vecF_nonneg (cw_nonneg 1 (by norm_num)) h0 h1, fun x y h0 h1 h2 h3 => ⟨?_, ?_⟩⟩
    · exact Ge_all hI (nm := 1) (w := 1) (by norm_num) (by norm_num) h0 h1 h2 h3
    · exact Ge_all hI (nm := 1) (w := 2) (by norm_num) (by norm_num) h0 h1 h2 h3
  · refine ⟨matF (cP 2), matF (cS 2), vecF (cphi 2), vecF (cw 2), vecF (cv 2), cP_psd 2, cS_psd 2,
      fun x h0 h1 => vecF_nonneg (cw_nonneg 2 (by norm_num)) h0 h1,
      fun x h0 h1 => vecF_nonneg (cv_nonneg 2 (by norm_num) (by norm_num)) h0 h1,
      fun x y h0 h1 h2 h3 => ⟨?_, ?_⟩⟩
    · exact Ge_all hI (nm := 2) (w := 1) (by norm_num) (by norm_num) h0 h1 h2 h3
    · exact Ge_all hI (nm := 2) (w := 2) (by norm_num) (by norm_num) h0 h1 h2 h3
  · refine ⟨matF (cP 3), matF (cS 3), vecF (cphi 3), vecF (cw 3), vecF (cv 3), cP_psd 3, cS_psd 3,
      fun x h0 h1 => vecF_nonneg (cw_nonneg 3 (by norm_num)) h0 h1,
      fun x h0 h1 => vecF_nonneg (cv_nonneg 3 (by norm_num) (by norm_num)) h0 h1,
      fun x y h0 h1 h2 h3 => ⟨?_, ?_⟩⟩
    · exact Ge_all hI (nm := 3) (w := 1) (by norm_num) (by norm_num) h0 h1 h2 h3
    · exact Ge_all hI (nm := 3) (w := 2) (by norm_num) (by norm_num) h0 h1 h2 h3

end UCFormal.PCC
