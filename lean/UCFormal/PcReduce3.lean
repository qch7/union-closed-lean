module

public import UCFormal.PcReduce2

@[expose] public section

/-!
# Reduction lemma, part 3: a successful kernel check of `mkTask` certifies the inequality on the cell pair

`task_sound`: if `chk (mkTask hgComp nm which i j) 0 0 0 f = true` (kernel computation from `PcData` only),
then `0 ≤ Ge nm which x y` for all `x ≤ y` with `x ∈ [g_i, g_{i+1}]`, `y ∈ [g_j, g_{j+1}]`.
No hypothesis about the task data remains: the coefficients and per-cell constants are computed in Lean.
-/

open Finset Real UCFormal.FC UCFormal.PC

namespace UCFormal.PCC

lemma get_toCoef (f : ℕ → I) {k : ℕ} (hk : k < 6) : get ((List.range 6).map f) k = f k := by
  simp [get, List.getD_eq_getElem?_getD, hk]

lemma CMem_toCoef {Q : Quad I} {Q' : Quad ℝ} (h : QRel Q Q') : CMem (toCoef Q) (toR Q') := by
  refine ⟨h.1, fun k hk => ?_, fun k hk l hl => ?_⟩
  · simp only [toCoef, toR]; rw [get_toCoef _ hk]; exact h.2.1 k
  · simp only [toCoef, toR, get2]
    have e1 : ((List.map (fun k => List.map (Q.q k) (List.range 6)) (List.range 6)).getD k []) =
        List.map (Q.q k) (List.range 6) := by simp [List.getD_eq_getElem?_getD, hk]
    rw [e1]
    have := get_toCoef (Q.q k) hl
    simp only [get] at this; rw [this]; exact h.2.2 k l

lemma SMem_side (nm : ℕ) {i : ℕ} (h1 : 1 ≤ i) (h2 : i ≤ 42) : SMem (toSide (sideI hgComp nm i)) (RS i) := by
  have hs := SRel_side nm h1 h2
  have hW := mem_invI' (mem_sub hs.a1 hs.a0) hs.sgn
  unfold toSide SMem
  by_cases hp : (sideI hgComp nm i).spec = true
  · rw [if_pos hp]
    refine ⟨?_, fun h => ?_⟩
    · simp only [RS]; rw [← hp]; rfl
    · simp only [RS] at h; simp [sideI, h] at hp
  · rw [if_neg hp]
    have hp' : isSpec i = false := by simpa [sideI] using hp
    refine ⟨by simp [RS, hp'], fun _ => ⟨?_, ?_⟩⟩
    · have := hs.a0; simp only [sideR, hp', Bool.false_eq_true, ite_false] at this; exact this
    · have e : (sideR nm i).a1 - (sideR nm i).a0 = hb (g (i + 1)) - hb (g i) := by
        simp [sideR, hp']
      rw [e] at hW; exact hW

lemma gn_mono : ∀ i < 44, gn i ≤ gn (i + 1) := by decide

lemma gn_real {k : ℕ} (hk : k ≤ 44) : ((gn k : ℕ) : ℝ) / 1000000 = g k := by
  rw [gn_eq k hk]; push_cast; ring

theorem task_sound {nm which i j f : ℕ} (hi : 1 ≤ i) (hij : i ≤ j) (hj : j ≤ 42)
    (h : chk (mkTask hgComp nm which i j) 0 0 0 f = true) {x y : ℝ}
    (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (hy0 : g j ≤ y) (hy1 : y ≤ g (j + 1)) (hxy : x ≤ y) :
    0 ≤ Ge nm which x y := by
  let RT : RTask := ⟨toR (coeffsG rops KR nm which i j (pairR nm i j)), RS i, RS j⟩
  have hT : TMem (mkTask hgComp nm which i j) RT :=
    ⟨CMem_toCoef (coeffsG_rel KRel_KI (PRel_pair nm hi (by omega) (by omega) hj) nm which i j),
      SMem_side nm hi (by omega), SMem_side nm (by omega) hj⟩
  rw [← G_eq nm which hi (by omega) (by omega) hj hx0 hx1 hy0 hy1 hxy]
  have hpi : (mkTask hgComp nm which i j).pi ≤ (mkTask hgComp nm which i j).pi1 := gn_mono i (by omega)
  have ex0 : ((mkTask hgComp nm which i j).pi : ℝ) / 1000000 ≤ x := by
    show ((gn i : ℕ) : ℝ) / 1000000 ≤ x; rw [gn_real (by omega)]; exact hx0
  by_cases hd : i = j
  · subst hd
    have ey1 : y ≤ ((mkTask hgComp nm which i i).pi1 : ℝ) / 1000000 := by
      show y ≤ ((gn (i + 1) : ℕ) : ℝ) / 1000000; rw [gn_real (by omega)]; exact hy1
    exact cellD_sound hT (by simp [mkTask]) hpi h ex0 hxy ey1
  · have hpj : (mkTask hgComp nm which i j).pj ≤ (mkTask hgComp nm which i j).pj1 := gn_mono j (by omega)
    have ex1 : x ≤ ((mkTask hgComp nm which i j).pi1 : ℝ) / 1000000 := by
      show x ≤ ((gn (i + 1) : ℕ) : ℝ) / 1000000; rw [gn_real (by omega)]; exact hx1
    have ey0 : ((mkTask hgComp nm which i j).pj : ℝ) / 1000000 ≤ y := by
      show ((gn j : ℕ) : ℝ) / 1000000 ≤ y; rw [gn_real (by omega)]; exact hy0
    have ey1 : y ≤ ((mkTask hgComp nm which i j).pj1 : ℝ) / 1000000 := by
      show y ≤ ((gn (j + 1) : ℕ) : ℝ) / 1000000; rw [gn_real (by omega)]; exact hy1
    exact cellO_sound hT (by simp [mkTask, hd]) hpi hpj h ex0 ex1 ey0 ey1

end UCFormal.PCC
