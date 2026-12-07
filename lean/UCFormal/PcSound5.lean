module

public import UCFormal.PcSound4
public import UCFormal.F42Sound3

@[expose] public section

/-!
# Soundness of `PcComp` (part 5: `finalOk`, `boxTest`)
-/

open Finset Real Set UCFormal.FC

namespace UCFormal.PCC

/-- real data of a task -/
structure RTask where
  R : RCoef
  sx : RSide
  sy : RSide

def TMem (T : Task) (RT : RTask) : Prop := CMem T.C RT.R ∧ SMem T.sx RT.sx ∧ SMem T.sy RT.sy

/-- the function certified on a cell pair -/
noncomputable def Gr (RT : RTask) (x y : ℝ) : ℝ := Fr RT.R (zR RT.sx RT.sy x y)

lemma mem_pt (A : ℤ) : Mem (A, A) ((A : ℝ) / O) := by
  have hO := O_pos
  simp only [Mem]; rw [div_mul_cancel₀ _ hO.ne']; exact ⟨le_refl _, le_refl _⟩

lemma amax_nonneg (X : I) : 0 ≤ amax X := by
  unfold amax; rw [imax_eq, iabs_eq]; exact le_max_of_le_left (abs_nonneg _)

lemma abs_le_amaxO {X : I} {v : ℝ} (h : Mem X v) : |v| ≤ (amax X : ℝ) / O := by
  rw [le_div_iff₀ O_pos]; exact abs_le_amax h

theorem finalOk_sound {Gm Gu Gv Huu Huv Hvv : I} {RU RV : ℤ} (h : finalOk Gm Gu Gv Huu Huv Hvv RU RV = true)
    {g a b ru rv : ℝ} (hg : Mem Gm g) (ha : Mem Gu a) (hb : Mem Gv b) (hru : ru * O ≤ RU) (hrv : rv * O ≤ RV)
    (ru0 : 0 ≤ ru) (rv0 : 0 ≤ rv) :
    0 ≤ g - |a| * ru - |b| * rv - ((amax Huv : ℝ) / O) * ru * rv
      - ((amax Huu : ℝ) / O) * ru ^ 2 / 2 - ((amax Hvv : ℝ) / O) * rv ^ 2 / 2 := by
  have hO := O_pos
  simp only [finalOk, amx_eq] at h
  have h := of_decide_eq_true h
  set A := (amax Gu : ℝ) / O
  set B := (amax Gv : ℝ) / O
  set Ku := (amax Huu : ℝ) / O
  set Kv := (amax Hvv : ℝ) / O
  set Kx := (amax Huv : ℝ) / O
  set r1 := (RU : ℝ) / O
  set r2 := (RV : ℝ) / O
  have P1 := mem_add (mem_mul (mem_pt (amax Gu)) (mem_pt RU)) (mem_mul (mem_pt (amax Gv)) (mem_pt RV))
  have P2 := mem_add (mem_add (mem_mul (mem_pt (amax Huu)) (mem_mul (mem_pt RU) (mem_pt RU)))
      (mem_mul (mem_pt (amax Hvv)) (mem_mul (mem_pt RV) (mem_pt RV))))
    (mem_add (mem_mul (mem_pt (amax Huv)) (mem_mul (mem_pt RU) (mem_pt RV)))
      (mem_mul (mem_pt (amax Huv)) (mem_mul (mem_pt RU) (mem_pt RV))))
  have hc : (2 * ((add (mul (amax Gu, amax Gu) (RU, RU)) (mul (amax Gv, amax Gv) (RV, RV))).2 : ℤ) : ℝ)
      + ((add (add (mul (amax Huu, amax Huu) (mul (RU, RU) (RU, RU))) (mul (amax Hvv, amax Hvv) (mul (RV, RV) (RV, RV))))
        (add (mul (amax Huv, amax Huv) (mul (RU, RU) (RV, RV))) (mul (amax Huv, amax Huv) (mul (RU, RU) (RV, RV))))).2 : ℤ)
      ≤ 2 * ((Gm.1 : ℤ) : ℝ) := by exact_mod_cast h
  have e1 := P1.2
  have e2 := P2.2
  have e3 := hg.1
  -- (2 (A r1 + B r2) + Ku r1² + Kv r2² + 2 Kx r1 r2) O ≤ 2 g O
  have key : (2 * (A * r1 + B * r2) + (Ku * (r1 * r1) + Kv * (r2 * r2) + (Kx * (r1 * r2) + Kx * (r1 * r2)))) * O
      ≤ 2 * g * O := by nlinarith
  have key' : 2 * (A * r1 + B * r2) + (Ku * (r1 * r1) + Kv * (r2 * r2) + (Kx * (r1 * r2) + Kx * (r1 * r2)))
      ≤ 2 * g := le_of_mul_le_mul_right key hO
  have hA : |a| ≤ A := abs_le_amaxO ha
  have hB : |b| ≤ B := abs_le_amaxO hb
  have hr1 : ru ≤ r1 := by rw [le_div_iff₀ hO]; exact hru
  have hr2 : rv ≤ r2 := by rw [le_div_iff₀ hO]; exact hrv
  have Ku0 : 0 ≤ Ku := div_nonneg (by exact_mod_cast amax_nonneg _) hO.le
  have Kv0 : 0 ≤ Kv := div_nonneg (by exact_mod_cast amax_nonneg _) hO.le
  have Kx0 : 0 ≤ Kx := div_nonneg (by exact_mod_cast amax_nonneg _) hO.le
  have t1 : |a| * ru ≤ A * r1 := mul_le_mul hA hr1 ru0 ((abs_nonneg _).trans hA)
  have t2 : |b| * rv ≤ B * r2 := mul_le_mul hB hr2 rv0 ((abs_nonneg _).trans hB)
  have t3 : ru * ru ≤ r1 * r1 := mul_le_mul hr1 hr1 ru0 (ru0.trans hr1)
  have t4 : rv * rv ≤ r2 * r2 := mul_le_mul hr2 hr2 rv0 (rv0.trans hr2)
  have t5 : ru * rv ≤ r1 * r2 := mul_le_mul hr1 hr2 rv0 (ru0.trans hr1)
  have u3 := mul_le_mul_of_nonneg_left t3 Ku0
  have u4 := mul_le_mul_of_nonneg_left t4 Kv0
  have u5 := mul_le_mul_of_nonneg_left t5 Kx0
  nlinarith

/-- one box in centre/radius form: every point `m + α u + β v`, `|α| ≤ r_u`, `|β| ≤ r_v`, is certified -/
theorem boxTest_sound {T : Task} {RT : RTask} (hT : TMem T RT) {Xm Ym Xb Yb : I} {u v : ℤ × ℤ}
    {RU RV : ℤ} (h : boxTest T Xm Ym Xb Yb u v RU RV = true)
    {mx my ru rv : ℝ} (hXm : Mem Xm mx) (hYm : Mem Ym my) (hRU : ru * O ≤ RU) (hRV : rv * O ≤ RV)
    (hbox : ∀ α β, |α| ≤ ru → |β| ≤ rv →
      Mem Xb (mx + α * u.1 + β * v.1) ∧ Mem Yb (my + α * u.2 + β * v.2))
    {α β : ℝ} (hα : |α| ≤ ru) (hβ : |β| ≤ rv) :
    0 ≤ Gr RT (mx + α * u.1 + β * v.1) (my + α * u.2 + β * v.2) := by
  obtain ⟨hC, hsx, hsy⟩ := hT
  simp only [boxTest, Bool.and_eq_true] at h
  obtain ⟨⟨hvm, hvb⟩, hfin⟩ := h
  have ru0 : 0 ≤ ru := (abs_nonneg α).trans hα
  have rv0 : 0 ≤ rv := (abs_nonneg β).trans hβ
  set u1 : ℝ := (u.1 : ℝ)
  set u2 : ℝ := (u.2 : ℝ)
  set v1 : ℝ := (v.1 : ℝ)
  set v2 : ℝ := (v.2 : ℝ)
  set R := RT.R
  set sx := RT.sx
  set sy := RT.sy
  -- the box-wide enclosures at every point of the box
  have boxJ : ∀ a t, |a| ≤ ru → |t| ≤ rv →
      RValid (mx + a * u1 + t * v1) (my + a * u2 + t * v2) ∧
      (let jb := zjet T.sx T.sy Xb Yb u v
       let p1 := mx + a * u1 + t * v1
       let p2 := my + a * u2 + t * v2
       LMem (Fgrad T.C jb.1) (FDr R (zR sx sy p1 p2)) ∧
       LMem jb.2.1 (z1R sx sy u1 u2 p1 p2) ∧ LMem jb.2.2.1 (z1R sx sy v1 v2 p1 p2) ∧
       LMem jb.2.2.2.1 (z2R sx sy u1 u2 u1 u2 p1 p2) ∧ LMem jb.2.2.2.2.1 (z2R sx sy u1 u2 v1 v2 p1 p2) ∧
       LMem jb.2.2.2.2.2 (z2R sx sy v1 v2 v1 v2 p1 p2)) := by
    intro a t ha ht
    obtain ⟨mx', my'⟩ := hbox a t ha ht
    obtain ⟨z0, z1, z2, z3, z4, z5⟩ := zjet_sound hsx hsy hvb mx' my' u v
    exact ⟨(validB_sound hvb mx' my').1, Fgrad_sound hC z0, z1, z2, z3, z4, z5⟩
  set Ku := (amax (der2 T.C (Fgrad T.C (zjet T.sx T.sy Xb Yb u v).1) (zjet T.sx T.sy Xb Yb u v).2.1
    (zjet T.sx T.sy Xb Yb u v).2.1 (zjet T.sx T.sy Xb Yb u v).2.2.2.1) : ℝ) / O
  set Kx := (amax (der2 T.C (Fgrad T.C (zjet T.sx T.sy Xb Yb u v).1) (zjet T.sx T.sy Xb Yb u v).2.1
    (zjet T.sx T.sy Xb Yb u v).2.2.1 (zjet T.sx T.sy Xb Yb u v).2.2.2.2.1) : ℝ) / O
  set Kv := (amax (der2 T.C (Fgrad T.C (zjet T.sx T.sy Xb Yb u v).1) (zjet T.sx T.sy Xb Yb u v).2.2.1
    (zjet T.sx T.sy Xb Yb u v).2.2.1 (zjet T.sx T.sy Xb Yb u v).2.2.2.2.2) : ℝ) / O
  -- the functions of the two-dimensional Taylor bound
  let P1 : ℝ → ℝ → ℝ := fun a t => mx + a * u1 + t * v1
  let P2 : ℝ → ℝ → ℝ := fun a t => my + a * u2 + t * v2
  let g : ℝ → ℝ → ℝ := fun a t => Gr RT (P1 a t) (P2 a t)
  let gu : ℝ → ℝ := fun t => D1r (FDr R (zR sx sy (mx + t * u1) (my + t * u2)))
    (z1R sx sy u1 u2 (mx + t * u1) (my + t * u2))
  let guu : ℝ → ℝ := fun t => D2r R (FDr R (zR sx sy (mx + t * u1) (my + t * u2)))
    (z1R sx sy u1 u2 (mx + t * u1) (my + t * u2)) (z1R sx sy u1 u2 (mx + t * u1) (my + t * u2))
    (z2R sx sy u1 u2 u1 u2 (mx + t * u1) (my + t * u2))
  let guv : ℝ → ℝ := fun t => D2r R (FDr R (zR sx sy (mx + t * u1) (my + t * u2)))
    (z1R sx sy u1 u2 (mx + t * u1) (my + t * u2)) (z1R sx sy v1 v2 (mx + t * u1) (my + t * u2))
    (z2R sx sy u1 u2 v1 v2 (mx + t * u1) (my + t * u2))
  let gv : ℝ → ℝ → ℝ := fun a t => D1r (FDr R (zR sx sy (P1 a t) (P2 a t))) (z1R sx sy v1 v2 (P1 a t) (P2 a t))
  let gvv : ℝ → ℝ → ℝ := fun a t => D2r R (FDr R (zR sx sy (P1 a t) (P2 a t)))
    (z1R sx sy v1 v2 (P1 a t) (P2 a t)) (z1R sx sy v1 v2 (P1 a t) (P2 a t))
    (z2R sx sy v1 v2 v1 v2 (P1 a t) (P2 a t))
  have e0 : ∀ s, P1 s 0 = mx + s * u1 ∧ P2 s 0 = my + s * u2 := fun s => by
    simp [P1, P2]
  have val0 : ∀ t, |t| ≤ ru → RValid (mx + t * u1) (my + t * u2) := fun t ht => by
    have := (boxJ t 0 ht (by simpa using rv0)).1
    simpa using this
  have T2 := taylor2d (g := g) (gu := gu) (guu := guu) (guv := guv) (gv := gv) (gvv := gvv)
    (Kuu := Ku) (Kuv := Kx) (Kvv := Kv) hα hβ
    (fun t ht => by
      have e : (fun s => g s 0) = fun s => Fr R (fun k => zR sx sy (mx + s * u1) (my + s * u2) k) := by
        funext s; simp only [g, Gr, P1, P2, zero_mul, add_zero]; rfl
      rw [e]
      exact hasDerivAt_Fr R (line_z sx sy mx my u1 u2 t (val0 t ht)))
    (fun t ht => hasDerivAt_D1 R (z := fun k s => zR sx sy (mx + s * u1) (my + s * u2) k)
      (w := fun k s => z1R sx sy u1 u2 (mx + s * u1) (my + s * u2) k)
      (line_z sx sy mx my u1 u2 t (val0 t ht)) (line_z1 sx sy mx my u1 u2 u1 u2 t (val0 t ht)))
    (fun t ht => by
      have J := (boxJ t 0 ht (by simpa using rv0)).2
      simp only [zero_mul, add_zero] at J
      obtain ⟨j0, j1, _, j3, _, _⟩ := J
      exact abs_le_amaxO (der2_sound hC j0 j1 j1 j3))
    (fun a ha t ht => by
      have hv := (boxJ a t ha ht).1
      have e : g a = fun s => Fr R (fun k => zR sx sy ((mx + a * u1) + s * v1) ((my + a * u2) + s * v2) k) :=
        rfl
      rw [e]
      exact hasDerivAt_Fr R (line_z sx sy (mx + a * u1) (my + a * u2) v1 v2 t hv))
    (fun a ha t ht => by
      have hv := (boxJ a t ha ht).1
      exact hasDerivAt_D1 R (z := fun k s => zR sx sy ((mx + a * u1) + s * v1) ((my + a * u2) + s * v2) k)
        (w := fun k s => z1R sx sy v1 v2 ((mx + a * u1) + s * v1) ((my + a * u2) + s * v2) k)
        (line_z sx sy (mx + a * u1) (my + a * u2) v1 v2 t hv)
        (line_z1 sx sy (mx + a * u1) (my + a * u2) v1 v2 v1 v2 t hv))
    (fun a ha t ht => by
      obtain ⟨j0, _, j2, _, _, j5⟩ := (boxJ a t ha ht).2
      exact abs_le_amaxO (der2_sound hC j0 j2 j2 j5))
    (fun t ht => by
      have e : (fun s => gv s 0) = fun s => D1r (FDr R (fun k => zR sx sy (mx + s * u1) (my + s * u2) k))
          (fun k => z1R sx sy v1 v2 (mx + s * u1) (my + s * u2) k) := by
        funext s; simp only [gv, P1, P2, zero_mul, add_zero]
      rw [e]
      exact hasDerivAt_D1 R (line_z sx sy mx my u1 u2 t (val0 t ht))
        (line_z1 sx sy mx my u1 u2 v1 v2 t (val0 t ht)))
    (fun t ht => by
      have J := (boxJ t 0 ht (by simpa using rv0)).2
      simp only [zero_mul, add_zero] at J
      obtain ⟨j0, j1, j2, _, j4, _⟩ := J
      exact abs_le_amaxO (der2_sound hC j0 j1 j2 j4))
  -- centre enclosures
  obtain ⟨m0, m1, m2, _, _, _⟩ := zjet_sound hsx hsy hvm hXm hYm u v
  have Gm := Fval_sound hC m0
  have Fk := Fgrad_sound hC m0
  have Gu := der1_sound Fk m1
  have Gv := der1_sound Fk m2
  have F := finalOk_sound hfin Gm Gu Gv hRU hRV ru0 rv0
  have c1 : g 0 0 = Fr R (zR sx sy mx my) := by simp only [g, Gr, P1, P2, zero_mul, add_zero]; rfl
  have c2 : gu 0 = D1r (FDr R (zR sx sy mx my)) (z1R sx sy u1 u2 mx my) := by simp only [gu]; simp
  have c3 : gv 0 0 = D1r (FDr R (zR sx sy mx my)) (z1R sx sy v1 v2 mx my) := by simp only [gv, P1, P2]; simp
  rw [c1, c2, c3] at T2
  have : g α β = Gr RT (mx + α * u1 + β * v1) (my + α * u2 + β * v2) := rfl
  rw [this] at T2
  have e4 : Kx * ru * rv = (amax (der2 T.C (Fgrad T.C (zjet T.sx T.sy Xb Yb u v).1) (zjet T.sx T.sy Xb Yb u v).2.1
    (zjet T.sx T.sy Xb Yb u v).2.2.1 (zjet T.sx T.sy Xb Yb u v).2.2.2.2.1) : ℝ) / O * ru * rv := rfl
  linarith

end UCFormal.PCC
