module

public import UCFormal.PbSound2
public import UCFormal.PcReduce2

@[expose] public section

/-!
# Boundary soundness, part 3: the eight-atom coefficients

`coefB_mem`: the interval coefficients `coefB nm which i j` enclose the real ones `coeffsB rops KR …`.
`G_eqB`: on a cell pair `(i, j)`, `0 ≤ i, j ≤ 43`, `x ≤ y`, the real quadratic evaluated at the atoms
`zB x y` *is* the inequality `Ge nm which x y`.  Same pattern as `PcReduce1/2`, for `mkSideB`.
-/

open Finset Real UCFormal.FC UCFormal.PC

namespace UCFormal.PCC

/-! ## enclosure -/

structure SideBRel (S : SideB I) (S' : SideB ℝ) : Prop where
  tl : LRel S.tl S'.tl
  om : LRel S.om S'.om
  tp : LRel S.tp S'.tp
  omp : LRel S.omp S'.omp
  h : LRel S.h S'.h
  phi : LRel S.phi S'.phi
  w : LRel S.w S'.w
  v : LRel S.v S'.v

lemma mkSideB_rel {s : SideIn I} {s' : SideIn ℝ} (h : SRel s s') (psd top : Bool) (vc vp vh : ℕ) :
    SideBRel (mkSideB iops s psd top vc vp vh) (mkSideB rops s' psd top vc vp vh) := by
  have hW : Mem (iops.sub s.a1 s.a0) (rops.sub s'.a1 s'.a0) := mem_isub h.a1 h.a0
  have hiW := mem_invI' hW h.sgn
  have one := LRel_cst mem_ione
  have hB : LRel (if s.spec then Lin.var iops vc else Lin.var iops vh)
      (if s'.spec then Lin.var rops vc else Lin.var rops vh) := by
    rw [← h.spec]; split_ifs
    · exact LRel_var vc
    · exact LRel_var vh
  have hT := LRel_scale hiW (LRel_sub hB (LRel_cst h.a0))
  have hU := LRel_scale hiW (LRel_sub (LRel_cst h.a1) hB)
  have htl : LRel (mkSideB iops s psd top vc vp vh).tl (mkSideB rops s' psd top vc vp vh).tl := by
    cases top <;> simp only [mkSideB, Bool.false_eq_true, ↓reduceIte]
    · exact hT
    · exact LRel_sub one hU
  have hom : LRel (mkSideB iops s psd top vc vp vh).om (mkSideB rops s' psd top vc vp vh).om := by
    cases top <;> simp only [mkSideB, Bool.false_eq_true, ↓reduceIte]
    · exact LRel_sub one hT
    · exact hU
  have htp : LRel (mkSideB iops s psd top vc vp vh).tp (mkSideB rops s' psd top vc vp vh).tp := by
    cases psd <;> cases top <;> simp only [mkSideB, Bool.false_eq_true, ↓reduceIte]
    · exact hT
    · exact LRel_sub one hU
    · exact LRel_var vp
    · exact LRel_var vp
  refine ⟨htl, hom, htp, ?_, LRel_var _, ?_, ?_, ?_⟩
  · show LRel (Lin.sub iops (Lin.cst iops iops.one) (mkSideB iops s psd top vc vp vh).tp)
      (Lin.sub rops (Lin.cst rops rops.one) (mkSideB rops s' psd top vc vp vh).tp)
    exact LRel_sub one htp
  · show LRel (Lin.add iops (Lin.scale iops s.phi0 (mkSideB iops s psd top vc vp vh).om)
        (Lin.scale iops s.phi1 (mkSideB iops s psd top vc vp vh).tl))
      (Lin.add rops (Lin.scale rops s'.phi0 (mkSideB rops s' psd top vc vp vh).om)
        (Lin.scale rops s'.phi1 (mkSideB rops s' psd top vc vp vh).tl))
    exact LRel_add (LRel_scale h.phi0 hom) (LRel_scale h.phi1 htl)
  · show LRel (Lin.add iops (Lin.scale iops s.w0 (mkSideB iops s psd top vc vp vh).om)
        (Lin.scale iops s.w1 (mkSideB iops s psd top vc vp vh).tl))
      (Lin.add rops (Lin.scale rops s'.w0 (mkSideB rops s' psd top vc vp vh).om)
        (Lin.scale rops s'.w1 (mkSideB rops s' psd top vc vp vh).tl))
    exact LRel_add (LRel_scale h.w0 hom) (LRel_scale h.w1 htl)
  · show LRel (Lin.add iops (Lin.scale iops s.v0 (mkSideB iops s psd top vc vp vh).om)
        (Lin.scale iops s.v1 (mkSideB iops s psd top vc vp vh).tl))
      (Lin.add rops (Lin.scale rops s'.v0 (mkSideB rops s' psd top vc vp vh).om)
        (Lin.scale rops s'.v1 (mkSideB rops s' psd top vc vp vh).tl))
    exact LRel_add (LRel_scale h.v0 hom) (LRel_scale h.v1 htl)

theorem coeffsB_rel {K : Cst I} {K' : Cst ℝ} (hK : KRel K K') {D : PairIn I} {D' : PairIn ℝ} (hD : PRel D D')
    (nm which i j : ℕ) : QRel (coeffsB iops K nm which i j D) (coeffsB rops K' nm which i j D') := by
  obtain ⟨t1, o1, tp1, op1, h1, p1, w1, v1⟩ := mkSideB_rel hD.sx (i == 0) (i == 43) 0 2 6
  obtain ⟨t2, o2, tp2, op2, h2, p2, w2, v2⟩ := mkSideB_rel hD.sy (j == 0) (j == 43) 1 3 7
  have hP := QRel_add (QRel_add (QRel_add (QRel_scale hD.P00 (QRel_prod op1 op2))
    (QRel_scale hD.P01 (QRel_prod op1 tp2))) (QRel_scale hD.P10 (QRel_prod tp1 op2)))
    (QRel_scale hD.P11 (QRel_prod tp1 tp2))
  have hS := QRel_add (QRel_add (QRel_add (QRel_scale hD.S00 (QRel_prod op1 op2))
    (QRel_scale hD.S01 (QRel_prod op1 tp2))) (QRel_scale hD.S10 (QRel_prod tp1 op2)))
    (QRel_scale hD.S11 (QRel_prod tp1 tp2))
  have hX := LRel_var 0
  have hY := LRel_var 1
  have hsum := LRel_scale hK.half (LRel_add h1 h2)
  have hQv := QRel_sub (QRel_sub (QRel_sub (QRel_sub
      (QRel_add (QRel_of (LRel_scale hK.lam (LRel_var 4)))
        (QRel_scale hK.oml (QRel_add (QRel_add hP (QRel_of p1)) (QRel_of p2))))
      (QRel_of hsum)) hS)
      (QRel_prod (LRel_sub (LRel_cst hK.pl) hX) w2)) (QRel_prod (LRel_sub (LRel_cst hK.pl) hY) w1)
  have hL := QRel_add hQv (QRel_of (LRel_scale hK.Lf hsum))
  have hch := mem_imul hK.cs hK.half
  unfold coeffsB
  dsimp only
  split_ifs
  · exact QRel_sub (QRel_sub (QRel_sub (QRel_of (LRel_var 5)) hP) (QRel_of p1)) (QRel_of p2)
  · exact hL
  · exact QRel_sub (QRel_sub hL (QRel_scale hch (QRel_prod (LRel_sub hX (LRel_cst hK.t0)) h1)))
      (QRel_scale hch (QRel_prod (LRel_sub hY (LRel_cst hK.t0)) h2))
  · exact QRel_sub hL (QRel_scale hch (QRel_prod (LRel_sub hY (LRel_cst hK.t0)) h2))
  · exact QRel_sub hL (QRel_scale hch (QRel_prod (LRel_sub hX (LRel_cst hK.t0)) h1))
  · exact hL
  · exact QRel_sub (QRel_sub (QRel_sub hQv (QRel_of (LRel_scale hK.gt hsum)))
      (QRel_prod (LRel_sub (LRel_cst hK.dl) h1) v2)) (QRel_prod (LRel_sub (LRel_cst hK.dl) h2) v1)
  · exact QRel_sub (QRel_sub (QRel_sub hL (QRel_of (LRel_scale hK.chi (LRel_sub hsum (LRel_cst hK.Hc)))))
      (QRel_prod (LRel_sub h1 (LRel_cst hK.Hc)) v2)) (QRel_prod (LRel_sub h2 (LRel_cst hK.Hc)) v1)

/-! ## the end cells 0 and 43 -/

lemma hgComp_0 : hgComp.getD 0 zero = zero := by simp [hgComp]
lemma hgComp_44 : hgComp.getD 44 zero = zero := by simp [hgComp]
lemma hb_zero : hb 0 = 0 := by simp [hb]
lemma hb_one : hb 1 = 0 := by simp [hb]

def endSgn : Bool := decide (0 < (sub (sideI hgComp 0 0).a1 (sideI hgComp 0 0).a0).1) &&
  decide ((sub (sideI hgComp 0 43).a1 (sideI hgComp 0 43).a0).2 < 0)

theorem endSgn_ok : endSgn = true := by decide +kernel

lemma SRel_side0 (nm : ℕ) : SRel (sideI hgComp nm 0) (sideR nm 0) := by
  have hs := endSgn_ok
  simp only [endSgn, Bool.and_eq_true, decide_eq_true_eq] at hs
  have sp : isSpec 0 = false := by decide
  refine ⟨rfl, ?_, ?_, mem_dI _, mem_dI _, mem_dI _, mem_dI _, mem_dI _, mem_dI _, ?_⟩
  · simp only [sideI, sideR, sp, Bool.false_eq_true, ite_false]
    rw [hgComp_0, g_zero, hb_zero]; exact mem_zero
  · simp only [sideI, sideR, sp, Bool.false_eq_true, ite_false]
    exact mem_hg (le_refl 1) (by norm_num)
  · left; simpa [sideI] using hs.1

lemma SRel_side43 (nm : ℕ) : SRel (sideI hgComp nm 43) (sideR nm 43) := by
  have hs := endSgn_ok
  simp only [endSgn, Bool.and_eq_true, decide_eq_true_eq] at hs
  have sp : isSpec 43 = false := by decide
  refine ⟨rfl, ?_, ?_, mem_dI _, mem_dI _, mem_dI _, mem_dI _, mem_dI _, mem_dI _, ?_⟩
  · simp only [sideI, sideR, sp, Bool.false_eq_true, ite_false]
    exact mem_hg (by norm_num) (le_refl 43)
  · simp only [sideI, sideR, sp, Bool.false_eq_true, ite_false]
    rw [hgComp_44, g_44, hb_one]; exact mem_zero
  · right; simpa [sideI] using hs.2

lemma SRel_sideB (nm : ℕ) {i : ℕ} (hi : i ≤ 43) : SRel (sideI hgComp nm i) (sideR nm i) := by
  rcases Nat.eq_zero_or_pos i with rfl | h0
  · exact SRel_side0 nm
  rcases Nat.lt_or_ge i 43 with h1 | h1
  · exact SRel_side nm h0 (by omega)
  · obtain rfl : i = 43 := by omega
    exact SRel_side43 nm

lemma PRel_pairB (nm : ℕ) {i j : ℕ} (hi : i ≤ 43) (hj : j ≤ 43) : PRel (pairI hgComp nm i j) (pairR nm i j) :=
  ⟨SRel_sideB nm hi, SRel_sideB nm hj, mem_dI _, mem_dI _, mem_dI _, mem_dI _, mem_dI _, mem_dI _,
    mem_dI _, mem_dI _⟩

lemma CMem8_toCoef8 {Q : Quad I} {Q' : Quad ℝ} (h : QRel Q Q') : CMem8 (toCoef8 Q) (toR Q') := by
  refine ⟨h.1, fun k hk => ?_, fun k hk l hl => ?_⟩
  · simp only [toCoef8, toR]; rw [get_map8 _ hk]; exact h.2.1 k
  · simp only [toCoef8, toR, get2]
    have e1 : ((List.map (fun k => List.map (Q.q k) (List.range 8)) (List.range 8)).getD k []) =
        List.map (Q.q k) (List.range 8) := by simp [List.getD_eq_getElem?_getD, hk]
    rw [e1]
    have := get_map8 (Q.q k) hl
    simp only [get] at this; rw [this]; exact h.2.2 k l

/-- the real coefficients of a boundary task -/
noncomputable def RB8 (nm which i j : ℕ) : RCoef := toR (coeffsB rops KR nm which i j (pairR nm i j))

theorem coefB_mem (nm which : ℕ) {i j : ℕ} (hi : i ≤ 43) (hj : j ≤ 43) :
    CMem8 (coefB nm which i j) (RB8 nm which i j) :=
  CMem8_toCoef8 (coeffsB_rel KRel_KI (PRel_pairB nm hi hj) nm which i j)

/-! ## evaluation in eight atoms -/

noncomputable def Lin.ev8 (A : Lin ℝ) (z : ℕ → ℝ) : ℝ := A.c + ∑ k ∈ range 8, A.a k * z k

section ev
variable (z : ℕ → ℝ)

lemma ev8_var {k : ℕ} (hk : k < 8) : Lin.ev8 (Lin.var rops k) z = z k := by
  interval_cases k <;> simp [Lin.ev8, Lin.var, rops, Finset.sum_range_succ]

lemma ev8_cst (c : ℝ) : Lin.ev8 (Lin.cst rops c) z = c := by simp [Lin.ev8, Lin.cst, rops]

lemma ev8_add (A B : Lin ℝ) : Lin.ev8 (Lin.add rops A B) z = Lin.ev8 A z + Lin.ev8 B z := by
  simp only [Lin.ev8, Lin.add, rops, add_mul, Finset.sum_add_distrib]; ring

lemma ev8_sub (A B : Lin ℝ) : Lin.ev8 (Lin.sub rops A B) z = Lin.ev8 A z - Lin.ev8 B z := by
  simp only [Lin.ev8, Lin.sub, rops, sub_mul, Finset.sum_sub_distrib]; ring

lemma ev8_scale (s : ℝ) (A : Lin ℝ) : Lin.ev8 (Lin.scale rops s A) z = s * Lin.ev8 A z := by
  simp only [Lin.ev8, Lin.scale, rops, mul_add, Finset.mul_sum, mul_assoc]

lemma Fr8_of (A : Lin ℝ) : Fr8 (toR (Quad.of rops A)) z = Lin.ev8 A z := by
  simp [Fr8, toR, Quad.of, Lin.ev8, rops]

lemma Fr8_eq' (R : RCoef) : Fr8 R z = R.c + (∑ k ∈ range 8, R.a k * z k
    + ∑ k ∈ range 8, ∑ l ∈ range 8, R.q k l * (if k ≤ l then z k * z l else 0)) := by
  unfold Fr8; simp only [mul_ite, mul_zero]

lemma Fr8_add (A B : Quad ℝ) : Fr8 (toR (Quad.add rops A B)) z = Fr8 (toR A) z + Fr8 (toR B) z := by
  simp only [Fr8_eq', toR, Quad.add, rops, add_mul, Finset.sum_add_distrib]; ring

lemma Fr8_sub (A B : Quad ℝ) : Fr8 (toR (Quad.sub rops A B)) z = Fr8 (toR A) z - Fr8 (toR B) z := by
  simp only [Fr8_eq', toR, Quad.sub, rops, sub_mul, Finset.sum_sub_distrib]; ring

lemma Fr8_scale (s : ℝ) (A : Quad ℝ) : Fr8 (toR (Quad.scale rops s A)) z = s * Fr8 (toR A) z := by
  simp only [Fr8_eq', toR, Quad.scale, rops, mul_assoc, ← Finset.mul_sum]; ring

lemma Fr8_prod (A B : Lin ℝ) : Fr8 (toR (Quad.prod rops A B)) z = Lin.ev8 A z * Lin.ev8 B z := by
  simp [Fr8, toR, Quad.prod, Lin.ev8, rops, Finset.sum_range_succ]
  ring

end ev

/-! ## one side, real -/

noncomputable def TvB (s : SideIn ℝ) (z : ℕ → ℝ) (vc vh : ℕ) : ℝ :=
  ((if s.spec then z vc else z vh) - s.a0) / (s.a1 - s.a0)

lemma sideB_ev (s : SideIn ℝ) (z : ℕ → ℝ) (psd top : Bool) {vc vp vh : ℕ} (hc : vc < 8) (hp : vp < 8)
    (hh : vh < 8) (hW : s.a1 - s.a0 ≠ 0) :
    Lin.ev8 (mkSideB rops s psd top vc vp vh).tl z = TvB s z vc vh ∧
    Lin.ev8 (mkSideB rops s psd top vc vp vh).om z = 1 - TvB s z vc vh ∧
    Lin.ev8 (mkSideB rops s psd top vc vp vh).tp z = (if psd then z vp else TvB s z vc vh) ∧
    Lin.ev8 (mkSideB rops s psd top vc vp vh).omp z = 1 - (if psd then z vp else TvB s z vc vh) ∧
    Lin.ev8 (mkSideB rops s psd top vc vp vh).h z = z vh ∧
    Lin.ev8 (mkSideB rops s psd top vc vp vh).phi z = s.phi0 * (1 - TvB s z vc vh) + s.phi1 * TvB s z vc vh ∧
    Lin.ev8 (mkSideB rops s psd top vc vp vh).w z = s.w0 * (1 - TvB s z vc vh) + s.w1 * TvB s z vc vh ∧
    Lin.ev8 (mkSideB rops s psd top vc vp vh).v z = s.v0 * (1 - TvB s z vc vh) + s.v1 * TvB s z vc vh := by
  have hbase : Lin.ev8 (if s.spec then Lin.var rops vc else Lin.var rops vh) z =
      if s.spec then z vc else z vh := by
    split_ifs
    · exact ev8_var z hc
    · exact ev8_var z hh
  have htl : Lin.ev8 (mkSideB rops s psd top vc vp vh).tl z = TvB s z vc vh := by
    unfold TvB
    cases top <;> simp only [mkSideB, Bool.false_eq_true, ↓reduceIte, ev8_sub, ev8_scale, ev8_cst, hbase,
      rops_inv, rops_sub, rops_one]
    · ring
    · field_simp; ring
  have hom : Lin.ev8 (mkSideB rops s psd top vc vp vh).om z = 1 - TvB s z vc vh := by
    rw [← htl]
    cases top <;> simp only [mkSideB, Bool.false_eq_true, ↓reduceIte, ev8_sub, ev8_scale, ev8_cst, hbase,
      rops_inv, rops_sub, rops_one] <;> ring
  have htp : Lin.ev8 (mkSideB rops s psd top vc vp vh).tp z = (if psd then z vp else TvB s z vc vh) := by
    rw [← htl]
    cases psd
    · simp only [mkSideB, Bool.false_eq_true, ↓reduceIte]
    · simp only [mkSideB, ↓reduceIte]; exact ev8_var z hp
  refine ⟨htl, hom, htp, ?_, ev8_var z hh, ?_, ?_, ?_⟩
  · rw [← htp]; simp only [mkSideB]; rw [ev8_sub, ev8_cst, rops_one]
  all_goals
    simp only [mkSideB] at htl hom ⊢
    rw [ev8_add, ev8_scale, ev8_scale, htl, hom]

/-! ## basis on cells `0 … 43` -/

lemma hW_ne' {i : ℕ} (hi : i ≤ 43) (hs : ¬ (i = 32 ∨ i = 33)) : hb (g (i + 1)) - hb (g i) ≠ 0 := by
  have hlt := g_strict i (by omega)
  rcases g_cases i hi with h | ⟨_, h0, h1⟩ | ⟨_, h0, h1⟩
  · exact absurd h hs
  · exact sub_ne_zero.mpr (hb_smono h0 hlt h1).ne'
  · exact sub_ne_zero.mpr (hb_santi h0 hlt h1).ne

lemma bas_cellB {t : ℕ → ℝ → ℝ} {i : ℕ} (hi : i ≤ 43) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1))
    (ht0 : i ≤ 42 → t (i + 1) (g (i + 1)) = 0) (ht1 : i ≤ 42 → t i (g (i + 1)) = 1) (k : ℕ) :
    bas t x k = if k = i then 1 - t i x else if k = i + 1 then t i x else 0 := by
  rcases Nat.lt_or_ge i 43 with h | h
  · exact bas_cell (by omega) hx0 hx1 (ht0 (by omega)) (ht1 (by omega)) k
  · obtain rfl : i = 43 := by omega
    have hc : cellOf x = 43 := cellOf_eq (le_refl _) hx0 fun k hk hk' => absurd hk' (by omega)
    unfold bas; rw [hc]

lemma tlin0 (x : ℝ) : tlin 0 x = hb x / hb (g 1) := by
  unfold tlin; rw [if_neg (by norm_num), g_zero, hb_zero]; simp

lemma tpsd_right {i : ℕ} (hi : i ≤ 42) : tpsd i (g (i + 1)) = 1 := by
  unfold tpsd; split_ifs
  · subst i; rw [tlin_right (by norm_num), Real.sqrt_one]
  · exact tlin_right hi

lemma tpsd_left {i : ℕ} : tpsd (i + 1) (g (i + 1)) = 0 := by
  unfold tpsd; rw [if_neg (by omega)]; exact tlin_left

lemma elin_cellB {i : ℕ} (hi : i ≤ 43) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (k : ℕ) :
    elin x k = if k = i then 1 - tlin i x else if k = i + 1 then tlin i x else 0 :=
  bas_cellB hi hx0 hx1 (fun _ => tlin_left) (fun h => tlin_right h) k

lemma epsd_cellB {i : ℕ} (hi : i ≤ 43) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (k : ℕ) :
    epsd x k = if k = i then 1 - tpsd i x else if k = i + 1 then tpsd i x else 0 :=
  bas_cellB hi hx0 hx1 (fun _ => tpsd_left) (fun h => tpsd_right h) k

lemma vecF_cellB (c : List ℤ) {i : ℕ} (hi : i ≤ 43) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) :
    vecF c x = cof c i * (1 - tlin i x) + cof c (i + 1) * tlin i x := by
  unfold vecF
  simp_rw [elin_cellB hi hx0 hx1]
  exact sum_two (by omega) _ _

lemma matF_cellB (M : List (List ℤ)) {i j : ℕ} (hi : i ≤ 43) (hj : j ≤ 43) {x y : ℝ}
    (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (hy0 : g j ≤ y) (hy1 : y ≤ g (j + 1)) :
    matF M x y = (1 - tpsd i x) * (1 - tpsd j y) * ent M i j + (1 - tpsd i x) * tpsd j y * ent M i (j + 1)
      + tpsd i x * (1 - tpsd j y) * ent M (i + 1) j + tpsd i x * tpsd j y * ent M (i + 1) (j + 1) := by
  unfold matF
  have inner : ∀ a, ∑ b ∈ range 45, epsd x a * ent M a b * epsd y b
      = epsd x a * (ent M a j * (1 - tpsd j y) + ent M a (j + 1) * tpsd j y) := by
    intro a
    simp_rw [epsd_cellB hj hy0 hy1, mul_assoc]
    rw [← Finset.mul_sum, sum_two (f := fun b => ent M a b) (by omega)]
  simp_rw [inner]
  have := sum_two (f := fun a => ent M a j * (1 - tpsd j y) + ent M a (j + 1) * tpsd j y) (i := i) (by omega)
    (1 - tpsd i x) (tpsd i x)
  simp_rw [epsd_cellB hi hx0 hx1]
  rw [show (∑ a ∈ range 45, (if a = i then 1 - tpsd i x else if a = i + 1 then tpsd i x else 0) *
      (ent M a j * (1 - tpsd j y) + ent M a (j + 1) * tpsd j y))
      = ∑ a ∈ range 45, (ent M a j * (1 - tpsd j y) + ent M a (j + 1) * tpsd j y) *
      (if a = i then 1 - tpsd i x else if a = i + 1 then tpsd i x else 0) from
      Finset.sum_congr rfl fun _ _ => mul_comm _ _, this]
  ring

lemma psiC_cellB {i : ℕ} (hi : i ≤ 43) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) :
    psiC x = if 19 ≤ i then (x - 83 / 250) * hb x else 0 := by
  unfold psiC
  split_ifs with h
  · rw [max_eq_left]
    have := g_mono h (by omega); rw [g19] at this; linarith
  · rw [max_eq_right, zero_mul]
    have := g_mono (i := i + 1) (j := 19) (by omega) (by omega); rw [g19] at this; linarith

/-- the two sides on a cell, eight atoms -/
lemma side_cellB (nm : ℕ) {i : ℕ} (hi : i ≤ 43) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1))
    {z : ℕ → ℝ} {vc vp vh : ℕ} (hc : vc < 8) (hp : vp < 8) (hh : vh < 8) (hzc : z vc = x) (hzh : z vh = hb x)
    (hzp : z vp = Real.sqrt (hb x / hb (g 1))) :
    let S := mkSideB rops (sideR nm i) (i == 0) (i == 43) vc vp vh
    Lin.ev8 S.tl z = tlin i x ∧ Lin.ev8 S.om z = 1 - tlin i x ∧
    Lin.ev8 S.tp z = tpsd i x ∧ Lin.ev8 S.omp z = 1 - tpsd i x ∧ Lin.ev8 S.h z = hb x ∧
    Lin.ev8 S.phi z = cof (cphi nm) i * (1 - tlin i x) + cof (cphi nm) (i + 1) * tlin i x ∧
    Lin.ev8 S.w z = cof (cw nm) i * (1 - tlin i x) + cof (cw nm) (i + 1) * tlin i x ∧
    Lin.ev8 S.v z = cof (cv nm) i * (1 - tlin i x) + cof (cv nm) (i + 1) * tlin i x := by
  intro S
  have hW : (sideR nm i).a1 - (sideR nm i).a0 ≠ 0 := by
    simp only [sideR]
    split_ifs with hs
    · exact gW_ne hi
    · exact hW_ne' hi ((isSpec_iff i).not.mp hs)
  obtain ⟨e1, e2, e3, e4, e5, e6, e7, e8⟩ := sideB_ev (sideR nm i) z (i == 0) (i == 43) hc hp hh hW
  have hT : TvB (sideR nm i) z vc vh = tlin i x := by
    unfold TvB tlin
    simp only [sideR]
    by_cases hs : isSpec i = true
    · have hs' := (isSpec_iff i).mp hs
      simp only [hs, hs', ite_true, hzc]
    · have hs' := (isSpec_iff i).not.mp hs
      simp only [hs, hs', ite_false, Bool.false_eq_true, hzh]
  have hP : (if (i == 0) then z vp else TvB (sideR nm i) z vc vh) = tpsd i x := by
    rw [hT]; unfold tpsd
    by_cases h0 : i = 0
    · subst i; simp only [beq_self_eq_true, ite_true]; rw [hzp, tlin0]
    · simp only [h0, ite_false, beq_iff_eq]
  refine ⟨e1.trans hT, e2.trans (by rw [hT]), e3.trans hP, e4.trans (by rw [hP]), e5.trans hzh, ?_, ?_, ?_⟩
  · rw [e6, hT]; rfl
  · rw [e7, hT]; rfl
  · rw [e8, hT]; rfl

/-! ## the identity -/

lemma zB0 (x y : ℝ) : zB x y 0 = x := rfl
lemma zB1 (x y : ℝ) : zB x y 1 = y := rfl
lemma zB2 (x y : ℝ) : zB x y 2 = Real.sqrt (hb x / hb (g 1)) := rfl
lemma zB3 (x y : ℝ) : zB x y 3 = Real.sqrt (hb y / hb (g 1)) := rfl
lemma zB4 (x y : ℝ) : zB x y 4 = hb (sR x y) := rfl
lemma zB5 (x y : ℝ) : zB x y 5 = hb (rR x y) := rfl
lemma zB6 (x y : ℝ) : zB x y 6 = hb x := rfl
lemma zB7 (x y : ℝ) : zB x y 7 = hb y := rfl

theorem G_eqB (nm which : ℕ) {i j : ℕ} (hi : i ≤ 43) (hj : j ≤ 43) {x y : ℝ}
    (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (hy0 : g j ≤ y) (hy1 : y ≤ g (j + 1)) (hxy : x ≤ y) :
    Fr8 (RB8 nm which i j) (zB x y) = Ge nm which x y := by
  set z := zB x y with hz
  obtain ⟨t1, o1, tp1, op1, h1, p1, w1, v1⟩ := side_cellB nm hi hx0 hx1 (z := z) (vc := 0) (vp := 2) (vh := 6)
    (by norm_num) (by norm_num) (by norm_num) rfl rfl rfl
  obtain ⟨t2, o2, tp2, op2, h2, p2, w2, v2⟩ := side_cellB nm hj hy0 hy1 (z := z) (vc := 1) (vp := 3) (vh := 7)
    (by norm_num) (by norm_num) (by norm_num) rfl rfl rfl
  have z0 : Lin.ev8 (Lin.var rops 0) z = x := ev8_var z (by norm_num)
  have z1 : Lin.ev8 (Lin.var rops 1) z = y := ev8_var z (by norm_num)
  have z4 : Lin.ev8 (Lin.var rops 4) z = hb (sR x y) := ev8_var z (by norm_num)
  have z5 : Lin.ev8 (Lin.var rops 5) z = hb (rR x y) := ev8_var z (by norm_num)
  have r1 : Rth thC x y = hb (rR x y) := by
    unfold Rth; rw [max_eq_right hxy]; apply congrArg hb; unfold rR sR thR thC; ring
  have r0 : Rth 0 x y = hb (sR x y) := by
    unfold Rth; apply congrArg hb; unfold sR; ring
  have hP := matF_cellB (cP nm) hi hj hx0 hx1 hy0 hy1
  have hS := matF_cellB (cS nm) hi hj hx0 hx1 hy0 hy1
  have fx := fun c => vecF_cellB c hi hx0 hx1
  have fy := fun c => vecF_cellB c hj hy0 hy1
  have px := psiC_cellB hi hx0 hx1
  have py := psiC_cellB hj hy0 hy1
  unfold RB8 coeffsB Ge G2e G1fun Qfun
  simp only [pairR]
  simp only [r1, r0, hP, hS, fx, fy, px, py]
  split_ifs <;>
    simp only [Fr8_add, Fr8_sub, Fr8_scale, Fr8_prod, Fr8_of, ev8_add, ev8_sub, ev8_scale, ev8_cst, z0, z1, z4,
      z5, t1, o1, tp1, op1, h1, p1, w1, v1, t2, o2, tp2, op2, h2, p2, w2, v2, KR, rops_mul, lamC, plimC] <;>
    ring

end UCFormal.PCC
