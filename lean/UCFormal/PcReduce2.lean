module

public import UCFormal.PcReduce1

@[expose] public section

/-!
# Reduction lemma, part 2: on a cell pair, `F(z)` with the exact coefficients *is* the inequality

For `x ≤ y`, `x ∈ [g_i, g_{i+1}]`, `y ∈ [g_j, g_{j+1}]`, `1 ≤ i, j ≤ 42`:
`Fr (coeffsG rops KR nm which i j (pairR nm i j)) (zR (RS i) (RS j) x y)` equals `G1fun …` (`which = 1`)
or the second inequality of certificate `nm`, with `P = matF`, `φ = vecF`, … built from `PcData`.
-/

open Finset Real UCFormal.FC UCFormal.PC

namespace UCFormal.PCC

/-! ## evaluation of affine and quadratic forms -/

noncomputable def Lin.ev (A : Lin ℝ) (z : ℕ → ℝ) : ℝ := A.c + ∑ k ∈ range 6, A.a k * z k

def toR (Q : Quad ℝ) : RCoef := ⟨Q.c, Q.a, Q.q⟩

section ev
variable (z : ℕ → ℝ)

lemma rops_add (a b : ℝ) : rops.add a b = a + b := rfl
lemma rops_sub (a b : ℝ) : rops.sub a b = a - b := rfl
lemma rops_mul (a b : ℝ) : rops.mul a b = a * b := rfl
lemma rops_inv (a : ℝ) : rops.inv a = 1 / a := rfl
lemma rops_zero : rops.zero = 0 := rfl
lemma rops_one : rops.one = 1 := rfl

lemma ev_var {k : ℕ} (hk : k < 6) : Lin.ev (Lin.var rops k) z = z k := by
  interval_cases k <;> simp [Lin.ev, Lin.var, rops, Finset.sum_range_succ]

lemma ev_cst (c : ℝ) : Lin.ev (Lin.cst rops c) z = c := by simp [Lin.ev, Lin.cst, rops]

lemma ev_add (A B : Lin ℝ) : Lin.ev (Lin.add rops A B) z = Lin.ev A z + Lin.ev B z := by
  simp only [Lin.ev, Lin.add, rops, add_mul, Finset.sum_add_distrib]; ring

lemma ev_sub (A B : Lin ℝ) : Lin.ev (Lin.sub rops A B) z = Lin.ev A z - Lin.ev B z := by
  simp only [Lin.ev, Lin.sub, rops, sub_mul, Finset.sum_sub_distrib]; ring

lemma ev_scale (s : ℝ) (A : Lin ℝ) : Lin.ev (Lin.scale rops s A) z = s * Lin.ev A z := by
  simp only [Lin.ev, Lin.scale, rops, mul_add, Finset.mul_sum, mul_assoc]

lemma Fr_of (A : Lin ℝ) : Fr (toR (Quad.of rops A)) z = Lin.ev A z := by
  simp [Fr, toR, Quad.of, Lin.ev, rops]

lemma Fr_eq' (R : RCoef) : Fr R z = R.c + (∑ k ∈ range 6, R.a k * z k
    + ∑ k ∈ range 6, ∑ l ∈ range 6, R.q k l * (if k ≤ l then z k * z l else 0)) := by
  unfold Fr; simp only [mul_ite, mul_zero]

lemma Fr_add (A B : Quad ℝ) : Fr (toR (Quad.add rops A B)) z = Fr (toR A) z + Fr (toR B) z := by
  simp only [Fr_eq', toR, Quad.add, rops, add_mul, Finset.sum_add_distrib]; ring

lemma Fr_sub (A B : Quad ℝ) : Fr (toR (Quad.sub rops A B)) z = Fr (toR A) z - Fr (toR B) z := by
  simp only [Fr_eq', toR, Quad.sub, rops, sub_mul, Finset.sum_sub_distrib]; ring

lemma Fr_scale (s : ℝ) (A : Quad ℝ) : Fr (toR (Quad.scale rops s A)) z = s * Fr (toR A) z := by
  simp only [Fr_eq', toR, Quad.scale, rops, mul_assoc, ← Finset.mul_sum]; ring

lemma Fr_prod (A B : Lin ℝ) : Fr (toR (Quad.prod rops A B)) z = Lin.ev A z * Lin.ev B z := by
  simp [Fr, toR, Quad.prod, Lin.ev, rops, Finset.sum_range_succ]
  ring

end ev

/-! ## one side -/

noncomputable def Tv (s : SideIn ℝ) (z : ℕ → ℝ) (vt vh : ℕ) : ℝ :=
  if s.spec then 1 / (s.a1 - s.a0) * (z vt - s.a0) else z vh

lemma side_ev (s : SideIn ℝ) (z : ℕ → ℝ) {vt vh : ℕ} (ht : vt < 6) (hh : vh < 6) :
    Lin.ev (mkSide rops s vt vh).tl z = Tv s z vt vh ∧
    Lin.ev (mkSide rops s vt vh).om z = 1 - Tv s z vt vh ∧
    Lin.ev (mkSide rops s vt vh).h z = (if s.spec then z vh else s.a0 + (s.a1 - s.a0) * Tv s z vt vh) ∧
    Lin.ev (mkSide rops s vt vh).phi z = s.phi0 * (1 - Tv s z vt vh) + s.phi1 * Tv s z vt vh ∧
    Lin.ev (mkSide rops s vt vh).w z = s.w0 * (1 - Tv s z vt vh) + s.w1 * Tv s z vt vh ∧
    Lin.ev (mkSide rops s vt vh).v z = s.v0 * (1 - Tv s z vt vh) + s.v1 * Tv s z vt vh := by
  have htl : Lin.ev (mkSide rops s vt vh).tl z = Tv s z vt vh := by
    simp only [mkSide, Tv]
    split_ifs <;> simp only [ev_scale, ev_sub, ev_var z ht, ev_var z hh, ev_cst, rops_inv, rops_sub]
  have hom : Lin.ev (mkSide rops s vt vh).om z = 1 - Tv s z vt vh := by
    rw [← htl]; simp only [mkSide]; rw [ev_sub, ev_cst, rops_one]
  refine ⟨htl, hom, ?_, ?_, ?_, ?_⟩
  · have e : (mkSide rops s vt vh).h = if s.spec then Lin.var rops vh else
        Lin.add rops (Lin.cst rops s.a0) (Lin.scale rops (rops.sub s.a1 s.a0) (mkSide rops s vt vh).tl) := rfl
    rw [e]; split_ifs
    · exact ev_var z hh
    · rw [ev_add, ev_cst, ev_scale, htl, rops_sub]
  all_goals
    simp only [mkSide] at htl hom ⊢
    rw [ev_add, ev_scale, ev_scale, htl, hom]

/-! ## grid facts on a cell -/

noncomputable def RS (i : ℕ) : RSide := ⟨isSpec i, hb (g i), 1 / (hb (g (i + 1)) - hb (g i))⟩

lemma isSpec_iff (i : ℕ) : isSpec i = true ↔ (i = 32 ∨ i = 33) := by simp [isSpec]

lemma hW_ne {i : ℕ} (hi : i ≤ 42) (hs : ¬ (i = 32 ∨ i = 33)) : hb (g (i + 1)) - hb (g i) ≠ 0 := by
  have hlt := g_strict i (by omega)
  rcases g_cases i (by omega) with h | ⟨_, h0, h1⟩ | ⟨_, h0, h1⟩
  · exact absurd h hs
  · exact sub_ne_zero.mpr (hb_smono h0 hlt h1).ne'
  · exact sub_ne_zero.mpr (hb_santi h0 hlt h1).ne

lemma gW_ne {i : ℕ} (hi : i ≤ 43) : g (i + 1) - g i ≠ 0 := sub_ne_zero.mpr (g_strict i (by omega)).ne'

lemma tlin_left {k : ℕ} : tlin k (g k) = 0 := by unfold tlin; split_ifs <;> simp

lemma tlin_right {i : ℕ} (hi : i ≤ 42) : tlin i (g (i + 1)) = 1 := by
  unfold tlin; split_ifs with h
  · exact div_self (gW_ne (by omega))
  · exact div_self (hW_ne hi h)

lemma cellOf_eq {i : ℕ} (hi : i ≤ 43) {x : ℝ} (h0 : g i ≤ x) (h1 : ∀ k, i < k → k ≤ 43 → x < g k) :
    cellOf x = i := by
  classical
  unfold cellOf
  rw [Nat.findGreatest_eq_iff]
  refine ⟨hi, fun _ => h0, fun k hk hk' => not_le.mpr (h1 k hk hk')⟩

/-- on the closed cell `[g_i, g_{i+1}]` the hat basis is the one of cell `i` -/
lemma bas_cell {t : ℕ → ℝ → ℝ} {i : ℕ} (hi : i ≤ 42) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1))
    (ht0 : t (i + 1) (g (i + 1)) = 0) (ht1 : t i (g (i + 1)) = 1) (k : ℕ) :
    bas t x k = if k = i then 1 - t i x else if k = i + 1 then t i x else 0 := by
  rcases hx1.lt_or_eq with hlt | heq
  · have hc : cellOf x = i := cellOf_eq (by omega) hx0 fun k hk hk' =>
      hlt.trans_le (g_mono (by omega) (by omega))
    unfold bas; rw [hc]
  · have hc : cellOf x = i + 1 := cellOf_eq (by omega) heq.ge fun k hk hk' => by
      rw [heq]; exact lt_of_lt_of_le (g_strict (i + 1) (by omega)) (g_mono (by omega) (by omega))
    unfold bas; rw [hc, heq, ht0, ht1]
    split_ifs <;> first | ring1 | (exfalso; omega)

lemma elin_cell {i : ℕ} (hi : i ≤ 42) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (k : ℕ) :
    elin x k = if k = i then 1 - tlin i x else if k = i + 1 then tlin i x else 0 :=
  bas_cell hi hx0 hx1 tlin_left (tlin_right hi) k

lemma epsd_cell {i : ℕ} (hi1 : 1 ≤ i) (hi : i ≤ 42) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (k : ℕ) :
    epsd x k = if k = i then 1 - tlin i x else if k = i + 1 then tlin i x else 0 := by
  have e : ∀ m, 1 ≤ m → tpsd m = tlin m := fun m hm => by
    funext y; unfold tpsd; rw [if_neg (by omega)]
  have := bas_cell (t := tpsd) hi hx0 hx1 (by rw [e (i + 1) (by omega)]; exact tlin_left)
    (by rw [e i hi1]; exact tlin_right hi) k
  unfold epsd; rw [this, e i hi1]

lemma sum_two {f : ℕ → ℝ} {i : ℕ} (hi : i + 1 < 45) (A B : ℝ) :
    ∑ k ∈ range 45, f k * (if k = i then A else if k = i + 1 then B else 0) = f i * A + f (i + 1) * B := by
  rw [Finset.sum_eq_add i (i + 1) (by omega)]
  · simp
  · intro c _ hc; rw [if_neg hc.1, if_neg hc.2, mul_zero]
  · intro h; exact absurd (Finset.mem_range.mpr (by omega)) h
  · intro h; exact absurd (Finset.mem_range.mpr hi) h

lemma vecF_cell (c : List ℤ) {i : ℕ} (hi : i ≤ 42) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) :
    vecF c x = cof c i * (1 - tlin i x) + cof c (i + 1) * tlin i x := by
  unfold vecF
  simp_rw [elin_cell hi hx0 hx1]
  exact sum_two (by omega) _ _

lemma matF_cell (M : List (List ℤ)) {i j : ℕ} (hi1 : 1 ≤ i) (hi : i ≤ 42) (hj1 : 1 ≤ j) (hj : j ≤ 42) {x y : ℝ}
    (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (hy0 : g j ≤ y) (hy1 : y ≤ g (j + 1)) :
    matF M x y = (1 - tlin i x) * (1 - tlin j y) * ent M i j + (1 - tlin i x) * tlin j y * ent M i (j + 1)
      + tlin i x * (1 - tlin j y) * ent M (i + 1) j + tlin i x * tlin j y * ent M (i + 1) (j + 1) := by
  unfold matF
  have inner : ∀ a, ∑ b ∈ range 45, epsd x a * ent M a b * epsd y b
      = epsd x a * (ent M a j * (1 - tlin j y) + ent M a (j + 1) * tlin j y) := by
    intro a
    simp_rw [epsd_cell hj1 hj hy0 hy1, mul_assoc]
    rw [← Finset.mul_sum, sum_two (f := fun b => ent M a b) (by omega)]
  simp_rw [inner]
  have := sum_two (f := fun a => ent M a j * (1 - tlin j y) + ent M a (j + 1) * tlin j y) (i := i) (by omega)
    (1 - tlin i x) (tlin i x)
  simp_rw [epsd_cell hi1 hi hx0 hx1]
  rw [show (∑ a ∈ range 45, (if a = i then 1 - tlin i x else if a = i + 1 then tlin i x else 0) *
      (ent M a j * (1 - tlin j y) + ent M a (j + 1) * tlin j y))
      = ∑ a ∈ range 45, (ent M a j * (1 - tlin j y) + ent M a (j + 1) * tlin j y) *
      (if a = i then 1 - tlin i x else if a = i + 1 then tlin i x else 0) from
      Finset.sum_congr rfl fun _ _ => mul_comm _ _, this]
  ring

lemma g19 : g 19 = 83 / 250 := by norm_num [g, gList]

lemma psiC_cell {i : ℕ} (hi : i ≤ 42) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) :
    psiC x = if 19 ≤ i then (x - 83 / 250) * hb x else 0 := by
  unfold psiC
  split_ifs with h
  · rw [max_eq_left]
    have := g_mono h (by omega); rw [g19] at this; linarith
  · rw [max_eq_right, zero_mul]
    have := g_mono (i := i + 1) (j := 19) (by omega) (by omega); rw [g19] at this; linarith

/-- the two sides on a cell -/
lemma side_cell (nm : ℕ) {i : ℕ} (hi : 1 ≤ i) (hi' : i ≤ 42) {x : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1))
    {z : ℕ → ℝ} {vt vh : ℕ} (ht : vt < 6) (hh : vh < 6) (hzt : z vt = x) (hzh : z vh = kf (RS i) x) :
    Lin.ev (mkSide rops (sideR nm i) vt vh).tl z = tlin i x ∧
    Lin.ev (mkSide rops (sideR nm i) vt vh).om z = 1 - tlin i x ∧
    Lin.ev (mkSide rops (sideR nm i) vt vh).h z = hb x ∧
    Lin.ev (mkSide rops (sideR nm i) vt vh).phi z = cof (cphi nm) i * (1 - tlin i x) + cof (cphi nm) (i + 1) * tlin i x ∧
    Lin.ev (mkSide rops (sideR nm i) vt vh).w z = cof (cw nm) i * (1 - tlin i x) + cof (cw nm) (i + 1) * tlin i x ∧
    Lin.ev (mkSide rops (sideR nm i) vt vh).v z = cof (cv nm) i * (1 - tlin i x) + cof (cv nm) (i + 1) * tlin i x := by
  obtain ⟨e1, e2, e3, e4, e5, e6⟩ := side_ev (sideR nm i) z ht hh
  have hT : Tv (sideR nm i) z vt vh = tlin i x := by
    unfold Tv tlin
    simp only [sideR, kf, RS] at hzh ⊢
    by_cases hs : isSpec i = true
    · have hs' := (isSpec_iff i).mp hs
      simp only [hs, hs', ite_true] at hzh ⊢
      rw [hzt]; ring
    · have hs' := (isSpec_iff i).not.mp hs
      simp only [hs, hs', ite_false, Bool.false_eq_true] at hzh ⊢
      rw [hzh]; ring
  have hH : (if (sideR nm i).spec then z vh else (sideR nm i).a0 + ((sideR nm i).a1 - (sideR nm i).a0) *
      Tv (sideR nm i) z vt vh) = hb x := by
    rw [hT]
    simp only [sideR, kf, RS] at hzh ⊢
    by_cases hs : isSpec i = true
    · simp only [hs, ite_true] at hzh ⊢
      exact hzh
    · have hs' := (isSpec_iff i).not.mp hs
      simp only [hs, hs', ite_false, Bool.false_eq_true]
      have hW := hW_ne hi' hs'
      unfold tlin; simp only [hs', ite_false]; field_simp; ring
  refine ⟨e1.trans hT, e2.trans (by rw [hT]), e3.trans hH, ?_, ?_, ?_⟩
  · rw [e4, hT]; rfl
  · rw [e5, hT]; rfl
  · rw [e6, hT]; rfl

/-! ## the identity -/

noncomputable def G2e (nm : ℕ) (x y : ℝ) : ℝ :=
  if nm = 0 then
    Qfun (matF (cP nm)) (matF (cS nm)) (vecF (cphi nm)) (vecF (cw nm)) x y + (33083 / 50000000) * ((hb x + hb y) / 2)
  else if nm = 1 then
    Qfun (matF (cP nm)) (matF (cS nm)) (vecF (cphi nm)) (vecF (cw nm)) x y + (33083 / 50000000) * ((hb x + hb y) / 2)
      - (94691 / 2000000) * ((psiC x + psiC y) / 2)
  else if nm = 2 then
    Qfun (matF (cP nm)) (matF (cS nm)) (vecF (cphi nm)) (vecF (cw nm)) x y - (152303 / 10000000) * ((hb x + hb y) / 2)
      - (3 / 10 - hb x) * vecF (cv nm) y - (3 / 10 - hb y) * vecF (cv nm) x
  else
    Qfun (matF (cP nm)) (matF (cS nm)) (vecF (cphi nm)) (vecF (cw nm)) x y + (33083 / 50000000) * ((hb x + hb y) / 2)
      - (36061 / 2000000) * ((hb x + hb y) / 2 - 21 / 25)
      - (hb x - 21 / 25) * vecF (cv nm) y - (hb y - 21 / 25) * vecF (cv nm) x

/-- `G_1` (`which = 1`) or `G_2` of certificate `nm` -/
noncomputable def Ge (nm which : ℕ) (x y : ℝ) : ℝ :=
  if which = 1 then G1fun (matF (cP nm)) (vecF (cphi nm)) x y else G2e nm x y

theorem G_eq (nm which : ℕ) {i j : ℕ} (hi : 1 ≤ i) (hi' : i ≤ 42) (hj : 1 ≤ j) (hj' : j ≤ 42) {x y : ℝ}
    (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (hy0 : g j ≤ y) (hy1 : y ≤ g (j + 1)) (hxy : x ≤ y) :
    Fr (toR (coeffsG rops KR nm which i j (pairR nm i j))) (zR (RS i) (RS j) x y) = Ge nm which x y := by
  set z := zR (RS i) (RS j) x y with hz
  obtain ⟨t1, o1, h1, p1, w1, v1⟩ := side_cell nm hi hi' hx0 hx1 (z := z) (vt := 0) (vh := 2)
    (by norm_num) (by norm_num) rfl rfl
  obtain ⟨t2, o2, h2, p2, w2, v2⟩ := side_cell nm hj hj' hy0 hy1 (z := z) (vt := 1) (vh := 3)
    (by norm_num) (by norm_num) rfl rfl
  have z0 : Lin.ev (Lin.var rops 0) z = x := ev_var z (by norm_num)
  have z1 : Lin.ev (Lin.var rops 1) z = y := ev_var z (by norm_num)
  have z4 : Lin.ev (Lin.var rops 4) z = hb (sR x y) := ev_var z (by norm_num)
  have z5 : Lin.ev (Lin.var rops 5) z = hb (rR x y) := ev_var z (by norm_num)
  have r1 : Rth thC x y = hb (rR x y) := by
    unfold Rth; rw [max_eq_right hxy]; apply congrArg hb; unfold rR sR thR thC; ring
  have r0 : Rth 0 x y = hb (sR x y) := by
    unfold Rth; apply congrArg hb; unfold sR; ring
  have hP := matF_cell (cP nm) hi hi' hj hj' hx0 hx1 hy0 hy1
  have hS := matF_cell (cS nm) hi hi' hj hj' hx0 hx1 hy0 hy1
  have fx := fun c => vecF_cell c hi' hx0 hx1
  have fy := fun c => vecF_cell c hj' hy0 hy1
  have px := psiC_cell hi' hx0 hx1
  have py := psiC_cell hj' hy0 hy1
  unfold coeffsG Ge G2e G1fun Qfun
  simp only [pairR]
  simp only [r1, r0, hP, hS, fx, fy, px, py]
  split_ifs <;>
    simp only [Fr_add, Fr_sub, Fr_scale, Fr_prod, Fr_of, ev_add, ev_sub, ev_scale, ev_cst, z0, z1, z4, z5,
      t1, o1, h1, p1, w1, v1, t2, o2, h2, p2, w2, v2, KR, rops_mul, lamC, plimC] <;>
    ring

end UCFormal.PCC
