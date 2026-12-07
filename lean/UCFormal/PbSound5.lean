module

public import UCFormal.PbSound4

@[expose] public section

/-!
# Boundary soundness, part 5: candidates, rectangle and triangle checkers

`candBox_sound`: every candidate (the polynomial itself, the tangent and the chord relaxation) is a lower
bound of `F(z)` with enclosed coefficients, so `passAny` certifies `0 ≤ F(z)` on the box.
`taskR_sound`, `taskD_sound`: a successful rectangle / triangle task gives `0 ≤ Ge` on the cell pair.
-/

open Finset Real UCFormal.FC UCFormal.PC

namespace UCFormal.PCC

/-! ## the relaxed atom -/

noncomputable def k0R (which : ℕ) : ℝ := if which = 2 then 1 else 1 - thR

lemma mem_k0I (which : ℕ) : Mem (k0I which) (k0R which) := by
  unfold k0I k0R; split_ifs
  · exact mem_oneI
  · exact mem_omtP

lemma k0R_pos (which : ℕ) : 0 < k0R which := by unfold k0R thR; split_ifs <;> norm_num
lemma k0R_le (which : ℕ) : k0R which ≤ 1 := by unfold k0R thR; split_ifs <;> norm_num
lemma relK_lt (which : ℕ) : relK which < 8 := by unfold relK; split_ifs <;> norm_num

lemma atom_eq {which : ℕ} (hw : which = 1 ∨ which = 2) (x y : ℝ) :
    y + k0R which * x * (1 - y) = if which = 2 then sR x y else rR x y := by
  rcases hw with rfl | rfl
  · simp only [k0R, rR, sR, thR]; norm_num; ring
  · simp only [k0R, sR]; norm_num; ring

lemma zB_relK {which : ℕ} (hw : which = 1 ∨ which = 2) (x y : ℝ) :
    zB x y (relK which) = hb (y + k0R which * x * (1 - y)) := by
  rw [atom_eq hw]
  rcases hw with rfl | rfl
  · rfl
  · rfl

lemma atom_le {which : ℕ} (hw : which = 1 ∨ which = 2) {x y x' y' : ℝ} (hx : x ≤ x') (hy : y ≤ y')
    (hx1 : x' ≤ 1) (hy1 : y' ≤ 1) (hx0 : 0 ≤ x) (hy0 : 0 ≤ y) :
    y + k0R which * x * (1 - y) ≤ if which = 2 then sR x' y' else rR x' y' := by
  rw [atom_eq hw]
  split_ifs
  · exact sR_mono hx hy hx1 hy1 hx0 hy0
  · exact rR_mono hx hy hx1 hy1 hx0 hy0

/-! ## the two relaxations -/

lemma relaxTan_sound {C : Coef} {R : RCoef} (hC : CMem8 C R) {which : ℕ} (hw : which = 1 ∨ which = 2)
    (hl : linOk C (relK which) = true) {D : I} {d : ℝ} (hD : Mem D d) {x y q1 : ℝ}
    (hx0 : 0 ≤ x) (hy0 : 0 ≤ y) (hy1 : y ≤ 1)
    (hq : y + k0R which * x * (1 - y) ≤ q1) (hq1 : q1 < 1) (hd : d ≤ hb1 q1) :
    ∃ R', CMem8 (relaxTan C which D) R' ∧ Fr8 R' (zB x y) ≤ Fr8 R (zB x y) := by
  have hk := relK_lt which
  have hlam := (linOk_sound hC hk hl).1
  have ha := hC.2.1 (relK which) hk
  have hc : Mem (mul (mul (get C.a (relK which)) (k0I which)) D) (R.a (relK which) * k0R which * d) :=
    mem_mul (mem_mul ha (mem_k0I which)) hD
  refine ⟨raddQ (raddA (raddA (rsetA R (relK which) 0) 7 (R.a (relK which))) 0
    (R.a (relK which) * k0R which * d)) 0 1 (-(R.a (relK which) * k0R which * d)),
    CMem8_addQ (CMem8_addA (CMem8_addA (CMem8_setA hC (relK which) mem_zero) (by norm_num) ha) (by norm_num) hc)
      0 1 (mem_neg hc), ?_⟩
  rw [Fr8_raddQ _ _ (by norm_num) (by norm_num), Fr8_raddA _ _ (by norm_num), Fr8_raddA _ _ (by norm_num),
    Fr8_rsetA _ _ hk, zB_relK hw, zB0, zB1, zB7]
  have t := tan_ineq (b := k0R which * x * (1 - y)) hy0
    (mul_nonneg (mul_nonneg (k0R_pos which).le hx0) (by linarith)) hq hq1 hd
  nlinarith [mul_le_mul_of_nonneg_left t hlam]

lemma relaxChord_sound {C : Coef} {R : RCoef} (hC : CMem8 C R) {which : ℕ} (hw : which = 1 ∨ which = 2)
    (hl : linOk C (relK which) = true) {Lam : I} {Λ : ℝ} (hL : Mem Lam Λ) {x y : ℝ}
    (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (hy0 : 0 ≤ y) (hy1 : y ≤ 1)
    (hΛ : 0 < 1 - k0R which * x → Λ ≤ Real.log (1 / (1 - k0R which * x)) / Real.log 2) :
    ∃ R', CMem8 (relaxChord C which Lam) R' ∧ Fr8 R' (zB x y) ≤ Fr8 R (zB x y) := by
  have hk := relK_lt which
  have hlam := (linOk_sound hC hk hl).1
  have ha := hC.2.1 (relK which) hk
  have hlk := mem_mul ha (mem_k0I which)
  have hll := mem_mul ha hL
  have hllk := mem_mul hll (mem_k0I which)
  set lam := R.a (relK which) with hlamdef
  set k0 := k0R which with hk0def
  refine ⟨raddQ (raddA (raddA (raddQ (raddA (rsetC (rsetA R (relK which) 0) (R.c + lam * Λ)) 7 lam) 0 7
    (-(lam * k0))) 1 (-(lam * Λ))) 0 (-(lam * Λ * k0))) 0 1 (lam * Λ * k0),
    CMem8_addQ (CMem8_addA (CMem8_addA (CMem8_addQ (CMem8_addA (CMem8_setC (CMem8_setA hC (relK which) mem_zero)
      (mem_add hC.1 hll)) (by norm_num) ha) 0 7 (mem_neg hlk)) (by norm_num) (mem_neg hll)) (by norm_num)
      (mem_neg hllk)) 0 1 hllk, ?_⟩
  rw [Fr8_raddQ _ _ (by norm_num) (by norm_num), Fr8_raddA _ _ (by norm_num), Fr8_raddA _ _ (by norm_num),
    Fr8_raddQ _ _ (by norm_num) (by norm_num), Fr8_raddA _ _ (by norm_num), Fr8_rsetC, Fr8_rsetA _ _ hk,
    zB_relK hw, zB0, zB1, zB7]
  have hk1 := k0R_le which
  have hc0 : 0 ≤ 1 - k0 * x := by nlinarith
  have ch := hb_chord (c := 1 - k0 * x) (v := 1 - y) hc0 (by nlinarith [(k0R_pos which).le]) (by linarith)
    (by linarith) hΛ
  rw [hb_symm] at ch
  have e : (1 - k0 * x) * (1 - y) = 1 - (y + k0 * x * (1 - y)) := by ring
  rw [e, hb_symm] at ch
  have ec : (rsetA R (relK which) 0).c = R.c := rfl
  rw [ec]
  nlinarith [mul_le_mul_of_nonneg_left ch hlam]

/-! ## the constants of the chord: `lamLo`, `cOf` -/

lemma mem_lnI {T : I} {t : ℝ} (ht : Mem T t) (hp : 0 < T.1) : Mem (lnI T) (Real.log t) := by
  have hO := O_pos
  have h12 : (T.1 : ℝ) ≤ T.2 := by have := ht.1.trans ht.2; exact_mod_cast (by exact_mod_cast this : (T.1 : ℝ) ≤ T.2)
  have h2 : 0 < T.2 := by have : T.1 ≤ T.2 := by exact_mod_cast h12
                          omega
  have hp' : (0 : ℝ) < T.1 := by exact_mod_cast hp
  have tpos : 0 < t := by
    have := ht.1; by_contra hn; push_neg at hn; nlinarith
  obtain ⟨a1, a2⟩ := logPt_spec T.1 hp
  obtain ⟨b1, b2⟩ := logPt_spec T.2 h2
  have l1 : Real.log ((T.1 : ℝ) / O) ≤ Real.log t :=
    Real.log_le_log (by positivity) (by rw [div_le_iff₀ hO]; exact ht.1)
  have l2 : Real.log t ≤ Real.log ((T.2 : ℝ) / O) :=
    Real.log_le_log tpos (by rw [le_div_iff₀ hO]; exact ht.2)
  unfold lnI
  exact ⟨a1.trans (by nlinarith), (by nlinarith : Real.log t * O ≤ Real.log ((T.2 : ℝ) / O) * O).trans b2⟩

lemma mem_il2 : Mem il2 (1 / Real.log 2) := mem_invI mem_ln2I ln2I_pos

lemma lamLo_point (c : QN) : lamLo c = ((lamLo c).1, (lamLo c).1) := by
  unfold lamLo; split_ifs <;> rfl

lemma lamLo_le {c0 : QN} (hc : QOK c0) {c : ℝ} (hc0 : 0 < c) (hcc : c ≤ qv c0) :
    ((lamLo c0).1 : ℝ) / O ≤ Real.log (1 / c) / Real.log 2 := by
  have hO := O_pos
  have hl1 := qv_le_one hc
  have base : 0 ≤ Real.log (1 / c) / Real.log 2 :=
    div_nonneg (Real.log_nonneg (by rw [le_div_iff₀ hc0]; linarith)) l2_pos.le
  unfold lamLo
  split_ifs with h1 h2
  · simpa [zero] using base
  · have hq := mem_qiv hc.1
    have hpos : 0 < qv c0 := by
      have a := hq.1
      have : (0 : ℝ) < (qiv c0).1 := by exact_mod_cast of_decide_eq_true h2
      by_contra hn; push_neg at hn; nlinarith
    have M := mem_mul (UCFormal.FC.mem_neg (mem_lnI hq (of_decide_eq_true h2))) mem_il2
    have l : -Real.log (qv c0) * (1 / Real.log 2) ≤ Real.log (1 / c) / Real.log 2 := by
      have e1 : Real.log (1 / c) = -Real.log c := by rw [one_div, Real.log_inv]
      have := Real.log_le_log hc0 hcc
      have e : -Real.log (qv c0) * (1 / Real.log 2) = -Real.log (qv c0) / Real.log 2 := by ring
      rw [e, e1]; exact div_le_div_of_nonneg_right (by linarith) l2_pos.le
    dsimp only
    rw [div_le_iff₀ hO]
    exact M.1.trans (by nlinarith)
  · simpa [zero] using base

lemma QOK_cOf (which : ℕ) {x0 : QN} (h : QOK x0) : QOK (cOf which x0) := by
  obtain ⟨a, b⟩ := h
  unfold cOf; split_ifs
  · exact ⟨a, Nat.sub_le _ _⟩
  · exact ⟨by simp only; omega, by simp only; omega⟩

lemma qv_cOf {which : ℕ} {x0 : QN} (h : QOK x0) : qv (cOf which x0) = 1 - k0R which * qv x0 := by
  obtain ⟨a, b⟩ := h
  have a' : (0 : ℝ) < x0.2 := by exact_mod_cast a
  unfold cOf qv k0R thR
  split_ifs
  · simp only; rw [Nat.cast_sub b]; field_simp
  · simp only; rw [Nat.cast_sub (by omega)]; push_cast; field_simp; ring

/-! ## rationals -/

lemma qlt_iff {a b : QN} (ha : 0 < a.2) (hb : 0 < b.2) : qlt a b = true ↔ qv a < qv b := by
  have ha' : (0 : ℝ) < a.2 := by exact_mod_cast ha
  have hb' : (0 : ℝ) < b.2 := by exact_mod_cast hb
  unfold qlt qv
  rw [decide_eq_true_iff, div_lt_div_iff₀ ha' hb']
  constructor <;> intro h <;> exact_mod_cast h

lemma QOK_of_le {q : QN} (h0 : 0 < q.2) (h1 : qv q ≤ 1) : QOK q := by
  refine ⟨h0, ?_⟩
  have h0' : (0 : ℝ) < q.2 := by exact_mod_cast h0
  unfold qv at h1; rw [div_le_one h0'] at h1; exact_mod_cast h1

lemma qv_qadd {a b : QN} (ha : 0 < a.2) (hb : 0 < b.2) : qv (qadd a b) = qv a + qv b := by
  have ha' : (0 : ℝ) < a.2 := by exact_mod_cast ha
  have hb' : (0 : ℝ) < b.2 := by exact_mod_cast hb
  unfold qadd qv; push_cast; field_simp

lemma qmin_spec {a b : QN} (ha : 0 < a.2) (hb : 0 < b.2) :
    0 < (qmin a b).2 ∧ qv (qmin a b) ≤ qv a ∧ qv (qmin a b) ≤ qv b ∧ (qv (qmin a b) = qv a ∨ qv (qmin a b) = qv b) := by
  unfold qmin
  split_ifs with h
  · have := (qlt_iff hb ha).mp h
    exact ⟨hb, this.le, le_rfl, Or.inr rfl⟩
  · have : ¬ qv b < qv a := fun h' => h ((qlt_iff hb ha).mpr h')
    exact ⟨ha, le_rfl, not_lt.mp this, Or.inl rfl⟩

/-! ## candidates on a box -/

theorem candBox_sound {C : Coef} {R : RCoef} (hC : CMem8 C R) {which : ℕ} (hw : which = 1 ∨ which = 2)
    {i j : ℕ} {rel : Bool} (hrel : rel = true → linOk C (relK which) = true) {x0 x1 y0 y1 : QN}
    (a0 : QOK x0) (a1 : QOK x1) (b0 : QOK y0) (b1 : QOK y1) {x y : ℝ} (hx0 : qv x0 ≤ x) (hx1 : x ≤ qv x1)
    (hy0 : qv y0 ≤ y) (hy1 : y ≤ qv y1)
    (h : passAny (candBox C which i j rel x0 x1 y0 y1) (atoms4 x0 x1 y0 y1) = true) : 0 ≤ Fr8 R (zB x y) := by
  have hZ := atoms4_sound a0 a1 b0 b1 hx0 hx1 hy0 hy1
  have xn : 0 ≤ x := (qv_nonneg x0).trans hx0
  have yn : 0 ≤ y := (qv_nonneg y0).trans hy0
  have x1' : x ≤ 1 := hx1.trans (qv_le_one a1)
  have y1' : y ≤ 1 := hy1.trans (qv_le_one b1)
  apply passAny_sound h
  intro C' hC'
  simp only [candBox, List.mem_cons, List.mem_append] at hC'
  set q1 := (if which = 2 then sOf x1 y1 else rOf x1 y1) with hq1def
  rcases hC' with rfl | hT | hCh
  · exact ⟨R, hC, hZ, le_refl _⟩
  · split_ifs at hT with hc
    · rw [List.mem_singleton] at hT; subst hT
      simp only [Bool.and_eq_true] at hc
      obtain ⟨⟨⟨hr, -⟩, hq⟩, hp⟩ := hc
      have Q1 : QOK q1 := by rw [hq1def]; split_ifs
                             · exact QOK_sOf a1 b1
                             · exact QOK_rOf a1 b1
      have vq1 : qv q1 = if which = 2 then sR (qv x1) (qv y1) else rR (qv x1) (qv y1) := by
        rw [hq1def]; split_ifs
        · exact qv_sOf a1 b1
        · exact qv_rOf a1 b1
      have lt1 : qv q1 < 1 := by
        have := (qlt_iff Q1.1 (by norm_num : 0 < (1, 1).2)).mp hq
        simpa [qv] using this
      have hJs := (hJ_sound hp (mem_qiv Q1.1)).2.1
      set e := (hJ (qiv q1)).2.1.1 with hedef
      have hd : (e : ℝ) / O ≤ hb1 (qv q1) := by rw [div_le_iff₀ O_pos]; exact hJs.1
      obtain ⟨R', hR', hle⟩ := relaxTan_sound hC hw (hrel hr) (mem_point e) xn yn y1'
        (by rw [vq1]; exact atom_le hw hx1 hy1 (qv_le_one a1) (qv_le_one b1) xn yn) lt1 hd
      exact ⟨R', hR', hZ, hle⟩
    · simp at hT
  · split_ifs at hCh with hc
    · rw [List.mem_singleton] at hCh; subst hCh
      simp only [Bool.and_eq_true] at hc
      have Lp := lamLo_point (cOf which x0)
      have hL : Mem (lamLo (cOf which x0)) (((lamLo (cOf which x0)).1 : ℝ) / O) := by
        rw [Lp]; exact mem_point _
      obtain ⟨R', hR', hle⟩ := relaxChord_sound hC hw (hrel hc.1) hL xn x1' yn y1' (fun hcp => by
        rw [Lp]
        refine lamLo_le (QOK_cOf which a0) hcp ?_
        rw [qv_cOf a0]
        nlinarith [(k0R_pos which).le])
      exact ⟨R', hR', hZ, hle⟩
    · simp at hCh

/-! ## segments -/

def SegOK (X : Seg) : Prop := 0 < X.2.2 ∧ X.1 ≤ X.2.1 ∧ X.2.1 ≤ X.2.2

lemma QOK_lo {X : Seg} (h : SegOK X) : QOK (lo X) := ⟨h.1, h.2.1.trans h.2.2⟩
lemma QOK_hi {X : Seg} (h : SegOK X) : QOK (hi X) := ⟨h.1, h.2.2⟩
lemma SegOK_l {X : Seg} (h : SegOK X) : SegOK (lhalf X) := by
  obtain ⟨a, b, c⟩ := h; refine ⟨?_, ?_, ?_⟩ <;> simp only [lhalf] <;> omega
lemma SegOK_r {X : Seg} (h : SegOK X) : SegOK (rhalf X) := by
  obtain ⟨a, b, c⟩ := h; refine ⟨?_, ?_, ?_⟩ <;> simp only [rhalf] <;> omega

lemma seg_split {X : Seg} (h : SegOK X) {x : ℝ} (a : qv (lo X) ≤ x) (b : x ≤ qv (hi X)) :
    (qv (lo (lhalf X)) ≤ x ∧ x ≤ qv (hi (lhalf X))) ∨ (qv (lo (rhalf X)) ≤ x ∧ x ≤ qv (hi (rhalf X))) := by
  have hd : (0 : ℝ) < X.2.2 := by exact_mod_cast h.1
  have e1 : qv (lo (lhalf X)) = qv (lo X) := by
    simp only [qv, lo, lhalf]; push_cast; field_simp
  have e2 : qv (hi (rhalf X)) = qv (hi X) := by
    simp only [qv, hi, rhalf]; push_cast; field_simp
  have e3 : qv (hi (lhalf X)) = qv (lo (rhalf X)) := rfl
  rw [e1, e2, e3]
  rcases le_total x (qv (lo (rhalf X))) with h1 | h1
  · exact Or.inl ⟨a, h1⟩
  · exact Or.inr ⟨h1, b⟩

/-! ## the rectangle checker -/

theorem chkR_sound {C : Coef} {R : RCoef} (hC : CMem8 C R) {which : ℕ} (hw : which = 1 ∨ which = 2)
    {i j : ℕ} {rel : Bool} (hrel : rel = true → linOk C (relK which) = true) :
    ∀ (t : Tr) (X Y : Seg), SegOK X → SegOK Y → chkR C which i j rel t X Y = true →
      ∀ x y, qv (lo X) ≤ x → x ≤ qv (hi X) → qv (lo Y) ≤ y → y ≤ qv (hi Y) → 0 ≤ Fr8 R (zB x y)
  | .leaf, X, Y, hX, hY, h, x, y, a, b, c, d =>
      candBox_sound hC hw hrel (QOK_lo hX) (QOK_hi hX) (QOK_lo hY) (QOK_hi hY) a b c d h
  | .sx t1 t2, X, Y, hX, hY, h, x, y, a, b, c, d => by
      have h' : (chkR C which i j rel t1 (lhalf X) Y && chkR C which i j rel t2 (rhalf X) Y) = true := h
      rw [Bool.and_eq_true] at h'
      rcases seg_split hX a b with ⟨a', b'⟩ | ⟨a', b'⟩
      · exact chkR_sound hC hw hrel t1 _ _ (SegOK_l hX) hY h'.1 x y a' b' c d
      · exact chkR_sound hC hw hrel t2 _ _ (SegOK_r hX) hY h'.2 x y a' b' c d
  | .sy t1 t2, X, Y, hX, hY, h, x, y, a, b, c, d => by
      have h' : (chkR C which i j rel t1 X (lhalf Y) && chkR C which i j rel t2 X (rhalf Y)) = true := h
      rw [Bool.and_eq_true] at h'
      rcases seg_split hY c d with ⟨c', d'⟩ | ⟨c', d'⟩
      · exact chkR_sound hC hw hrel t1 _ _ hX (SegOK_l hY) h'.1 x y a b c' d'
      · exact chkR_sound hC hw hrel t2 _ _ hX (SegOK_r hY) h'.2 x y a b c' d'

/-! ## the triangle checker, coordinates `(x, d = y − x)` -/

theorem chkD_sound {C : Coef} {R : RCoef} (hC : CMem8 C R) {which : ℕ} (hw : which = 1 ∨ which = 2)
    {i : ℕ} {rel : Bool} (hrel : rel = true → linOk C (relK which) = true) {cap : QN} (hcap : QOK cap) :
    ∀ (t : Tr) (X D : Seg), SegOK X → SegOK D → chkD C which i rel cap t X D = true →
      ∀ x d, qv (lo X) ≤ x → x ≤ qv (hi X) → qv (lo D) ≤ d → d ≤ qv (hi D) → x + d ≤ qv cap →
        0 ≤ Fr8 R (zB x (x + d))
  | .leaf, X, D, hX, hD, h, x, d, a, b, c, e, f => by
      have h' : (qlt cap (dy0 X D) || passAny (candBox C which i i rel (lo X) (hi X) (dy0 X D) (dy1 cap X D))
          (atoms4 (lo X) (hi X) (dy0 X D) (dy1 cap X D))) = true := h
      have d0 : 0 < (dy0 X D).2 := Nat.mul_pos hX.1 hD.1
      have v0 : qv (dy0 X D) = qv (lo X) + qv (lo D) := qv_qadd hX.1 hD.1
      have s1 : 0 < (qadd (hi X) (hi D)).2 := Nat.mul_pos hX.1 hD.1
      have v1 : qv (qadd (hi X) (hi D)) = qv (hi X) + qv (hi D) := qv_qadd hX.1 hD.1
      obtain ⟨m0, m1, m2, -⟩ := qmin_spec s1 hcap.1
      by_cases hq : qlt cap (dy0 X D) = true
      · have := (qlt_iff hcap.1 d0).mp hq
        linarith
      · simp only [Bool.or_eq_true, Bool.eq_false_of_ne_true hq, Bool.false_eq_true, false_or] at h'
        have hle : qv (dy0 X D) ≤ qv cap := by
          by_contra hn; push_neg at hn; exact hq ((qlt_iff hcap.1 d0).mpr hn)
        exact candBox_sound hC hw hrel (QOK_lo hX) (QOK_hi hX)
          (QOK_of_le d0 (hle.trans (qv_le_one hcap))) (QOK_of_le m0 (m2.trans (qv_le_one hcap)))
          a b (by rw [v0]; linarith) (by
            rcases (qmin_spec s1 hcap.1).2.2.2 with h1 | h1
            · rw [h1, v1]; linarith
            · rw [h1]; exact f) h'
  | .sx t1 t2, X, D, hX, hD, h, x, d, a, b, c, e, f => by
      have h' : (chkD C which i rel cap t1 (lhalf X) D && chkD C which i rel cap t2 (rhalf X) D) = true := h
      rw [Bool.and_eq_true] at h'
      rcases seg_split hX a b with ⟨a', b'⟩ | ⟨a', b'⟩
      · exact chkD_sound hC hw hrel hcap t1 _ _ (SegOK_l hX) hD h'.1 x d a' b' c e f
      · exact chkD_sound hC hw hrel hcap t2 _ _ (SegOK_r hX) hD h'.2 x d a' b' c e f
  | .sy t1 t2, X, D, hX, hD, h, x, d, a, b, c, e, f => by
      have h' : (chkD C which i rel cap t1 X (lhalf D) && chkD C which i rel cap t2 X (rhalf D)) = true := h
      rw [Bool.and_eq_true] at h'
      rcases seg_split hD c e with ⟨c', e'⟩ | ⟨c', e'⟩
      · exact chkD_sound hC hw hrel hcap t1 _ _ hX (SegOK_l hD) h'.1 x d a b c' e' f
      · exact chkD_sound hC hw hrel hcap t2 _ _ hX (SegOK_r hD) h'.2 x d a b c' e' f

/-! ## the tasks -/

lemma gn_ok : ∀ i < 44, gn i ≤ gn (i + 1) ∧ gn (i + 1) ≤ 1000000 := by decide

lemma SegOK_cell {i : ℕ} (hi4 : i ≤ 43) : SegOK (cellSeg i) := by
  have := gn_ok i (by omega)
  exact ⟨by simp [cellSeg], this.1, this.2⟩

lemma qv_cell_lo {i : ℕ} (hi4 : i ≤ 43) : qv (lo (cellSeg i)) = g i := by
  rw [gn_eq i (by omega)]; rfl

lemma qv_cell_hi {i : ℕ} (hi4 : i ≤ 43) : qv (hi (cellSeg i)) = g (i + 1) := by
  rw [gn_eq (i + 1) (by omega)]; rfl

theorem taskR_sound {nm which i j : ℕ} {T : Tr} (hw : which = 1 ∨ which = 2) (hi4 : i ≤ 43) (hj4 : j ≤ 43)
    (h : taskR nm which i j T = true) {x y : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (hy0 : g j ≤ y)
    (hy1 : y ≤ g (j + 1)) (hxy : x ≤ y) : 0 ≤ Ge nm which x y := by
  rw [← G_eqB nm which hi4 hj4 hx0 hx1 hy0 hy1 hxy]
  exact chkR_sound (coefB_mem nm which hi4 hj4) hw (rel := linOk (coefB nm which i j) (relK which)) id T _ _
    (SegOK_cell hi4) (SegOK_cell hj4) h x y (by rw [qv_cell_lo hi4]; exact hx0) (by rw [qv_cell_hi hi4]; exact hx1)
    (by rw [qv_cell_lo hj4]; exact hy0) (by rw [qv_cell_hi hj4]; exact hy1)

theorem taskD_sound {nm which i : ℕ} {T : Tr} (hw : which = 1 ∨ which = 2) (hi4 : i ≤ 43)
    (h : taskD nm which i T = true) {x y : ℝ} (hx0 : g i ≤ x) (hx1 : x ≤ g (i + 1)) (hy0 : g i ≤ y)
    (hy1 : y ≤ g (i + 1)) (hxy : x ≤ y) : 0 ≤ Ge nm which x y := by
  rw [← G_eqB nm which hi4 hi4 hx0 hx1 hy0 hy1 hxy]
  have go := gn_ok i (by omega)
  have hD : SegOK ((0, gn (i + 1) - gn i, 1000000) : Seg) := ⟨by norm_num, Nat.zero_le _, by simp only; omega⟩
  have hcap : QOK ((gn (i + 1), 1000000) : QN) := ⟨by norm_num, go.2⟩
  have vD : qv (hi ((0, gn (i + 1) - gn i, 1000000) : Seg)) = g (i + 1) - g i := by
    rw [gn_eq (i + 1) (by omega), gn_eq i (by omega)]
    simp only [qv, hi]; rw [Nat.cast_sub go.1]; ring
  have vcap : qv ((gn (i + 1), 1000000) : QN) = g (i + 1) := by rw [gn_eq (i + 1) (by omega)]; rfl
  have := chkD_sound (coefB_mem nm which hi4 hi4) hw (rel := linOk (coefB nm which i i) (relK which)) id hcap T _ _
    (SegOK_cell hi4) hD h x (y - x) (by rw [qv_cell_lo hi4]; exact hx0) (by rw [qv_cell_hi hi4]; exact hx1)
    (by simp [qv, lo]; linarith) (by rw [vD]; linarith) (by rw [vcap]; linarith)
  rwa [show x + (y - x) = y by ring] at this

end UCFormal.PCC
