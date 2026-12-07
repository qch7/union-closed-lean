module

public import UCFormal.PbSound5

@[expose] public section

/-!
# Boundary soundness, part 6: the corner `(0,0)` by blow-up

For `0 < y`, `x ≤ y ≤ g_1`: `s = p_y = √(h(y)/h(g_1)) ∈ (0,1]`, `t = p_x / p_y ∈ [0,1]`, and
`z = D(s) z'` with `z' = (x/s², y/s², t, 1, 0, 0, h(g_1) t², h(g_1))` (atoms 4, 5 have zero coefficients
after the relaxation).  `F(z) ≥ F_relax(z) = c + a₂ p_x + a₃ p_y + s² F'(z') ≥ s² F'(z')`, and the tree
checks `F'(z') ≥ 0` over `(t, s) ∈ [0,1]²`.  `corner_sound`: a successful `taskB` gives `0 ≤ Ge` there.
-/

open Finset Real UCFormal.FC UCFormal.PC

namespace UCFormal.PCC

/-! ## scaling -/

noncomputable def SC (R : RCoef) (s : ℝ) : RCoef :=
  ⟨0, fun k => if degS k = 2 then R.a k else 0, fun k l => R.q k l * s ^ (degS k + degS l - 2)⟩

lemma mem_powI {S : I} {s : ℝ} (h : Mem S s) : ∀ n, Mem (powI S n) (s ^ n)
  | 0 => by simpa [powI] using mem_oneI
  | n + 1 => by rw [pow_succ]; exact mem_mul (mem_powI h n) h

lemma CMem8_scaleC {C : Coef} {R : RCoef} (hC : CMem8 C R) {S : I} {s : ℝ} (hS : Mem S s) :
    CMem8 (scaleC C S) (SC R s) := by
  refine ⟨mem_zero, fun k hk => ?_, fun k hk l hl => ?_⟩
  · simp only [scaleC, SC]; rw [get_map8 _ hk]; split_ifs
    · exact hC.2.1 k hk
    · exact mem_zero
  · simp only [scaleC, SC]
    rw [get2_map8 (fun k l => mul (get2 C.q k l) (powI S (degS k + degS l - 2))) hk hl]
    exact mem_mul (hC.2.2 k hk l hl) (mem_powI hS _)

lemma degS_cases (k : ℕ) : degS k = 1 ∨ degS k = 2 := by unfold degS; split_ifs <;> simp

theorem scale_identity (R : RCoef) (z z' : ℕ → ℝ) (s : ℝ)
    (hz : ∀ k < 8, k ≠ 4 → k ≠ 5 → z k = s ^ degS k * z' k) (h4 : z' 4 = 0) (h5 : z' 5 = 0)
    (ha4 : R.a 4 = 0) (ha5 : R.a 5 = 0)
    (hq : ∀ k < 8, ∀ l < 8, (k = 4 ∨ k = 5 ∨ l = 4 ∨ l = 5) → R.q k l = 0) :
    Fr8 R z = R.c + R.a 2 * z 2 + R.a 3 * z 3 + s ^ 2 * Fr8 (SC R s) z' := by
  have ta : ∀ k ∈ range 8, R.a k * z k = (if k = 2 then R.a 2 * z 2 else 0) + (if k = 3 then R.a 3 * z 3 else 0)
      + s ^ 2 * ((SC R s).a k * z' k) := by
    intro k hk; rw [Finset.mem_range] at hk
    simp only [SC]
    rcases (show k = 4 ∨ k = 5 ∨ (k ≠ 4 ∧ k ≠ 5) by omega) with rfl | rfl | ⟨n4, n5⟩
    · simp [degS, h4, ha4]
    · simp [degS, h5, ha5]
    · have e := hz k hk n4 n5
      interval_cases k
      all_goals first
        | exact absurd rfl n4
        | exact absurd rfl n5
        | (rw [e]; simp [degS]; try ring)
  have tq : ∀ k ∈ range 8, ∀ l ∈ range 8, (if k ≤ l then R.q k l * (z k * z l) else 0) =
      s ^ 2 * (if k ≤ l then (SC R s).q k l * (z' k * z' l) else 0) := by
    intro k hk l hl
    rw [Finset.mem_range] at hk hl
    by_cases hkl : k = 4 ∨ k = 5 ∨ l = 4 ∨ l = 5
    · simp [SC, hq k hk l hl hkl]
    · push_neg at hkl
      obtain ⟨a, b, c, d⟩ := hkl
      rw [hz k hk a b, hz l hl c d]
      simp only [SC]
      have e : s ^ degS k * s ^ degS l = s ^ 2 * s ^ (degS k + degS l - 2) := by
        rw [← pow_add, ← pow_add]; congr 1
        rcases degS_cases k with h | h <;> rcases degS_cases l with h' | h' <;> omega
      split_ifs
      · linear_combination R.q k l * z' k * z' l * e
      · simp
  have s2 : ∑ k ∈ range 8, (if k = 2 then R.a 2 * z 2 else 0) = R.a 2 * z 2 := by simp
  have s3 : ∑ k ∈ range 8, (if k = 3 then R.a 3 * z 3 else 0) = R.a 3 * z 3 := by simp
  unfold Fr8
  rw [Finset.sum_congr rfl ta, Finset.sum_congr rfl (fun k hk => Finset.sum_congr rfl (tq k hk))]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, s2, s3]
  simp_rw [← Finset.mul_sum]
  simp only [SC]
  ring

/-! ## the corner relaxation with real coefficients -/

noncomputable def c3R : ℝ := 1 / (249 / 250 * Real.log 2)

noncomputable def R00 (R : RCoef) (which : ℕ) (ω : ℝ) : RCoef :=
  raddQ (raddQ (raddQ (raddQ
    (raddA (raddA (raddA (raddA (rsetA R (relK which) 0) 7 (R.a (relK which))) 6
      (R.a (relK which) * k0R which)) 0 (-(R.a (relK which) * k0R which * (1 / Real.log 2)))) 1
      (-(R.a (relK which) * ω)))
    1 6 (-(R.a (relK which) * k0R which))) 0 1 (R.a (relK which) * k0R which * (1 / Real.log 2)))
    0 0 (-(R.a (relK which) * c3R))) 0 1 (-(R.a (relK which) * c3R))

lemma mem_c3I : Mem c3I c3R :=
  mem_invI (mem_mul (mem_qI (by norm_num) (by norm_num)) mem_ln2I) (by decide +kernel)

lemma R00_mem {C : Coef} {R : RCoef} (hC : CMem8 C R) (which : ℕ) {Om : I} {ω : ℝ} (hO : Mem Om ω) :
    CMem8 (relax00 C which Om) (R00 R which ω) := by
  have hk := relK_lt which
  have ha := hC.2.1 (relK which) hk
  have hlk := mem_mul ha (mem_k0I which)
  have hlc := mem_mul ha mem_c3I
  exact CMem8_addQ (CMem8_addQ (CMem8_addQ (CMem8_addQ
    (CMem8_addA (CMem8_addA (CMem8_addA (CMem8_addA (CMem8_setA hC (relK which) mem_zero) (by norm_num) ha)
      (by norm_num) hlk) (by norm_num) (UCFormal.FC.mem_neg (mem_mul hlk mem_il2))) (by norm_num)
      (UCFormal.FC.mem_neg (mem_mul ha hO)))
    1 6 (UCFormal.FC.mem_neg hlk)) 0 1 (mem_mul hlk mem_il2)) 0 0 (UCFormal.FC.mem_neg hlc)) 0 1
    (UCFormal.FC.mem_neg hlc)

lemma relK_cases (which : ℕ) : relK which = 4 ∨ relK which = 5 := by unfold relK; split_ifs <;> simp

lemma R00_le {R : RCoef} {which : ℕ} (hw : which = 1 ∨ which = 2) (hlam : 0 ≤ R.a (relK which)) {ω x y : ℝ}
    (hx : 0 ≤ x) (hxy : x ≤ y) (hy : y ≤ 1 / 500) (hω : x * Real.log (1 + y / x) ≤ ω * y * Real.log 2) :
    Fr8 (R00 R which ω) (zB x y) ≤ Fr8 R (zB x y) := by
  have hk := relK_lt which
  unfold R00
  rw [Fr8_raddQ _ _ (by norm_num) (by norm_num), Fr8_raddQ _ _ (by norm_num) (by norm_num),
    Fr8_raddQ _ _ (by norm_num) (by norm_num), Fr8_raddQ _ _ (by norm_num) (by norm_num),
    Fr8_raddA _ _ (by norm_num), Fr8_raddA _ _ (by norm_num), Fr8_raddA _ _ (by norm_num),
    Fr8_raddA _ _ (by norm_num), Fr8_rsetA _ _ hk, zB_relK hw, zB0, zB1, zB6, zB7]
  have t := relax00_ineq hx hxy hy (k0R_pos which) (k0R_le which) hω
  unfold c3R
  have m := mul_le_mul_of_nonneg_left t hlam
  linear_combination m

lemma R00_c (R : RCoef) (which : ℕ) (ω : ℝ) : (R00 R which ω).c = R.c := rfl

lemma R00_a (R : RCoef) (which : ℕ) (ω : ℝ) {l : ℕ} (h1 : l ≠ relK which) (h2 : l ≠ 7) (h3 : l ≠ 6)
    (h4 : l ≠ 0) (h5 : l ≠ 1) : (R00 R which ω).a l = R.a l := by
  simp [R00, raddQ, raddA, rsetA, h1, h2, h3, h4, h5]

lemma R00_ak (R : RCoef) (which : ℕ) (ω : ℝ) : (R00 R which ω).a (relK which) = 0 := by
  rcases relK_cases which with h | h <;> simp [R00, raddQ, raddA, rsetA, h]

lemma R00_q (R : RCoef) (which : ℕ) (ω : ℝ) {i j : ℕ} (h : i = 4 ∨ i = 5 ∨ j = 4 ∨ j = 5) :
    (R00 R which ω).q i j = R.q i j := by
  have : ¬ (i = 0 ∧ j = 1) ∧ ¬ (i = 0 ∧ j = 0) ∧ ¬ (i = 1 ∧ j = 6) := by omega
  simp [R00, raddQ, raddA, rsetA, this.1, this.2.1, this.2.2]

/-! ## the bound `ω` -/

lemma flq_pos {n d : ℕ} (hd : 0 < d) (h : d ≤ n) : 0 < flq n d := by
  unfold flq
  have : 0 < Nat.div (Nat.mul n oneN) d :=
    Nat.div_pos (le_trans h (Nat.le_mul_of_pos_right n (by unfold oneN; norm_num))) hd
  exact Int.ofNat_lt.mpr this

lemma omHi_point (t1 : QN) : omHi t1 = ((omHi t1).1, (omHi t1).1) := by
  simp only [omHi]; split_ifs <;> rfl

lemma omHi_bound {t1 : QN} (ht : QOK t1) :
    0 ≤ ((omHi t1).1 : ℝ) / O ∧ ∀ q, 0 < q → q ≤ qv t1 ^ 2 → q ≤ 1 → omF q ≤ ((omHi t1).1 : ℝ) / O * Real.log 2 := by
  have hO := O_pos
  have L := l2_pos
  have d2 : 0 < t1.2 * t1.2 := Nat.mul_pos ht.1 ht.1
  have hu : qv (t1.1 * t1.1, t1.2 * t1.2) = qv t1 ^ 2 := by
    unfold qv; push_cast; ring
  simp only [omHi]
  split_ifs with h
  · dsimp only
    have hq := mem_qiv (q := (t1.1 * t1.1, t1.2 * t1.2)) d2
    have hp : 0 < (qiv (t1.1 * t1.1, t1.2 * t1.2)).1 := of_decide_eq_true h
    have hupos : 0 < qv t1 ^ 2 := by
      rw [← hu]; have a := hq.1
      have : (0 : ℝ) < (qiv (t1.1 * t1.1, t1.2 * t1.2)).1 := by exact_mod_cast hp
      by_contra hn; push_neg at hn; nlinarith
    have q1 := mem_qiv (q := (t1.1 * t1.1 + t1.2 * t1.2, t1.2 * t1.2)) d2
    have p1 : 0 < (qiv (t1.1 * t1.1 + t1.2 * t1.2, t1.2 * t1.2)).1 := flq_pos d2 (Nat.le_add_left _ _)
    have v1 : qv (t1.1 * t1.1 + t1.2 * t1.2, t1.2 * t1.2) = qv t1 ^ 2 + 1 := by
      rw [← hu]; unfold qv
      have : (t1.2 : ℝ) ≠ 0 := by have := ht.1; positivity
      push_cast; field_simp
    have M := mem_mul hq (mem_mul (mem_sub (mem_lnI q1 p1) (mem_lnI hq hp)) mem_il2)
    rw [v1, hu] at M
    have e : qv t1 ^ 2 * ((Real.log (qv t1 ^ 2 + 1) - Real.log (qv t1 ^ 2)) * (1 / Real.log 2)) =
        omF (qv t1 ^ 2) / Real.log 2 := by unfold omF; ring
    rw [e] at M
    have up : omF (qv t1 ^ 2) / Real.log 2 ≤ ((mul (qiv (t1.1 * t1.1, t1.2 * t1.2))
        (mul (sub (lnI (qiv (t1.1 * t1.1 + t1.2 * t1.2, t1.2 * t1.2))) (lnI (qiv (t1.1 * t1.1, t1.2 * t1.2))))
          il2)).2 : ℝ) / O := by rw [le_div_iff₀ hO]; exact M.2
    have nn := div_nonneg (omF_nonneg hupos) L.le
    refine ⟨nn.trans up, fun q hq0 hq hq1 => ?_⟩
    have m := omF_mono hq0 hq
    have := (div_le_iff₀ L).mp up
    linarith
  · simp only [oneI, one_cast, div_self hO.ne']
    refine ⟨zero_le_one, fun q hq0 _ hq1 => ?_⟩
    rw [one_mul, ← omF_one]; exact omF_mono hq0 hq1

/-! ## the tree over `(t, s)` -/

theorem chkB_sound {C : Coef} {which : ℕ} {P : ℝ → ℝ → Prop}
    (hleaf : ∀ T S : Seg, SegOK T → SegOK S →
      0 ≤ slopeLow (scaleC (relax00 C which (omHi (hi T))) (segI S)) (zbox (segI T)) →
      ∀ t s, qv (lo T) ≤ t → t ≤ qv (hi T) → qv (lo S) ≤ s → s ≤ qv (hi S) → P t s) :
    ∀ (tr : Tr) (T S : Seg), SegOK T → SegOK S → chkB C which tr T S = true →
      ∀ t s, qv (lo T) ≤ t → t ≤ qv (hi T) → qv (lo S) ≤ s → s ≤ qv (hi S) → P t s
  | .leaf, T, S, hT, hS, h, t, s, a, b, c, d => by
      have h' : decide (0 ≤ slopeLow (scaleC (relax00 C which (omHi (hi T))) (segI S)) (zbox (segI T))) = true := h
      exact hleaf T S hT hS (of_decide_eq_true h') t s a b c d
  | .sx t1 t2, T, S, hT, hS, h, t, s, a, b, c, d => by
      have h' : (chkB C which t1 (lhalf T) S && chkB C which t2 (rhalf T) S) = true := h
      rw [Bool.and_eq_true] at h'
      rcases seg_split hT a b with ⟨a', b'⟩ | ⟨a', b'⟩
      · exact chkB_sound hleaf t1 _ _ (SegOK_l hT) hS h'.1 t s a' b' c d
      · exact chkB_sound hleaf t2 _ _ (SegOK_r hT) hS h'.2 t s a' b' c d
  | .sy t1 t2, T, S, hT, hS, h, t, s, a, b, c, d => by
      have h' : (chkB C which t1 T (lhalf S) && chkB C which t2 T (rhalf S)) = true := h
      rw [Bool.and_eq_true] at h'
      rcases seg_split hS c d with ⟨c', d'⟩ | ⟨c', d'⟩
      · exact chkB_sound hleaf t1 _ _ hT (SegOK_l hS) h'.1 t s a b c' d'
      · exact chkB_sound hleaf t2 _ _ hT (SegOK_r hS) h'.2 t s a b c' d'

/-! ## the corner -/

noncomputable def zP (x y s t hg : ℝ) : ℕ → ℝ := fun k =>
  if k = 0 then x / s ^ 2 else if k = 1 then y / s ^ 2 else if k = 2 then t else if k = 3 then 1
  else if k = 4 then 0 else if k = 5 then 0 else if k = 6 then hg * (t * t) else hg

lemma g1_val : g 1 = 1 / 500 := by norm_num [g, gList]

lemma hb_pos' {y : ℝ} (h0 : 0 < y) (h1 : y < 1) : 0 < hb y := by
  rw [hb_eq_F]; exact div_pos (Real.binEntropy_pos h0 h1) l2_pos

lemma mem_lo0 {U : ℤ} {v w : ℝ} (hv : 0 ≤ v) (hvw : v ≤ w) (hU : w * O ≤ U) : Mem ((0 : ℤ), U) v := by
  have := O_pos
  exact ⟨by simp only [Int.cast_zero]; positivity, (by nlinarith : v * O ≤ w * O).trans hU⟩

theorem corner_sound {nm which : ℕ} (hw : which = 1 ∨ which = 2) {T : Tr} (h : taskB nm which T = true)
    {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) (hy : y ≤ g 1) : 0 ≤ Ge nm which x y := by
  have hO := O_pos
  have L := l2_pos
  have g1v := g1_val
  rw [← G_eqB nm which (i := 0) (j := 0) (by norm_num) (by norm_num) (by rw [g_zero]; exact hx) (hxy.trans hy)
    (by rw [g_zero]; linarith) hy hxy]
  have hC := coefB_mem nm which (i := 0) (j := 0) (by norm_num) (by norm_num)
  set C := coefB nm which 0 0 with hCdef
  set R := RB8 nm which 0 0 with hRdef
  unfold taskB at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hc0, ha2⟩, ha3⟩, hlin⟩, habs⟩, htree⟩ := h
  have nonneg : ∀ {X : I} {v : ℝ}, Mem X v → 0 ≤ X.1 → 0 ≤ v := fun {X v} hm h0 => by
    have := hm.1; have : (0 : ℝ) ≤ X.1 := by exact_mod_cast h0
    by_contra hn; push_neg at hn; nlinarith
  have Rc := nonneg hC.1 hc0
  have Ra2 := nonneg (hC.2.1 2 (by norm_num)) ha2
  have Ra3 := nonneg (hC.2.1 3 (by norm_num)) ha3
  have hk := relK_lt which
  obtain ⟨hlam, hqk⟩ := linOk_sound hC hk hlin
  have hk9 : 9 - relK which < 8 := by rcases relK_cases which with e | e <;> omega
  obtain ⟨ha9, hq9⟩ := absOk_sound hC hk9 habs
  -- y = 0
  rcases (hx.trans hxy).lt_or_eq with hyp | hy0
  swap
  · have hx0 : x = 0 := by linarith
    subst hx0
    rw [← hy0]
    have hz : ∀ k, zB 0 0 k = 0 := by
      intro k; simp only [zB]
      split_ifs <;> simp [hb_zero, sR, rR]
    simp [Fr8, hz, Rc]
  -- y > 0: the blow-up coordinates
  have hyh : y ≤ 1 / 2 := by linarith
  have hg1p : 0 < hb (g 1) := hb_pos' (by rw [g1v]; norm_num) (by rw [g1v]; norm_num)
  have hyp' : 0 < hb y := hb_pos' hyp (by linarith)
  have hxle : hb x ≤ hb y := hb_mono hx hxy hyh
  have hyle : hb y ≤ hb (g 1) := hb_mono hyp.le hy (by rw [g1v]; norm_num)
  have hxn : 0 ≤ hb x := hb_nonneg_F hx (by linarith)
  set s := Real.sqrt (hb y / hb (g 1)) with hsdef
  set px := Real.sqrt (hb x / hb (g 1)) with hpxdef
  have sp : 0 < s := Real.sqrt_pos.mpr (div_pos hyp' hg1p)
  have s2 : s ^ 2 = hb y / hb (g 1) := Real.sq_sqrt (div_pos hyp' hg1p).le
  have px2 : px ^ 2 = hb x / hb (g 1) := Real.sq_sqrt (div_nonneg hxn hg1p.le)
  have s1 : s ≤ 1 := by
    rw [hsdef, Real.sqrt_le_one]; rw [div_le_one hg1p]; exact hyle
  have pxn : 0 ≤ px := Real.sqrt_nonneg _
  have pxs : px ≤ s := Real.sqrt_le_sqrt (div_le_div_of_nonneg_right hxle hg1p.le)
  set t := px / s with htdef
  have t0 : 0 ≤ t := div_nonneg pxn sp.le
  have t1 : t ≤ 1 := by rw [htdef, div_le_one sp]; exact pxs
  have tt : t * t = hb x / hb y := by
    rw [htdef, div_mul_div_comm, ← pow_two, ← pow_two, px2, s2]; field_simp
  -- the tree
  have root : SegOK ((0, 1, 1) : Seg) := ⟨by norm_num, by norm_num, le_refl _⟩
  have v0 : qv (lo ((0, 1, 1) : Seg)) = 0 := by simp [qv, lo]
  have v1 : qv (hi ((0, 1, 1) : Seg)) = 1 := by simp [qv, hi]
  refine chkB_sound (P := fun t' s' => t' = t → s' = s → 0 ≤ Fr8 R (zB x y)) ?_ T _ _ root root htree t s
    (by rw [v0]; exact t0) (by rw [v1]; exact t1) (by rw [v0]; exact sp.le) (by rw [v1]; exact s1) rfl rfl
  intro T' S' hT' hS' hleaf t' s' a b c d et es
  subst et; subst es
  -- ω and the relaxation
  obtain ⟨omn, omb⟩ := omHi_bound (QOK_hi hT')
  set ω := ((omHi (hi T')).1 : ℝ) / O with hωdef
  have hOm : Mem (omHi (hi T')) ω := by rw [omHi_point]; exact mem_point _
  have hω : x * Real.log (1 + y / x) ≤ ω * y * Real.log 2 := by
    rcases hx.lt_or_eq with hxp | hx0
    · rw [xlog_eq hxp hyp]
      have r := hb_ratio hxp hxy (by linarith)
      have q1 : x / y ≤ t * t := by
        rw [tt, div_le_div_iff₀ hyp hyp']; linarith
      have q2 : t * t ≤ qv (hi T') ^ 2 := by rw [pow_two]; exact mul_le_mul b b t0 (t0.trans b)
      have := omb (x / y) (div_pos hxp hyp) (q1.trans q2) (by rw [div_le_one hyp]; exact hxy)
      nlinarith
    · subst hx0; simp; positivity
  have le1 := R00_le (R := R) hw hlam hx hxy (by rw [← g1v]; exact hy) hω
  have hR' := R00_mem hC which hOm
  set R' := R00 R which ω with hR'def
  -- the scaled polynomial
  have hS : Mem (segI S') s := mem_seg (QOK_lo hS') (QOK_hi hS') c d
  have hT : Mem (segI T') t := mem_seg (QOK_lo hT') (QOK_hi hT') a b
  have hSC := CMem8_scaleC hR' hS
  set z' := zP x y s t (hb (g 1)) with hz'def
  have g1I_mem : Mem g1I (g 1) := mem_gI (by norm_num)
  have rx : hb (g 1) * x ≤ hb x * g 1 := by
    rcases hx.lt_or_eq with hxp | hx0
    · exact hb_ratio hxp (hxy.trans hy) (by rw [g1v]; norm_num)
    · subst hx0; simp [hb_zero]
  have ry : hb (g 1) * y ≤ hb y * g 1 := hb_ratio hyp hy (by rw [g1v]; norm_num)
  have hZ : LMem8 (zbox (segI T')) z' := by
    have MT := mem_mul hT hT
    intro k hk
    interval_cases k
    · show Mem ((0 : ℤ), (mul g1I (mul (segI T') (segI T'))).2) (x / s ^ 2)
      refine mem_lo0 (div_nonneg hx (by positivity)) ?_ (mem_mul g1I_mem MT).2
      rw [s2, tt, div_div_eq_mul_div, div_le_iff₀ hyp', mul_assoc, div_mul_cancel₀ _ hyp'.ne']; linarith
    · show Mem ((0 : ℤ), g1I.2) (y / s ^ 2)
      refine mem_lo0 (div_nonneg hyp.le (by positivity)) ?_ g1I_mem.2
      rw [s2, div_div_eq_mul_div, div_le_iff₀ hyp']; linarith
    · exact hT
    · exact mem_oneI
    · exact mem_zero
    · exact mem_zero
    · exact mem_mul mem_hg1I MT
    · exact mem_hg1I
  have F0 := slopeLow_nonneg hSC hZ hleaf
  -- the identity
  have hz : ∀ k < 8, k ≠ 4 → k ≠ 5 → zB x y k = s ^ degS k * z' k := by
    intro k hk h4 h5
    have sne : s ≠ 0 := sp.ne'
    interval_cases k
    · simp only [zB0, hz'def, zP, degS]; norm_num; field_simp
    · simp only [zB1, hz'def, zP, degS]; norm_num; field_simp
    · have e : s * (px / s) = px := by field_simp
      show zB x y 2 = s ^ degS 2 * (px / s)
      rw [show degS 2 = 1 from rfl, pow_one, e]; rfl
    · show zB x y 3 = s ^ degS 3 * 1
      rw [show degS 3 = 1 from rfl, pow_one, mul_one]; rfl
    · exact absurd rfl h4
    · exact absurd rfl h5
    · simp only [zB6, hz'def, zP, degS]; norm_num
      rw [tt, s2]; field_simp
    · simp only [zB7, hz'def, zP, degS]; norm_num
      rw [s2]; field_simp
  have k45 : ∀ m, (m = 4 ∨ m = 5) → m = relK which ∨ m = 9 - relK which := by
    intro m hm; rcases relK_cases which with e | e <;> omega
  have aR' : ∀ m, (m = 4 ∨ m = 5) → R'.a m = 0 := by
    intro m hm
    rcases k45 m hm with e | e
    · rw [e]; exact R00_ak R which ω
    · rw [hR'def, R00_a R which ω (by rcases relK_cases which with e' | e' <;> omega) (by omega) (by omega)
        (by omega) (by omega), e]
      exact ha9
  have qR' : ∀ k < 8, ∀ l < 8, (k = 4 ∨ k = 5 ∨ l = 4 ∨ l = 5) → R'.q k l = 0 := by
    intro k hk l hl hkl
    rw [hR'def, R00_q R which ω hkl]
    have hk' : ∀ m, (m = 4 ∨ m = 5) → ∀ l < 8, R.q m l = 0 ∧ R.q l m = 0 := by
      intro m h45 l hl
      rcases k45 m h45 with e' | e'
      · rw [e']; exact hqk l hl
      · rw [e']; exact hq9 l hl
    rcases hkl with e | e | e | e
    · exact (hk' k (Or.inl e) l hl).1
    · exact (hk' k (Or.inr e) l hl).1
    · exact (hk' l (Or.inl e) k hk).2
    · exact (hk' l (Or.inr e) k hk).2
  have ident := scale_identity R' (zB x y) z' s hz (by simp [hz'def, zP]) (by simp [hz'def, zP])
    (aR' 4 (Or.inl rfl)) (aR' 5 (Or.inr rfl)) qR'
  have c' : R'.c = R.c := R00_c R which ω
  have a2' : R'.a 2 = R.a 2 := R00_a R which ω (by rcases relK_cases which with e | e <;> omega)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have a3' : R'.a 3 = R.a 3 := R00_a R which ω (by rcases relK_cases which with e | e <;> omega)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  rw [c', a2', a3', zB2, zB3] at ident
  have : 0 ≤ Fr8 R' (zB x y) := by
    rw [ident]
    have := mul_nonneg Ra2 pxn
    have := mul_nonneg Ra3 sp.le
    have := mul_nonneg (pow_nonneg sp.le 2) F0
    linarith
  linarith

end UCFormal.PCC
