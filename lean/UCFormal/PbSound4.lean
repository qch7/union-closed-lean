module

public import UCFormal.PbSound3

@[expose] public section

/-!
# Boundary soundness, part 4: relaxations

* real counterparts `rsetA`, `raddA`, `raddQ`, `rsetC` of the coefficient edits, their enclosure and their
  effect on `Fr8`;
* `linOk_sound`, `absOk_sound`;
* the analytic inequalities behind the relaxations:
  tangent `h(y) + b h'(v) ≤ h(v)` (concavity), chord `c h(v) + c v log₂(1/c) ≤ h(c v)` (convexity of
  `t log t`), `h(b)/b ≤ h(a)/a`, monotonicity of `ω(q) = q log(1 + 1/q)`, and the corner inequality.
-/

open Finset Real UCFormal.FC UCFormal.PC

namespace UCFormal.PCC

/-! ## real coefficient edits -/

noncomputable def rsetA (R : RCoef) (k : ℕ) (v : ℝ) : RCoef := ⟨R.c, fun l => if l = k then v else R.a l, R.q⟩
noncomputable def raddA (R : RCoef) (k : ℕ) (v : ℝ) : RCoef := rsetA R k (R.a k + v)
noncomputable def raddQ (R : RCoef) (k l : ℕ) (v : ℝ) : RCoef :=
  ⟨R.c, R.a, fun i j => if i = k ∧ j = l then R.q i j + v else R.q i j⟩
noncomputable def rsetC (R : RCoef) (v : ℝ) : RCoef := ⟨v, R.a, R.q⟩

lemma get2_map8 (f : ℕ → ℕ → I) {k l : ℕ} (hk : k < 8) (hl : l < 8) :
    get2 ((List.range 8).map fun i => (List.range 8).map fun j => f i j) k l = f k l := by
  simp [get2, List.getD_eq_getElem?_getD, hk, hl]

lemma CMem8_setA {C : Coef} {R : RCoef} (h : CMem8 C R) (k : ℕ) {V : I} {v : ℝ} (hv : Mem V v) :
    CMem8 (setA C k V) (rsetA R k v) := by
  refine ⟨h.1, fun l hl => ?_, h.2.2⟩
  simp only [setA, rsetA]; rw [get_map8 _ hl]
  split_ifs
  · exact hv
  · exact h.2.1 l hl

lemma CMem8_addA {C : Coef} {R : RCoef} (h : CMem8 C R) {k : ℕ} (hk : k < 8) {V : I} {v : ℝ} (hv : Mem V v) :
    CMem8 (addA C k V) (raddA R k v) := CMem8_setA h k (mem_add (h.2.1 k hk) hv)

lemma CMem8_addQ {C : Coef} {R : RCoef} (h : CMem8 C R) (k l : ℕ) {V : I} {v : ℝ} (hv : Mem V v) :
    CMem8 (addQ C k l V) (raddQ R k l v) := by
  refine ⟨h.1, h.2.1, fun i hi j hj => ?_⟩
  simp only [addQ, raddQ]
  rw [get2_map8 (fun i j => if i = k ∧ j = l then add (get2 C.q i j) V else get2 C.q i j) hi hj]
  split_ifs
  · exact mem_add (h.2.2 i hi j hj) hv
  · exact h.2.2 i hi j hj

lemma CMem8_setC {C : Coef} {R : RCoef} (h : CMem8 C R) {V : I} {v : ℝ} (hv : Mem V v) :
    CMem8 (setC C V) (rsetC R v) := ⟨hv, h.2.1, h.2.2⟩

lemma sum8_single (f : ℕ → ℝ) {k : ℕ} (hk : k < 8) : ∑ l ∈ range 8, (if l = k then f l else 0) = f k := by
  simp [Finset.sum_ite_eq', hk]

section eff
variable (R : RCoef) (z : ℕ → ℝ)

lemma Fr8_rsetA {k : ℕ} (hk : k < 8) (v : ℝ) : Fr8 (rsetA R k v) z = Fr8 R z + (v - R.a k) * z k := by
  have e : ∀ l, (if l = k then v else R.a l) * z l = R.a l * z l + (if l = k then (v - R.a k) * z l else 0) := by
    intro l; split_ifs with h
    · subst h; ring
    · ring
  have s := sum8_single (fun l => (v - R.a k) * z l) hk
  simp only [Fr8, rsetA, e, Finset.sum_add_distrib, s]
  ring

lemma Fr8_raddA {k : ℕ} (hk : k < 8) (v : ℝ) : Fr8 (raddA R k v) z = Fr8 R z + v * z k := by
  rw [raddA, Fr8_rsetA R z hk]; ring

lemma Fr8_raddQ {k l : ℕ} (hkl : k ≤ l) (hl : l < 8) (v : ℝ) :
    Fr8 (raddQ R k l v) z = Fr8 R z + v * (z k * z l) := by
  have e : ∀ i j, (if i ≤ j then (if i = k ∧ j = l then R.q i j + v else R.q i j) * (z i * z j) else 0) =
      (if i ≤ j then R.q i j * (z i * z j) else 0) +
        (if i = k then (if j = l then v * (z i * z j) else 0) else 0) := by
    intro i j
    by_cases h1 : i = k
    · by_cases h2 : j = l
      · subst h1; subst h2; simp [hkl]; ring
      · simp [h1, h2]
    · simp [h1]
  have s2 : ∑ i ∈ range 8, ∑ j ∈ range 8, (if i = k then (if j = l then v * (z i * z j) else 0) else 0)
      = v * (z k * z l) := by
    rw [Finset.sum_eq_single k]
    · rw [Finset.sum_eq_single l]
      · simp
      · intro b _ hb; simp [hb]
      · intro h; exact absurd (Finset.mem_range.mpr hl) h
    · intro b _ hb; simp [hb]
    · intro h; exact absurd (Finset.mem_range.mpr (by omega)) h
  simp only [Fr8, raddQ, e, Finset.sum_add_distrib, s2]
  ring

lemma Fr8_rsetC (v : ℝ) : Fr8 (rsetC R v) z = Fr8 R z + (v - R.c) := by
  simp only [Fr8, rsetC]; ring

end eff

/-! ## the checks `linOk`, `absOk` -/

lemma mem_zero_eq {v : ℝ} (h : Mem zero v) : v = 0 := by
  have := O_pos
  obtain ⟨a, b⟩ := h
  simp only [zero, Int.cast_zero] at a b
  rcases lt_trichotomy v 0 with h | h | h
  · nlinarith
  · exact h
  · nlinarith

lemma linOk_sound {C : Coef} {R : RCoef} (hC : CMem8 C R) {k : ℕ} (hk : k < 8) (h : linOk C k = true) :
    0 ≤ R.a k ∧ ∀ l < 8, R.q k l = 0 ∧ R.q l k = 0 := by
  simp only [linOk, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range, beq_iff_eq] at h
  obtain ⟨h1, h2⟩ := h
  refine ⟨?_, fun l hl => ⟨?_, ?_⟩⟩
  · have a := (hC.2.1 k hk).1
    have := O_pos
    have b : (0 : ℝ) ≤ ((get C.a k).1 : ℝ) := by exact_mod_cast h1
    by_contra hn; push_neg at hn; nlinarith
  · have := hC.2.2 k hk l hl; rw [(h2 l hl).1] at this; exact mem_zero_eq this
  · have := hC.2.2 l hl k hk; rw [(h2 l hl).2] at this; exact mem_zero_eq this

lemma absOk_sound {C : Coef} {R : RCoef} (hC : CMem8 C R) {k : ℕ} (hk : k < 8) (h : absOk C k = true) :
    R.a k = 0 ∧ ∀ l < 8, R.q k l = 0 ∧ R.q l k = 0 := by
  simp only [absOk, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq] at h
  obtain ⟨h1, h2⟩ := h
  refine ⟨?_, fun l hl => ⟨?_, ?_⟩⟩
  · have := hC.2.1 k hk; rw [h1] at this; exact mem_zero_eq this
  · have := hC.2.2 k hk l hl; rw [(h2 l hl).1] at this; exact mem_zero_eq this
  · have := hC.2.2 l hl k hk; rw [(h2 l hl).2] at this; exact mem_zero_eq this

/-! ## analysis of `h` -/

lemma l2_pos : 0 < Real.log 2 := Real.log_pos one_lt_two

lemma hb_cont : Continuous hb := by
  have : hb = fun x => binEntropy x / Real.log 2 := by funext x; rw [hb_eq_F]
  rw [this]; fun_prop

lemma hb1_anti {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) (hb' : b < 1) : hb1 b ≤ hb1 a := by
  unfold hb1
  apply div_le_div_of_nonneg_right _ l2_pos.le
  have := Real.log_le_log (by linarith) (by linarith : 1 - b ≤ 1 - a)
  have := Real.log_le_log ha hab
  linarith

/-- tangent at `v` (concavity): `h(y) + (v − y) h'(v) ≤ h(v)` -/
lemma hb_tangent {y v : ℝ} (hy : 0 ≤ y) (hyv : y ≤ v) (hv : v < 1) (hv0 : 0 < v) :
    hb y + (v - y) * hb1 v ≤ hb v := by
  rcases hyv.lt_or_eq with h | h
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope hb hb1 h hb_cont.continuousOn
      (fun x hx => hasDerivAt_hb (by linarith [hx.1]) (by linarith [hx.2]))
    have h1 := hb1_anti (by linarith [hc.1]) hc.2.le hv
    rw [eq_div_iff (by linarith)] at e
    nlinarith [mul_le_mul_of_nonneg_left h1 (by linarith : (0 : ℝ) ≤ v - y)]
  · subst h; simp

/-- the tangent relaxation: `h(y) + b D ≤ h(y + b)` for `D ≤ h'(q₁)`, `y + b ≤ q₁ < 1` -/
lemma tan_ineq {y b D q1 : ℝ} (hy : 0 ≤ y) (hb0 : 0 ≤ b) (hv : y + b ≤ q1) (hq1 : q1 < 1)
    (hD : D ≤ hb1 q1) : hb y + b * D ≤ hb (y + b) := by
  rcases hb0.lt_or_eq with h | h
  · have t := hb_tangent hy (by linarith : y ≤ y + b) (by linarith) (by linarith)
    have a := hb1_anti (by linarith) hv hq1
    have : b * D ≤ b * hb1 (y + b) := mul_le_mul_of_nonneg_left (hD.trans a) hb0
    have e : y + b - y = b := by ring
    rw [e] at t; linarith
  · subst h; simp

/-- chord (convexity of `t log t`): `c h(v) + c v Λ ≤ h(c v)` for `Λ ≤ log₂(1/c)` -/
lemma hb_chord {c v Λ : ℝ} (hc0 : 0 ≤ c) (hc1 : c ≤ 1) (hv0 : 0 ≤ v) (hv1 : v ≤ 1)
    (hΛ : 0 < c → Λ ≤ Real.log (1 / c) / Real.log 2) : c * hb v + c * v * Λ ≤ hb (c * v) := by
  rcases hc0.lt_or_eq with hc | hc
  swap
  · subst hc; simp [hb_zero]
  rcases hv0.lt_or_eq with hv | hv
  swap
  · subst hv; simp [hb_zero]
  have key : (1 - c * v) * Real.log (1 - c * v) ≤ c * ((1 - v) * Real.log (1 - v)) := by
    have := convexOn_mul_log.2 (show (1 - v) ∈ Set.Ici (0 : ℝ) by simp only [Set.mem_Ici]; linarith)
      (show (1 : ℝ) ∈ Set.Ici (0 : ℝ) by simp) hc.le (show (0 : ℝ) ≤ 1 - c by linarith) (show c + (1 - c) = 1 by ring)
    simp only [smul_eq_mul] at this
    have e : c * (1 - v) + (1 - c) * 1 = 1 - c * v := by ring
    rw [e, Real.log_one] at this; linarith
  have e : hb (c * v) - c * hb v - c * v * (Real.log (1 / c) / Real.log 2) =
      (c * ((1 - v) * Real.log (1 - v)) - (1 - c * v) * Real.log (1 - c * v)) / Real.log 2 := by
    unfold hb Real.logb
    rw [Real.log_mul hc.ne' hv.ne', one_div, Real.log_inv]
    field_simp; ring
  have h1 : 0 ≤ hb (c * v) - c * hb v - c * v * (Real.log (1 / c) / Real.log 2) := by
    rw [e]; exact div_nonneg (by linarith) l2_pos.le
  have h2 := mul_le_mul_of_nonneg_left (hΛ hc) (by positivity : (0 : ℝ) ≤ c * v)
  linarith

/-- `h(b)/b ≤ h(a)/a` for `0 < a ≤ b ≤ 1` -/
lemma hb_ratio {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) (hb1' : b ≤ 1) : hb b * a ≤ hb a * b := by
  have hb0 : 0 < b := by linarith
  have := strictConcave_binEntropy.concaveOn.2 (show b ∈ Set.Icc (0 : ℝ) 1 from ⟨hb0.le, hb1'⟩)
    (show (0 : ℝ) ∈ Set.Icc (0 : ℝ) 1 from ⟨le_refl 0, zero_le_one⟩) (show (0 : ℝ) ≤ a / b by positivity)
    (show (0 : ℝ) ≤ 1 - a / b by rw [sub_nonneg, div_le_one hb0]; exact hab) (show a / b + (1 - a / b) = 1 by ring)
  simp only [smul_eq_mul, mul_zero, add_zero, Real.binEntropy_zero] at this
  rw [div_mul_cancel₀ a hb0.ne'] at this
  have e : a / b * binEntropy b * b = a * binEntropy b := by field_simp
  have m := mul_le_mul_of_nonneg_right this hb0.le
  rw [hb_eq_F, hb_eq_F, div_mul_eq_mul_div, div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_right (by nlinarith) l2_pos.le

/-! ## `ω(q) = q log(1 + 1/q)` -/

noncomputable def omF (q : ℝ) : ℝ := q * (Real.log (q + 1) - Real.log q)

lemma hasDerivAt_omF {x : ℝ} (hx : 0 < x) :
    HasDerivAt omF (Real.log (x + 1) - Real.log x - 1 / (x + 1)) x := by
  have h1 : HasDerivAt (fun x => Real.log (x + 1)) (1 / (x + 1)) x := by
    have := ((hasDerivAt_id x).add_const 1).log (by simp; linarith)
    simpa using this
  have h2 : HasDerivAt Real.log (1 / x) x := by
    have := Real.hasDerivAt_log hx.ne'; simpa using this
  have h := (hasDerivAt_id x).mul (h1.sub h2)
  have e : omF = fun y => id y * (Real.log (y + 1) - Real.log y) := by funext y; rfl
  rw [e]
  convert h using 1
  simp only [id, Pi.sub_apply]
  field_simp
  ring

lemma omF_mono {q Q : ℝ} (hq : 0 < q) (hqQ : q ≤ Q) : omF q ≤ omF Q := by
  rcases hqQ.lt_or_eq with h | h
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope omF (fun x => Real.log (x + 1) - Real.log x - 1 / (x + 1)) h
      (fun x hx => (hasDerivAt_omF (by linarith [hx.1])).continuousAt.continuousWithinAt)
      (fun x hx => hasDerivAt_omF (by linarith [hx.1]))
    have hc0 : 0 < c := by linarith [hc.1]
    have pos : 0 ≤ Real.log (c + 1) - Real.log c - 1 / (c + 1) := by
      have := Real.one_sub_inv_le_log_of_pos (x := (c + 1) / c) (by positivity)
      rw [Real.log_div (by linarith) hc0.ne'] at this
      have e2 : 1 - ((c + 1) / c)⁻¹ = 1 / (c + 1) := by field_simp; ring
      linarith
    rw [eq_div_iff (by linarith)] at e
    nlinarith
  · rw [h]

lemma omF_nonneg {q : ℝ} (hq : 0 < q) : 0 ≤ omF q := by
  unfold omF
  have := Real.log_le_log hq (by linarith : q ≤ q + 1)
  exact mul_nonneg hq.le (by linarith)

lemma omF_one : omF 1 = Real.log 2 := by unfold omF; norm_num

/-- `x log(1 + y/x) = y ω(x/y)` -/
lemma xlog_eq {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : x * Real.log (1 + y / x) = y * omF (x / y) := by
  unfold omF
  rw [← Real.log_div (by positivity) (by positivity)]
  have e : (x / y + 1) / (x / y) = 1 + y / x := by field_simp
  rw [e]; field_simp

/-! ## the corner inequality -/

lemma log_one_sub_ge {u : ℝ} (hu : u < 1) : -(u / (1 - u)) ≤ Real.log (1 - u) := by
  have := Real.one_sub_inv_le_log_of_pos (x := 1 - u) (by linarith)
  have e : 1 - (1 - u)⁻¹ = -(u / (1 - u)) := by field_simp; ring
  linarith

/-- `h(x) − x/ln 2 ≤ −x log₂ x` -/
lemma hb_sub_le {x : ℝ} (hx : 0 < x) (hx1 : x < 1) :
    hb x - x / Real.log 2 ≤ -(x * Real.log x) / Real.log 2 := by
  have h := log_one_sub_ge hx1
  have a : -((1 - x) * Real.log (1 - x)) ≤ x := by
    have := mul_le_mul_of_nonneg_left h (by linarith : (0 : ℝ) ≤ 1 - x)
    have e : (1 - x) * -(x / (1 - x)) = -x := by field_simp
    linarith
  have e : hb x - x / Real.log 2 - -(x * Real.log x) / Real.log 2 =
      (-((1 - x) * Real.log (1 - x)) - x) / Real.log 2 := by
    unfold hb Real.logb; field_simp; ring
  have : (-((1 - x) * Real.log (1 - x)) - x) / Real.log 2 ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) l2_pos.le
  linarith

/-- corner `(0,0)`: `h(y) + k₀(1−y)(h(x) − x/ln 2) − c₃ x(x+y) − ω y ≤ h(y + k₀ x (1−y))`,
`c₃ = 1/((249/250) ln 2)`, for `0 ≤ x ≤ y ≤ 1/500` and `x ln(1 + y/x) ≤ ω y ln 2` -/
lemma relax00_ineq {x y k0 ω : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) (hy : y ≤ 1 / 500) (hk0 : 0 < k0) (hk1 : k0 ≤ 1)
    (hω : x * Real.log (1 + y / x) ≤ ω * y * Real.log 2) :
    hb y + k0 * (1 - y) * (hb x - x / Real.log 2) - 1 / (249 / 250 * Real.log 2) * (x * (x + y)) - ω * y ≤
      hb (y + k0 * x * (1 - y)) := by
  have L := l2_pos
  rcases hx.lt_or_eq with hxp | hx0
  swap
  · subst hx0
    have : 0 ≤ ω * y := by
      have := hω; simp at this; exact nonneg_of_mul_nonneg_left (by linarith) L
    simp [hb_zero]; linarith
  have hyp : 0 < y := by linarith
  set b := k0 * x * (1 - y) with hbdef
  set v := y + b with hvdef
  have hb0 : 0 ≤ b := mul_nonneg (mul_nonneg hk0.le hx) (by linarith)
  have hbx : b ≤ x := by
    have : k0 * (1 - y) ≤ 1 := by nlinarith
    nlinarith
  have hv0 : 0 < v := by linarith
  have hvxy : v ≤ x + y := by linarith
  have hv1 : v ≤ 1 / 250 := by linarith
  have T := hb_tangent (y := y) (v := v) hyp.le (by linarith) (by linarith) hv0
  rw [show v - y = b by ring] at T
  -- the h(x) term
  have hx1 : k0 * (1 - y) * (hb x - x / Real.log 2) ≤ -(b * Real.log x) / Real.log 2 := by
    have := mul_le_mul_of_nonneg_left (hb_sub_le hxp (by linarith)) (by nlinarith : (0 : ℝ) ≤ k0 * (1 - y))
    have e : k0 * (1 - y) * (-(x * Real.log x) / Real.log 2) = -(b * Real.log x) / Real.log 2 := by ring
    linarith
  -- (i) b (log v − log x) ≤ ω y ln 2
  have i1 : b * (Real.log v - Real.log x) ≤ ω * y * Real.log 2 := by
    rw [← Real.log_div hv0.ne' hxp.ne']
    have l1 : Real.log (v / x) ≤ Real.log (1 + y / x) := by
      apply Real.log_le_log (by positivity)
      rw [div_le_iff₀ hxp, add_mul, div_mul_cancel₀ _ hxp.ne']; linarith
    have l0 : 0 ≤ Real.log (1 + y / x) := Real.log_nonneg (by have : 0 ≤ y / x := (by positivity); linarith)
    calc b * Real.log (v / x) ≤ b * Real.log (1 + y / x) := mul_le_mul_of_nonneg_left l1 hb0
      _ ≤ x * Real.log (1 + y / x) := mul_le_mul_of_nonneg_right hbx l0
      _ ≤ _ := hω
  -- (ii) −b log(1−v) ≤ x (x+y) / (249/250)
  have i2 : -(b * Real.log (1 - v)) ≤ x * (x + y) / (249 / 250) := by
    have l := log_one_sub_ge (u := v) (by linarith)
    have a : -(b * Real.log (1 - v)) ≤ b * (v / (1 - v)) := by nlinarith [mul_le_mul_of_nonneg_left l hb0]
    have c1 : v / (1 - v) ≤ (x + y) / (249 / 250) := by
      rw [div_le_div_iff₀ (by linarith) (by norm_num)]; nlinarith
    have c2 : b * (v / (1 - v)) ≤ x * ((x + y) / (249 / 250)) :=
      mul_le_mul hbx c1 (div_nonneg hv0.le (by linarith)) hx
    have e : x * ((x + y) / (249 / 250)) = x * (x + y) / (249 / 250) := by ring
    linarith
  have hT : b * hb1 v = (b * Real.log (1 - v) - b * Real.log v) / Real.log 2 := by unfold hb1; ring
  have goal : k0 * (1 - y) * (hb x - x / Real.log 2) - 1 / (249 / 250 * Real.log 2) * (x * (x + y)) - ω * y
      ≤ b * hb1 v := by
    rw [hT]
    have e1 : 1 / (249 / 250 * Real.log 2) * (x * (x + y)) = x * (x + y) / (249 / 250) / Real.log 2 := by
      field_simp
    have e2 : ω * y = ω * y * Real.log 2 / Real.log 2 := by field_simp
    rw [e1, e2]
    have : -(b * Real.log x) / Real.log 2 - x * (x + y) / (249 / 250) / Real.log 2 - ω * y * Real.log 2 / Real.log 2
        ≤ (b * Real.log (1 - v) - b * Real.log v) / Real.log 2 := by
      rw [← sub_div, ← sub_div]
      apply div_le_div_of_nonneg_right _ L.le
      nlinarith
    linarith
  linarith

end UCFormal.PCC
