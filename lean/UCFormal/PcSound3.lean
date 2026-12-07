module

public import UCFormal.PcSound2

@[expose] public section

/-!
# Soundness of `PcComp` (part 3: the variables `z`, their directional derivatives, `zjet`)

`z = (x, y, k(x), k(y), h(s), h(r))`, `s = 1 − (1−x)(1−y)`, `r = θ y + (1−θ) s`, `θ = 4/25`,
`k = h` (cells 32, 33) or `k = (h − hg) · iw`.
-/

open Finset Real UCFormal.FC

namespace UCFormal.PCC

/-- a function `ℕ → ℝ` from six values -/
def L6 (a0 a1 a2 a3 a4 a5 : ℝ) : ℕ → ℝ
  | 0 => a0
  | 1 => a1
  | 2 => a2
  | 3 => a3
  | 4 => a4
  | 5 => a5
  | _ => 0

lemma lmem6 {a0 a1 a2 a3 a4 a5 : I} {b0 b1 b2 b3 b4 b5 : ℝ} (h0 : Mem a0 b0) (h1 : Mem a1 b1)
    (h2 : Mem a2 b2) (h3 : Mem a3 b3) (h4 : Mem a4 b4) (h5 : Mem a5 b5) :
    LMem [a0, a1, a2, a3, a4, a5] (L6 b0 b1 b2 b3 b4 b5) := by
  intro k hk
  interval_cases k <;> simpa [get, L6]

/-! ## real side data -/

structure RSide where
  spec : Bool
  hg : ℝ
  iw : ℝ

def SMem (sd : Side) (rs : RSide) : Prop :=
  sd.spec = rs.spec ∧ (rs.spec = false → Mem sd.hg rs.hg ∧ Mem sd.iw rs.iw)

noncomputable def kf (rs : RSide) (t : ℝ) : ℝ := if rs.spec then hb t else (hb t - rs.hg) * rs.iw
noncomputable def kf1 (rs : RSide) (t : ℝ) : ℝ := if rs.spec then hb1 t else hb1 t * rs.iw
noncomputable def kf2 (rs : RSide) (t : ℝ) : ℝ := if rs.spec then hb2 t else hb2 t * rs.iw

lemma kvar_sound {sd : Side} {rs : RSide} (hs : SMem sd rs) {H : I × I × I} {t : ℝ}
    (h0 : Mem H.1 (hb t)) (h1 : Mem H.2.1 (hb1 t)) (h2 : Mem H.2.2 (hb2 t)) :
    Mem (kvar sd H).1 (kf rs t) ∧ Mem (kvar sd H).2.1 (kf1 rs t) ∧ Mem (kvar sd H).2.2 (kf2 rs t) := by
  obtain ⟨e, hm⟩ := hs
  unfold kvar kf kf1 kf2
  cases hsp : rs.spec
  · obtain ⟨mg, mi⟩ := hm hsp
    rw [e, hsp]
    simp only [Bool.false_eq_true, ite_false]
    exact ⟨mem_mul (mem_sub h0 mg) mi, mem_mul h1 mi, mem_mul h2 mi⟩
  · rw [e, hsp]
    simp only [ite_true]
    exact ⟨h0, h1, h2⟩

lemma kf_hasDerivAt (rs : RSide) {t : ℝ} (h0 : 0 < t) (h1 : t < 1) :
    HasDerivAt (kf rs) (kf1 rs t) t := by
  unfold kf kf1
  cases rs.spec
  · simp only [Bool.false_eq_true, ite_false]
    exact ((hasDerivAt_hb h0 h1).sub_const rs.hg).mul_const rs.iw
  · simpa using hasDerivAt_hb h0 h1

lemma kf1_hasDerivAt (rs : RSide) {t : ℝ} (h0 : 0 < t) (h1 : t < 1) :
    HasDerivAt (kf1 rs) (kf2 rs t) t := by
  unfold kf1 kf2
  cases rs.spec
  · simp only [Bool.false_eq_true, ite_false]
    exact (hasDerivAt_hb1 h0 h1).mul_const rs.iw
  · simpa using hasDerivAt_hb1 h0 h1

lemma hb_comp {f : ℝ → ℝ} {f' t : ℝ} (hf : HasDerivAt f f' t) (h0 : 0 < f t) (h1 : f t < 1) :
    HasDerivAt (fun s => hb (f s)) (hb1 (f t) * f') t := (hasDerivAt_hb h0 h1).comp t hf

lemma hb1_comp {f : ℝ → ℝ} {f' t : ℝ} (hf : HasDerivAt f f' t) (h0 : 0 < f t) (h1 : f t < 1) :
    HasDerivAt (fun s => hb1 (f s)) (hb2 (f t) * f') t := (hasDerivAt_hb1 h0 h1).comp t hf

lemma kf_comp (rs : RSide) {f : ℝ → ℝ} {f' t : ℝ} (hf : HasDerivAt f f' t) (h0 : 0 < f t) (h1 : f t < 1) :
    HasDerivAt (fun s => kf rs (f s)) (kf1 rs (f t) * f') t := (kf_hasDerivAt rs h0 h1).comp t hf

lemma kf1_comp (rs : RSide) {f : ℝ → ℝ} {f' t : ℝ} (hf : HasDerivAt f f' t) (h0 : 0 < f t) (h1 : f t < 1) :
    HasDerivAt (fun s => kf1 rs (f s)) (kf2 rs (f t) * f') t := (kf1_hasDerivAt rs h0 h1).comp t hf

/-! ## the variables and their derivatives -/

noncomputable def sR (x y : ℝ) : ℝ := 1 - (1 - x) * (1 - y)
noncomputable def rR (x y : ℝ) : ℝ := thR * y + (1 - thR) * sR x y
/-- `∂_w s` -/
noncomputable def swR (w1 w2 x y : ℝ) : ℝ := (1 - y) * w1 + (1 - x) * w2
noncomputable def rwR (w1 w2 x y : ℝ) : ℝ := thR * w2 + (1 - thR) * swR w1 w2 x y

noncomputable def zR (sx sy : RSide) (x y : ℝ) : ℕ → ℝ :=
  L6 x y (kf sx x) (kf sy y) (hb (sR x y)) (hb (rR x y))

/-- derivatives along `w` -/
noncomputable def z1R (sx sy : RSide) (w1 w2 x y : ℝ) : ℕ → ℝ :=
  L6 w1 w2 (kf1 sx x * w1) (kf1 sy y * w2) (hb1 (sR x y) * swR w1 w2 x y) (hb1 (rR x y) * rwR w1 w2 x y)

/-- second derivatives along `a`, `b` -/
noncomputable def z2R (sx sy : RSide) (a1 a2 b1 b2 x y : ℝ) : ℕ → ℝ :=
  L6 0 0 (kf2 sx x * (a1 * b1)) (kf2 sy y * (a2 * b2))
    (hb2 (sR x y) * (swR a1 a2 x y * swR b1 b2 x y) + hb1 (sR x y) * (-(a1 * b2 + a2 * b1)))
    (hb2 (rR x y) * (rwR a1 a2 x y * rwR b1 b2 x y) + hb1 (rR x y) * ((1 - thR) * (-(a1 * b2 + a2 * b1))))

/-- all arguments of `h` inside `(0,1)` -/
structure RValid (x y : ℝ) : Prop where
  x0 : 0 < x
  x1 : x < 1
  y0 : 0 < y
  y1 : y < 1
  s0 : 0 < sR x y
  s1 : sR x y < 1
  r0 : 0 < rR x y
  r1 : rR x y < 1

section line
variable (sx sy : RSide) (x y a1 a2 b1 b2 t : ℝ)

lemma hd_lin (c d : ℝ) : HasDerivAt (fun s => c + s * d) d t := by
  simpa using ((hasDerivAt_id t).mul_const d).const_add c

lemma hd_s : HasDerivAt (fun s => sR (x + s * a1) (y + s * a2))
    (swR a1 a2 (x + t * a1) (y + t * a2)) t := by
  have h := ((hd_lin t x a1).const_sub 1).mul ((hd_lin t y a2).const_sub 1) |>.const_sub 1
  unfold sR swR
  convert h using 1; ring

lemma hd_r : HasDerivAt (fun s => rR (x + s * a1) (y + s * a2))
    (rwR a1 a2 (x + t * a1) (y + t * a2)) t := by
  have h := ((hd_lin t y a2).const_mul thR).add ((hd_s x y a1 a2 t).const_mul (1 - thR))
  unfold rR rwR
  convert h using 1

lemma hd_sw : HasDerivAt (fun s => swR b1 b2 (x + s * a1) (y + s * a2)) (-(a1 * b2 + a2 * b1)) t := by
  have h := (((hd_lin t y a2).const_sub 1).mul_const b1).add (((hd_lin t x a1).const_sub 1).mul_const b2)
  unfold swR
  convert h using 1; ring

lemma hd_rw : HasDerivAt (fun s => rwR b1 b2 (x + s * a1) (y + s * a2))
    ((1 - thR) * (-(a1 * b2 + a2 * b1))) t := by
  have h := (hd_sw x y a1 a2 b1 b2 t).const_mul (1 - thR) |>.const_add (thR * b2)
  unfold rwR
  convert h using 1

theorem line_z (hv : RValid (x + t * a1) (y + t * a2)) :
    ∀ k < 6, HasDerivAt (fun s => zR sx sy (x + s * a1) (y + s * a2) k)
      (z1R sx sy a1 a2 (x + t * a1) (y + t * a2) k) t := by
  intro k hk
  interval_cases k <;> simp only [zR, z1R, L6]
  · exact hd_lin t x a1
  · exact hd_lin t y a2
  · exact kf_comp sx (hd_lin t x a1) hv.x0 hv.x1
  · exact kf_comp sy (hd_lin t y a2) hv.y0 hv.y1
  · exact hb_comp (hd_s x y a1 a2 t) hv.s0 hv.s1
  · exact hb_comp (hd_r x y a1 a2 t) hv.r0 hv.r1

theorem line_z1 (hv : RValid (x + t * a1) (y + t * a2)) :
    ∀ k < 6, HasDerivAt (fun s => z1R sx sy b1 b2 (x + s * a1) (y + s * a2) k)
      (z2R sx sy a1 a2 b1 b2 (x + t * a1) (y + t * a2) k) t := by
  intro k hk
  interval_cases k <;> simp only [z1R, z2R, L6]
  · exact hasDerivAt_const _ _
  · exact hasDerivAt_const _ _
  · have h := (kf1_comp sx (hd_lin t x a1) hv.x0 hv.x1).mul_const b1
    exact h.congr_deriv (by ring)
  · have h := (kf1_comp sy (hd_lin t y a2) hv.y0 hv.y1).mul_const b2
    exact h.congr_deriv (by ring)
  · have h := (hb1_comp (hd_s x y a1 a2 t) hv.s0 hv.s1).mul (hd_sw x y a1 a2 b1 b2 t)
    exact h.congr_deriv (by ring)
  · have h := (hb1_comp (hd_r x y a1 a2 t) hv.r0 hv.r1).mul (hd_rw x y a1 a2 b1 b2 t)
    exact h.congr_deriv (by ring)

end line

/-! ## `zjet` -/

lemma mem_S' {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) :
    Mem (sub oneI (mul (sub oneI X) (sub oneI Y))) (sR x y) :=
  mem_sub mem_oneI (mem_mul (mem_sub mem_oneI hx) (mem_sub mem_oneI hy))

lemma mem_R' {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) :
    Mem (add (mul thP Y) (mul omtP (sub oneI (mul (sub oneI X) (sub oneI Y))))) (rR x y) :=
  mem_add (mem_mul mem_thP hy) (mem_mul mem_omtP (mem_S' hx hy))

theorem validB_sound {X Y : I} {x y : ℝ} (hv : validB X Y = true) (hx : Mem X x) (hy : Mem Y y) :
    RValid x y ∧ posT X = true ∧ posT Y = true ∧
      posT (sub oneI (mul (sub oneI X) (sub oneI Y))) = true ∧
      posT (add (mul thP Y) (mul omtP (sub oneI (mul (sub oneI X) (sub oneI Y))))) = true := by
  simp only [validB, Bool.and_eq_true] at hv
  obtain ⟨⟨⟨p1, p2⟩, p3⟩, p4⟩ := hv
  have a := posT_unit p1 hx
  have b := posT_unit p2 hy
  have c := posT_unit p3 (mem_S' hx hy)
  have d := posT_unit p4 (mem_R' hx hy)
  exact ⟨⟨a.1, a.2, b.1, b.2, c.1, c.2, d.1, d.2⟩, p1, p2, p3, p4⟩

theorem zjet_sound {sx sy : Side} {rsx rsy : RSide} (hsx : SMem sx rsx) (hsy : SMem sy rsy)
    {X Y : I} {x y : ℝ} (hv : validB X Y = true) (hx : Mem X x) (hy : Mem Y y) (u v : ℤ × ℤ) :
    LMem (zjet sx sy X Y u v).1 (zR rsx rsy x y) ∧
    LMem (zjet sx sy X Y u v).2.1 (z1R rsx rsy u.1 u.2 x y) ∧
    LMem (zjet sx sy X Y u v).2.2.1 (z1R rsx rsy v.1 v.2 x y) ∧
    LMem (zjet sx sy X Y u v).2.2.2.1 (z2R rsx rsy u.1 u.2 u.1 u.2 x y) ∧
    LMem (zjet sx sy X Y u v).2.2.2.2.1 (z2R rsx rsy u.1 u.2 v.1 v.2 x y) ∧
    LMem (zjet sx sy X Y u v).2.2.2.2.2 (z2R rsx rsy v.1 v.2 v.1 v.2 x y) := by
  obtain ⟨_, pX, pY, pS, pR⟩ := validB_sound hv hx hy
  have mS := mem_S' hx hy
  have mR := mem_R' hx hy
  obtain ⟨hs0, hs1, hs2⟩ := hJ_sound pS mS
  obtain ⟨hr0, hr1, hr2⟩ := hJ_sound pR mR
  obtain ⟨hx0, hx1, hx2⟩ := hJ_sound pX hx
  obtain ⟨hy0, hy1, hy2⟩ := hJ_sound pY hy
  obtain ⟨kx0, kx1, kx2⟩ := kvar_sound hsx hx0 hx1 hx2
  obtain ⟨ky0, ky1, ky2⟩ := kvar_sound hsy hy0 hy1 hy2
  have mU := mem_sub mem_oneI hx
  have mV := mem_sub mem_oneI hy
  have msw : ∀ w : ℤ × ℤ, Mem (add (mul (sub oneI Y) (ivec w.1)) (mul (sub oneI X) (ivec w.2)))
      (swR w.1 w.2 x y) := fun w => (mem_add (mem_mul mV (mem_ivec w.1)) (mem_mul mU (mem_ivec w.2))).congr
        (by unfold swR; ring)
  have mrw : ∀ w : ℤ × ℤ, Mem (add (mul thP (ivec w.2))
      (mul omtP (add (mul (sub oneI Y) (ivec w.1)) (mul (sub oneI X) (ivec w.2))))) (rwR w.1 w.2 x y) :=
    fun w => (mem_add (mem_mul mem_thP (mem_ivec w.2)) (mem_mul mem_omtP (msw w))).congr (by unfold rwR; ring)
  have m1 : ∀ w : ℤ × ℤ, LMem [ivec w.1, ivec w.2, mul (kvar sx (hJ X)).2.1 (ivec w.1),
      mul (kvar sy (hJ Y)).2.1 (ivec w.2),
      mul (hJ (sub oneI (mul (sub oneI X) (sub oneI Y)))).2.1
        (add (mul (sub oneI Y) (ivec w.1)) (mul (sub oneI X) (ivec w.2))),
      mul (hJ (add (mul thP Y) (mul omtP (sub oneI (mul (sub oneI X) (sub oneI Y)))))).2.1
        (add (mul thP (ivec w.2)) (mul omtP (add (mul (sub oneI Y) (ivec w.1)) (mul (sub oneI X) (ivec w.2)))))]
      (z1R rsx rsy w.1 w.2 x y) := fun w =>
    lmem6 (mem_ivec w.1) (mem_ivec w.2) (mem_mul kx1 (mem_ivec w.1)) (mem_mul ky1 (mem_ivec w.2))
      (mem_mul hs1 (msw w)) (mem_mul hr1 (mrw w))
  have m2 : ∀ a b : ℤ × ℤ, LMem [zero, zero, mul (kvar sx (hJ X)).2.2 (ivec (a.1 * b.1)),
      mul (kvar sy (hJ Y)).2.2 (ivec (a.2 * b.2)),
      add (mul (hJ (sub oneI (mul (sub oneI X) (sub oneI Y)))).2.2
          (mul (add (mul (sub oneI Y) (ivec a.1)) (mul (sub oneI X) (ivec a.2)))
            (add (mul (sub oneI Y) (ivec b.1)) (mul (sub oneI X) (ivec b.2)))))
        (mul (hJ (sub oneI (mul (sub oneI X) (sub oneI Y)))).2.1 (ivec (-(a.1 * b.2 + a.2 * b.1)))),
      add (mul (hJ (add (mul thP Y) (mul omtP (sub oneI (mul (sub oneI X) (sub oneI Y)))))).2.2
          (mul (add (mul thP (ivec a.2)) (mul omtP (add (mul (sub oneI Y) (ivec a.1)) (mul (sub oneI X) (ivec a.2)))))
            (add (mul thP (ivec b.2)) (mul omtP (add (mul (sub oneI Y) (ivec b.1)) (mul (sub oneI X) (ivec b.2)))))))
        (mul (hJ (add (mul thP Y) (mul omtP (sub oneI (mul (sub oneI X) (sub oneI Y)))))).2.1
          (mul omtP (ivec (-(a.1 * b.2 + a.2 * b.1)))))]
      (z2R rsx rsy a.1 a.2 b.1 b.2 x y) := fun a b => by
    have e1 : Mem (ivec (a.1 * b.1)) ((a.1 : ℝ) * b.1) := (mem_ivec _).congr (by push_cast; ring)
    have e2 : Mem (ivec (a.2 * b.2)) ((a.2 : ℝ) * b.2) := (mem_ivec _).congr (by push_cast; ring)
    have e3 : Mem (ivec (-(a.1 * b.2 + a.2 * b.1))) (-((a.1 : ℝ) * b.2 + a.2 * b.1)) :=
      (mem_ivec _).congr (by push_cast; ring)
    exact lmem6 mem_zero mem_zero (mem_mul kx2 e1) (mem_mul ky2 e2)
      (mem_add (mem_mul hs2 (mem_mul (msw a) (msw b))) (mem_mul hs1 e3))
      (mem_add (mem_mul hr2 (mem_mul (mrw a) (mrw b))) (mem_mul hr1 (mem_mul mem_omtP e3)))
  refine ⟨?_, m1 u, m1 v, m2 u u, m2 u v, m2 v v⟩
  exact lmem6 hx hy kx0 ky0 hs0 hr0

end UCFormal.PCC
