module

public import UCFormal.PbSound1
public import UCFormal.PcReduce1

@[expose] public section

/-!
# Boundary soundness, part 2: atom boxes

`atoms4_sound`: for `x ∈ [x0, x1]`, `y ∈ [y0, y1]` (rational endpoints in `[0,1]`) the computed box contains
`zB x y = (x, y, √(h(x)/h(g_1)), √(h(y)/h(g_1)), h(s), h(r), h(x), h(y))`.
-/

open Finset Real UCFormal.FC UCFormal.PC

namespace UCFormal.PCC

/-! ## entropy facts -/

lemma hb_le_one (x : ℝ) : hb x ≤ 1 := by
  rw [hb_eq_F, div_le_one L_pos]; exact Real.binEntropy_le_log_two

lemma hb_symm (x : ℝ) : hb (1 - x) = hb x := by
  rw [hb_eq_F, hb_eq_F, Real.binEntropy_one_sub]

/-- `h` on `[0,1]` is at least the smaller of its values at the ends of any subinterval -/
lemma hb_ge_min {a v b : ℝ} (ha : 0 ≤ a) (hav : a ≤ v) (hvb : v ≤ b) (hb1 : b ≤ 1) :
    min (hb a) (hb b) ≤ hb v := by
  rcases le_total v (1 / 2) with h | h
  · exact (min_le_left _ _).trans (hb_mono ha hav h)
  · exact (min_le_right _ _).trans (hb_anti h hvb hb1)

/-! ## rational points -/

/-- the value of a rational `n/d` -/
noncomputable def qv (q : QN) : ℝ := (q.1 : ℝ) / q.2

lemma mem_qiv {q : QN} (hd : 0 < q.2) : Mem (qiv q) (qv q) := mem_qI hd rfl

/-- a rational in `[0,1]` with positive denominator -/
def QOK (q : QN) : Prop := 0 < q.2 ∧ q.1 ≤ q.2

lemma qv_nonneg (q : QN) : 0 ≤ qv q := by unfold qv; positivity

lemma qv_le_one {q : QN} (h : QOK q) : qv q ≤ 1 := by
  unfold qv; rw [div_le_one (by exact_mod_cast h.1)]; exact_mod_cast h.2

lemma posT_qI_tiny : posT (qI 1 p60) = true := by decide +kernel

lemma hTiny_ge : hb (1 / (p60 : ℝ)) * O ≤ (hTiny : ℝ) := by
  have := (hJ_sound posT_qI_tiny (mem_qI (n := 1) (d := p60) (by unfold p60; norm_num) rfl)).1.2
  unfold hTiny; push_cast at this ⊢; simpa using this

theorem hPt_sound {q : QN} (h : QOK q) : Mem (hPt q) (hb (qv q)) := by
  obtain ⟨hd, hnd⟩ := h
  have hdR : (0 : ℝ) < q.2 := by exact_mod_cast hd
  unfold hPt
  by_cases h0 : q.1 = 0 ∨ q.2 ≤ q.1
  · rw [if_pos h0]
    have : hb (qv q) = 0 := by
      rcases h0 with h0 | h0
      · simp [qv, h0, hb]
      · have : q.1 = q.2 := le_antisymm hnd h0
        simp [qv, this, div_self hdR.ne', hb]
    rw [this]; exact mem_zero
  rw [if_neg h0]
  push_neg at h0
  have hv0 := qv_nonneg q
  have hv1 : qv q ≤ 1 := qv_le_one ⟨hd, hnd⟩
  have hnn := hb_nonneg_F hv0 hv1
  by_cases ht : Nat.min q.1 (q.2 - q.1) * p60 < q.2
  · rw [if_pos ht]
    refine ⟨by simp only [Int.cast_zero]; exact mul_nonneg hnn O_pos.le, ?_⟩
    simp only
    refine le_trans ?_ hTiny_ge
    apply mul_le_mul_of_nonneg_right _ O_pos.le
    have hp : (0 : ℝ) < p60 := by unfold p60; norm_num
    have hp2 : (1 : ℝ) / p60 ≤ 1 / 2 := by
      rw [div_le_div_iff₀ hp (by norm_num)]; unfold p60; norm_num
    by_cases hm : q.1 ≤ q.2 - q.1
    · rw [show Nat.min q.1 (q.2 - q.1) = q.1 from by unfold Nat.min; simp [hm]] at ht
      have : qv q ≤ 1 / p60 := by
        unfold qv; rw [div_le_div_iff₀ hdR hp]
        have : (q.1 : ℝ) * p60 < q.2 := by exact_mod_cast ht
        linarith
      exact hb_mono hv0 this hp2
    · rw [show Nat.min q.1 (q.2 - q.1) = q.2 - q.1 from by unfold Nat.min; exact Nat.min_eq_right (by omega)] at ht
      have e : (((q.2 - q.1 : ℕ)) : ℝ) = q.2 - q.1 := by push_cast [Nat.cast_sub hnd]; ring
      have : 1 - qv q ≤ 1 / p60 := by
        unfold qv; rw [one_sub_div hdR.ne', div_le_div_iff₀ hdR hp]
        have : (((q.2 - q.1 : ℕ)) : ℝ) * p60 < q.2 := by exact_mod_cast ht
        rw [e] at this; linarith
      rw [← hb_symm]
      exact hb_mono (by linarith) this hp2
  · rw [if_neg ht]
    split_ifs with hp
    · exact (hJ_sound hp (mem_qiv hd)).1
    · refine ⟨by simp only [Int.cast_zero]; exact mul_nonneg hnn O_pos.le, ?_⟩
      simp only; rw [one_cast]
      nlinarith [hb_le_one (qv q), O_pos]

theorem hRange_sound {q0 q1 : QN} (h0 : QOK q0) (h1 : QOK q1) {v : ℝ} (hv0 : qv q0 ≤ v) (hv1 : v ≤ qv q1) :
    Mem (hRange q0 q1) (hb v) := by
  have P0 := hPt_sound h0
  have P1 := hPt_sound h1
  have a0 := qv_nonneg q0
  have b1 := qv_le_one h1
  have hO := O_pos
  have d0 : (0 : ℝ) < q0.2 := by exact_mod_cast h0.1
  have d1 : (0 : ℝ) < q1.2 := by exact_mod_cast h1.1
  unfold hRange
  split_ifs with c1 c2
  · have hq : qv q1 ≤ 1 / 2 := by
      unfold qv; rw [div_le_iff₀ d1]; have : (2 * q1.1 : ℝ) ≤ q1.2 := by exact_mod_cast c1
      linarith
    have m1 := hb_mono a0 hv0 (hv1.trans hq)
    have m2 := hb_mono (a0.trans hv0) hv1 hq
    exact ⟨P0.1.trans (by nlinarith), (by nlinarith : hb v * O ≤ hb (qv q1) * O).trans P1.2⟩
  · have hq : 1 / 2 ≤ qv q0 := by
      unfold qv; rw [le_div_iff₀ d0]; have : (q0.2 : ℝ) ≤ 2 * q0.1 := by exact_mod_cast c2
      linarith
    have m1 := hb_anti hq hv0 (hv1.trans b1)
    have m2 := hb_anti (hq.trans hv0) hv1 b1
    exact ⟨P1.1.trans (by nlinarith), (by nlinarith : hb v * O ≤ hb (qv q0) * O).trans P0.2⟩
  · have hm := hb_ge_min a0 hv0 hv1 b1
    constructor
    · simp only; rw [imin_eq]; push_cast
      rcases min_choice (hb (qv q0)) (hb (qv q1)) with e | e <;> rw [e] at hm
      · exact (min_le_left _ _).trans (P0.1.trans (by nlinarith))
      · exact (min_le_right _ _).trans (P1.1.trans (by nlinarith))
    · simp only; rw [one_cast]; nlinarith [hb_le_one v]

/-! ## square roots -/

lemma isqrt_le (n : ℕ) : (sqrtB n).1 * (sqrtB n).1 ≤ n := by
  unfold sqrtB; simp only; split_ifs with h
  · exact h
  · simp

lemma le_isqrt (n : ℕ) : n ≤ (sqrtB n).2 * (sqrtB n).2 := by
  unfold sqrtB; simp only; split_ifs with h
  · exact h
  · nlinarith

theorem sqrtI_sound {H G : I} {h g : ℝ} (hH : Mem H h) (hG : Mem G g) (hpos : 0 < G.1) (h0 : 0 ≤ h) :
    Mem (sqrtI H G) (Real.sqrt (h / g)) := by
  have hT := mem_divI hH hG hpos
  have hO := O_pos
  have hg : 0 < g := by
    have := hG.1; have : (0 : ℝ) < G.1 := by exact_mod_cast hpos
    nlinarith
  set v := h / g with hv
  have v0 : 0 ≤ v := div_nonneg h0 hg.le
  set T := divI H G with hTdef
  have key : Real.sqrt (v * O * O) = Real.sqrt v * O := by
    rw [mul_assoc, Real.sqrt_mul v0, Real.sqrt_mul_self hO.le]
  have hT1 : T.1 ≤ v * O := by exact_mod_cast hT.1
  have hT2 : v * O ≤ T.2 := by exact_mod_cast hT.2
  have hN : ((oneN : ℕ) : ℝ) = O := oneN_cast
  unfold sqrtI
  rw [← hTdef]
  constructor
  · simp only [Int.ofNat_eq_coe, Int.cast_natCast]
    set L := (sqrtB (T.1.toNat * oneN)).1
    have hL := isqrt_le (T.1.toNat * oneN)
    have hLR : (L : ℝ) * L ≤ (T.1.toNat : ℝ) * O := by
      rw [← hN]; exact_mod_cast hL
    have htn : (T.1.toNat : ℝ) ≤ v * O := by
      rcases le_or_gt 0 T.1 with h | h
      · have : ((T.1.toNat : ℤ) : ℝ) = (T.1 : ℝ) := by exact_mod_cast Int.toNat_of_nonneg h
        push_cast at this; rw [this]; exact hT1
      · rw [Int.toNat_eq_zero.mpr h.le]; simp; positivity
    have : (L : ℝ) ^ 2 ≤ v * O * O := by nlinarith
    rw [← key]
    exact (le_abs_self _).trans (Real.abs_le_sqrt this)
  · simp only [Int.ofNat_eq_coe, Int.cast_natCast]
    set U := (sqrtB (T.2.toNat * oneN)).2
    have hU := le_isqrt (T.2.toNat * oneN)
    have hUR : (T.2.toNat : ℝ) * O ≤ (U : ℝ) * U := by
      rw [← hN]; exact_mod_cast hU
    have h2 : 0 ≤ T.2 := by
      have : (0 : ℝ) ≤ T.2 := le_trans (by positivity) hT2
      exact_mod_cast this
    have htn : ((T.2.toNat : ℕ) : ℝ) = (T.2 : ℝ) := by
      have : ((T.2.toNat : ℤ) : ℝ) = (T.2 : ℝ) := by exact_mod_cast Int.toNat_of_nonneg h2
      push_cast at this; exact this
    rw [htn] at hUR
    rw [← key, ← Real.sqrt_mul_self (Nat.cast_nonneg U)]
    exact Real.sqrt_le_sqrt (by nlinarith)

/-! ## the atom box -/

/-- the eight real atoms -/
noncomputable def zB (x y : ℝ) : ℕ → ℝ := fun k =>
  if k = 0 then x else if k = 1 then y else if k = 2 then Real.sqrt (hb x / hb (g 1))
  else if k = 3 then Real.sqrt (hb y / hb (g 1)) else if k = 4 then hb (sR x y)
  else if k = 5 then hb (rR x y) else if k = 6 then hb x else hb y

lemma QOK_sOf {x y : QN} (hx : QOK x) (hy : QOK y) : QOK (sOf x y) := by
  obtain ⟨a, b⟩ := hx; obtain ⟨c, d⟩ := hy
  refine ⟨Nat.mul_pos a c, ?_⟩
  simp only [sOf]
  have : x.1 * y.1 ≤ x.1 * y.2 := Nat.mul_le_mul_left _ d
  have : x.1 * y.2 + y.1 * x.2 - x.1 * y.1 ≤ x.2 * y.2 := by
    have h1 : x.1 * y.2 ≤ x.2 * y.2 := Nat.mul_le_mul_right _ b
    have h2 : y.1 * x.2 ≤ y.2 * x.2 := Nat.mul_le_mul_right _ d
    have h4 : x.2 * y.2 + x.1 * y.1 ≥ x.1 * y.2 + y.1 * x.2 := by nlinarith
    omega
  exact this

lemma qv_sOf {x y : QN} (hx : QOK x) (hy : QOK y) : qv (sOf x y) = sR (qv x) (qv y) := by
  obtain ⟨a, b⟩ := hx; obtain ⟨c, d⟩ := hy
  have h3 : x.1 * y.1 ≤ x.1 * y.2 + y.1 * x.2 := le_trans (Nat.mul_le_mul_left _ d) (Nat.le_add_right _ _)
  unfold qv sOf sR
  simp only
  rw [Nat.cast_sub h3]
  have : (0 : ℝ) < x.2 := by exact_mod_cast a
  have : (0 : ℝ) < y.2 := by exact_mod_cast c
  push_cast
  field_simp
  ring

lemma QOK_rOf {x y : QN} (hx : QOK x) (hy : QOK y) : QOK (rOf x y) := by
  have hs := QOK_sOf hx hy
  obtain ⟨a, b⟩ := hx; obtain ⟨c, d⟩ := hy
  refine ⟨by simp only [rOf]; positivity, ?_⟩
  simp only [rOf]
  have e : (sOf x y).2 = x.2 * y.2 := rfl
  have h1 : (sOf x y).1 ≤ x.2 * y.2 := e ▸ hs.2
  have h2 : y.1 * x.2 ≤ x.2 * y.2 := by rw [Nat.mul_comm x.2]; exact Nat.mul_le_mul_right _ d
  omega

lemma qv_rOf {x y : QN} (hx : QOK x) (hy : QOK y) : qv (rOf x y) = rR (qv x) (qv y) := by
  have hs := qv_sOf hx hy
  obtain ⟨a, b⟩ := hx; obtain ⟨c, d⟩ := hy
  unfold rR thR
  rw [← hs]
  unfold qv rOf sOf
  have : (0 : ℝ) < x.2 := by exact_mod_cast a
  have : (0 : ℝ) < y.2 := by exact_mod_cast c
  simp only
  push_cast
  field_simp
  ring

lemma sR_mono {x x' y y' : ℝ} (hx : x ≤ x') (hy : y ≤ y') (hx1 : x' ≤ 1) (hy1 : y' ≤ 1) (hx0 : 0 ≤ x)
    (hy0 : 0 ≤ y) : sR x y ≤ sR x' y' := by
  unfold sR; nlinarith

lemma rR_mono {x x' y y' : ℝ} (hx : x ≤ x') (hy : y ≤ y') (hx1 : x' ≤ 1) (hy1 : y' ≤ 1) (hx0 : 0 ≤ x)
    (hy0 : 0 ≤ y) : rR x y ≤ rR x' y' := by
  have := sR_mono hx hy hx1 hy1 hx0 hy0
  unfold rR thR; nlinarith

lemma mem_hg1I : Mem hg1I (hb (g 1)) := mem_hg (le_refl 1) (by norm_num)
lemma hg1I_pos : 0 < hg1I.1 := by decide +kernel

lemma mem_seg {x0 x1 : QN} (h0 : QOK x0) (h1 : QOK x1) {x : ℝ} (hx0 : qv x0 ≤ x) (hx1 : x ≤ qv x1) :
    Mem ((qiv x0).1, (qiv x1).2) x := by
  have a := mem_qiv h0.1; have b := mem_qiv h1.1; have := O_pos
  exact ⟨a.1.trans (by nlinarith), (by nlinarith : x * O ≤ qv x1 * O).trans b.2⟩

theorem atoms4_sound {x0 x1 y0 y1 : QN} (a0 : QOK x0) (a1 : QOK x1) (b0 : QOK y0) (b1 : QOK y1)
    {x y : ℝ} (hx0 : qv x0 ≤ x) (hx1 : x ≤ qv x1) (hy0 : qv y0 ≤ y) (hy1 : y ≤ qv y1) :
    LMem8 (atoms4 x0 x1 y0 y1) (zB x y) := by
  have x0n := qv_nonneg x0; have y0n := qv_nonneg y0
  have x1l := qv_le_one a1; have y1l := qv_le_one b1
  have HX := hRange_sound a0 a1 hx0 hx1
  have HY := hRange_sound b0 b1 hy0 hy1
  have hxn : 0 ≤ hb x := hb_nonneg_F (by linarith) (by linarith)
  have hyn : 0 ≤ hb y := hb_nonneg_F (by linarith) (by linarith)
  have S := hRange_sound (QOK_sOf a0 b0) (QOK_sOf a1 b1) (v := sR x y)
    (by rw [qv_sOf a0 b0]; exact sR_mono hx0 hy0 (by linarith) (by linarith) x0n y0n)
    (by rw [qv_sOf a1 b1]; exact sR_mono hx1 hy1 x1l y1l (by linarith) (by linarith))
  have R := hRange_sound (QOK_rOf a0 b0) (QOK_rOf a1 b1) (v := rR x y)
    (by rw [qv_rOf a0 b0]; exact rR_mono hx0 hy0 (by linarith) (by linarith) x0n y0n)
    (by rw [qv_rOf a1 b1]; exact rR_mono hx1 hy1 x1l y1l (by linarith) (by linarith))
  intro k hk
  unfold atoms4
  interval_cases k <;> simp only [get, zB] <;> norm_num
  · exact mem_seg a0 a1 hx0 hx1
  · exact mem_seg b0 b1 hy0 hy1
  · exact sqrtI_sound HX mem_hg1I hg1I_pos hxn
  · exact sqrtI_sound HY mem_hg1I hg1I_pos hyn
  · exact S
  · exact R
  · exact HX
  · exact HY

end UCFormal.PCC
