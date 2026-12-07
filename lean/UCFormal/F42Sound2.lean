module

public import UCFormal.F42Sound

@[expose] public section

/-!
# Soundness of `F42Comp` (part 2: `logPt`, entropy, the enclosures `FsI`, `gradI`, derivatives)
-/

open Finset Real

namespace UCFormal.FC

lemma O_eq : O = 2 ^ 80 := by unfold O; norm_num

lemma log_O : Real.log O = 80 * Real.log 2 := by
  rw [O_eq, Real.log_pow]; norm_num

lemma l2_bounds : ((l2lo : ℤ) : ℝ) ≤ O * Real.log 2 ∧ O * Real.log 2 ≤ ((l2hi : ℤ) : ℝ) := by
  have h := lnw_spec 1 3 (by norm_num)
  rw [lnw13] at h
  have e : Real.log (1 + ((1 : ℕ) : ℝ) / ((3 : ℕ) : ℝ)) - Real.log (1 - ((1 : ℕ) : ℝ) / ((3 : ℕ) : ℝ))
      = Real.log 2 := by
    rw [← Real.log_div (by norm_num) (by norm_num)]; norm_num
  rw [e] at h
  obtain ⟨h1, h2⟩ := h
  unfold l2lo l2hi
  push_cast at h1 h2 ⊢
  exact ⟨h1, h2⟩

/-- `logPt m` encloses `2^80 · ln(m / 2^80)` -/
lemma logPt_spec (m : ℤ) (hm : 0 < m) : Mem (logPt m) (Real.log ((m : ℝ) / O)) := by
  have hO := O_pos
  obtain ⟨l2a, l2b⟩ := l2_bounds
  unfold logPt
  simp only [Nat.pow_eq, Nat.sub_eq, Nat.add_eq]
  set M := m.toNat with hMdef
  have hMm : ((M : ℕ) : ℝ) = (m : ℝ) := by
    have : ((M : ℕ) : ℤ) = m := Int.toNat_of_nonneg hm.le
    rw [← this]; push_cast; rfl
  have hM0 : M ≠ 0 := by omega
  set e := Nat.log2 M with hedef
  have hp : 2 ^ e ≤ M := Nat.log2_self_le hM0
  have hp0 : 0 < 2 ^ e := by positivity
  have hAB : M - 2 ^ e < M + 2 ^ e := by omega
  obtain ⟨w1, w2⟩ := lnw_spec (M - 2 ^ e) (M + 2 ^ e) hAB
  have hMpos : (0 : ℝ) < M := by exact_mod_cast Nat.pos_of_ne_zero hM0
  have hpR : (0 : ℝ) < 2 ^ e := by positivity
  have key : Real.log (1 + ((M - 2 ^ e : ℕ) : ℝ) / ((M + 2 ^ e : ℕ) : ℝ))
      - Real.log (1 - ((M - 2 ^ e : ℕ) : ℝ) / ((M + 2 ^ e : ℕ) : ℝ))
      = Real.log M - e * Real.log 2 := by
    rw [Nat.cast_sub hp]; push_cast
    have hB : (0 : ℝ) < M + 2 ^ e := by positivity
    have h1 : 1 + ((M : ℝ) - 2 ^ e) / (M + 2 ^ e) = 2 * M / (M + 2 ^ e) := by field_simp; ring
    have h2 : 1 - ((M : ℝ) - 2 ^ e) / (M + 2 ^ e) = 2 * 2 ^ e / (M + 2 ^ e) := by field_simp; ring
    rw [h1, h2, Real.log_div (by positivity) hB.ne', Real.log_div (by positivity) hB.ne',
      Real.log_mul (by norm_num) hMpos.ne', Real.log_mul (by norm_num) hpR.ne', Real.log_pow]
    ring
  rw [key] at w1 w2
  have hlog : Real.log ((m : ℝ) / O) * O
      = O * (Real.log M - e * Real.log 2) + ((e : ℝ) - 80) * (O * Real.log 2) := by
    rw [← hMm, Real.log_div hMpos.ne' hO.ne', log_O]; ring
  have hP : ((P : ℕ) : ℝ) = 80 := by unfold P; norm_num
  split_ifs with hc
  · have hcR : (0 : ℝ) ≤ (e : ℝ) - 80 := by
      have : (0 : ℤ) ≤ (e : ℤ) - (P : ℤ) := hc
      have : ((0 : ℤ) : ℝ) ≤ (((e : ℤ) - (P : ℤ) : ℤ) : ℝ) := by exact_mod_cast this
      push_cast at this; rw [hP] at this; exact this
    have c1 := mul_le_mul_of_nonneg_left l2a hcR
    have c2 := mul_le_mul_of_nonneg_left l2b hcR
    simp only [Mem, Int.ofNat_eq_coe]; push_cast; rw [hP, hlog]
    constructor <;> linarith
  · have hcR : (e : ℝ) - 80 ≤ 0 := by
      have : (e : ℤ) - (P : ℤ) < 0 := by omega
      have : (((e : ℤ) - (P : ℤ) : ℤ) : ℝ) < ((0 : ℤ) : ℝ) := by exact_mod_cast this
      push_cast at this; rw [hP] at this; exact this.le
    have c1 := mul_le_mul_of_nonpos_left l2a hcR
    have c2 := mul_le_mul_of_nonpos_left l2b hcR
    simp only [Mem, Int.ofNat_eq_coe]; push_cast; rw [hP, hlog]
    constructor <;> linarith

lemma inUnit_mem {T : I} {t : ℝ} (hu : inUnit T = true) (ht : Mem T t) : 0 < t ∧ t < 1 := by
  simp only [inUnit, Bool.and_eq_true, decide_eq_true_eq] at hu
  obtain ⟨h1, h2⟩ := hu
  obtain ⟨m1, m2⟩ := ht
  have hO := O_pos
  have a1 : (0 : ℝ) < (T.1 : ℝ) := by exact_mod_cast h1
  have a2 : (T.2 : ℝ) < ((one : ℤ) : ℝ) := by exact_mod_cast h2
  rw [one_cast] at a2
  constructor
  · by_contra h; push_neg at h; nlinarith
  · by_contra h; push_neg at h; nlinarith

/-- the logarithm enclosures -/
lemma lns_spec {T : I} {t : ℝ} (hu : inUnit T = true) (ht : Mem T t) :
    Mem (lns T).1 (Real.log t) ∧ Mem (lns T).2 (Real.log (1 - t)) := by
  have hO := O_pos
  have hO' : O ≠ 0 := hO.ne'
  have ⟨t0, t1⟩ := inUnit_mem hu ht
  simp only [inUnit, Bool.and_eq_true, decide_eq_true_eq] at hu
  obtain ⟨h1, h2⟩ := hu
  obtain ⟨m1, m2⟩ := ht
  have a1 : (0 : ℝ) < (T.1 : ℝ) := by exact_mod_cast h1
  have a2 : (T.2 : ℝ) < O := by rw [← one_cast]; exact_mod_cast h2
  have hT2 : 0 < T.2 := by
    have : (0 : ℝ) < (T.2 : ℝ) := by nlinarith
    exact_mod_cast this
  have q1 : 0 < one - T.2 := by omega
  have q2 : 0 < one - T.1 := by
    have : T.1 ≤ T.2 := by
      have : (T.1 : ℝ) ≤ T.2 := m1.trans m2
      exact_mod_cast this
    omega
  have L1 := logPt_spec T.1 h1
  have L2 := logPt_spec T.2 hT2
  have L3 := logPt_spec (one - T.2) q1
  have L4 := logPt_spec (one - T.1) q2
  push_cast at L3 L4
  rw [one_cast] at L3 L4
  -- the four points
  have p1 : (T.1 : ℝ) / O ≤ t := by rw [div_le_iff₀ hO]; exact m1
  have p2 : t ≤ (T.2 : ℝ) / O := by rw [le_div_iff₀ hO]; exact m2
  have p3 : (O - T.2) / O ≤ 1 - t := by rw [div_le_iff₀ hO]; nlinarith
  have p4 : 1 - t ≤ (O - T.1) / O := by rw [le_div_iff₀ hO]; nlinarith
  have g1 := Real.log_le_log (by positivity) p1
  have g2 := Real.log_le_log t0 p2
  have g3 := Real.log_le_log (div_pos (by linarith) hO) p3
  have g4 := Real.log_le_log (by linarith) p4
  simp only [lns, Mem] at L1 L2 L3 L4 ⊢
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · exact L1.1.trans (mul_le_mul_of_nonneg_right g1 hO.le)
  · exact (mul_le_mul_of_nonneg_right g2 hO.le).trans L2.2
  · exact L3.1.trans (mul_le_mul_of_nonneg_right g3 hO.le)
  · exact (mul_le_mul_of_nonneg_right g4 hO.le).trans L4.2

/-- `η'(t) = log(1-t) - log t` -/
noncomputable def deta (t : ℝ) : ℝ := Real.log (1 - t) - Real.log t

lemma etaL_spec {T : I} {t : ℝ} (hu : inUnit T = true) (ht : Mem T t) :
    Mem (etaL T (lns T)) (binEntropy t) := by
  obtain ⟨l1, l2⟩ := lns_spec hu ht
  exact (mem_sub (mem_neg (mem_mul ht l1)) (mem_mul (mem_sub mem_oneI ht) l2)).congr
    (UCFormal.Hent_eq t).symm

lemma detaL_spec {T : I} {t : ℝ} (hu : inUnit T = true) (ht : Mem T t) :
    Mem (detaL (lns T)) (deta t) := by
  obtain ⟨l1, l2⟩ := lns_spec hu ht
  exact mem_sub l2 l1

/-! ## constants -/

lemma mem_lam : Mem lamI lam42 := by
  simp only [Mem, lamI, lam42, O]; norm_num
lemma mem_oml : Mem omlI (1 - lam42) := by
  simp only [Mem, omlI, lam42, O]; norm_num
lemma mem_th : Mem thI theta42 := by
  simp only [Mem, thI, theta42, O]; norm_num
lemma mem_omt : Mem omtI (1 - theta42) := by
  simp only [Mem, omtI, theta42, O]; norm_num

/-! ## the function and its partial derivatives -/

noncomputable def sOf (x y : ℝ) : ℝ := x + y - x * y
noncomputable def rOf (x y : ℝ) : ℝ := theta42 * y + (1 - theta42) * sOf x y

/-- natural-unit `F42` on `x ≤ y` -/
noncomputable def Fs (x y : ℝ) : ℝ :=
  lam42 * (binEntropy (sOf x y) - (1 - y) * binEntropy x - (1 - x) * binEntropy y)
    + (1 - lam42) * binEntropy (rOf x y)

noncomputable def Fx (x y : ℝ) : ℝ :=
  lam42 * ((1 - y) * (deta (sOf x y) - deta x) + binEntropy y)
    + (1 - lam42) * (1 - theta42) * ((1 - y) * deta (rOf x y))

noncomputable def Fy (x y : ℝ) : ℝ :=
  lam42 * ((1 - x) * (deta (sOf x y) - deta y) + binEntropy x)
    + (1 - lam42) * ((theta42 + (1 - theta42) * (1 - x)) * deta (rOf x y))

lemma Fs_eq_F42 {x y : ℝ} (hxy : x ≤ y) : Real.log 2 * F42 x y = Fs x y := by
  rw [UCFormal.LF42 hxy]; unfold Fs rOf sOf UCFormal.natK; ring

lemma mem_S {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) : Mem (Sof X Y) (sOf x y) :=
  (mem_sub mem_oneI (mem_mul (mem_sub mem_oneI hx) (mem_sub mem_oneI hy))).congr (by unfold sOf; ring)

lemma mem_R {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) : Mem (Rof X Y) (rOf x y) :=
  mem_add (mem_mul mem_th hy) (mem_mul mem_omt (mem_S hx hy))

structure Valid (x y : ℝ) : Prop where
  x0 : 0 < x
  x1 : x < 1
  y0 : 0 < y
  y1 : y < 1
  s0 : 0 < sOf x y
  s1 : sOf x y < 1
  r0 : 0 < rOf x y
  r1 : rOf x y < 1

lemma valid_of {X Y : I} {x y : ℝ} (hv : validXY X Y = true) (hx : Mem X x) (hy : Mem Y y) :
    Valid x y := by
  simp only [validXY, Bool.and_eq_true] at hv
  obtain ⟨⟨⟨v1, v2⟩, v3⟩, v4⟩ := hv
  have a := inUnit_mem v1 hx
  have b := inUnit_mem v2 hy
  have c := inUnit_mem v3 (mem_S hx hy)
  have d := inUnit_mem v4 (mem_R hx hy)
  exact ⟨a.1, a.2, b.1, b.2, c.1, c.2, d.1, d.2⟩

lemma FsI_sound {X Y : I} {x y : ℝ} (hv : validXY X Y = true) (hx : Mem X x) (hy : Mem Y y) :
    Mem (FsI X Y) (Fs x y) := by
  simp only [validXY, Bool.and_eq_true] at hv
  obtain ⟨⟨⟨v1, v2⟩, v3⟩, v4⟩ := hv
  have hS := mem_S hx hy
  have hR := mem_R hx hy
  have k2 := mem_sub (mem_sub (etaL_spec v3 hS) (mem_mul (mem_sub mem_oneI hy) (etaL_spec v1 hx)))
    (mem_mul (mem_sub mem_oneI hx) (etaL_spec v2 hy))
  exact mem_add (mem_mul mem_lam k2) (mem_mul mem_oml (etaL_spec v4 hR))

lemma gradI_sound {X Y : I} {x y : ℝ} (hv : validXY X Y = true) (hx : Mem X x) (hy : Mem Y y) :
    Mem (gradI X Y).1 (Fx x y + Fy x y) ∧ Mem (gradI X Y).2 (Fy x y) := by
  simp only [validXY, Bool.and_eq_true] at hv
  obtain ⟨⟨⟨v1, v2⟩, v3⟩, v4⟩ := hv
  have hS := mem_S hx hy
  have hR := mem_R hx hy
  have ds := detaL_spec v3 hS
  have dr := detaL_spec v4 hR
  have dx := detaL_spec v1 hx
  have dy := detaL_spec v2 hy
  have ex := etaL_spec v1 hx
  have ey := etaL_spec v2 hy
  have hU := mem_sub mem_oneI hx
  have hV := mem_sub mem_oneI hy
  have FX : Mem _ (Fx x y) := mem_add (mem_mul mem_lam (mem_add (mem_mul hV (mem_sub ds dx)) ey))
    (mem_mul (mem_mul mem_oml mem_omt) (mem_mul hV dr))
  have FY : Mem _ (Fy x y) := mem_add (mem_mul mem_lam (mem_add (mem_mul hU (mem_sub ds dy)) ex))
    (mem_mul mem_oml (mem_mul (mem_add mem_th (mem_mul mem_omt hU)) dr))
  exact ⟨mem_add FX FY, FY⟩

/-! ## derivatives -/

lemma hasDerivAt_ent {g : ℝ → ℝ} {g' t : ℝ} (hg : HasDerivAt g g' t) (h0 : 0 < g t) (h1 : g t < 1) :
    HasDerivAt (fun u => binEntropy (g u)) (deta (g t) * g') t :=
  (Real.hasDerivAt_binEntropy h0.ne' h1.ne).comp t hg

lemma hasDerivAt_Fs {X Y : ℝ → ℝ} {x' y' t : ℝ} (hX : HasDerivAt X x' t) (hY : HasDerivAt Y y' t)
    (hv : Valid (X t) (Y t)) :
    HasDerivAt (fun u => Fs (X u) (Y u)) (Fx (X t) (Y t) * x' + Fy (X t) (Y t) * y') t := by
  have hS : HasDerivAt (fun u => sOf (X u) (Y u)) (x' + y' - (x' * Y t + X t * y')) t :=
    (hX.add hY).sub (hX.mul hY)
  have hR : HasDerivAt (fun u => rOf (X u) (Y u))
      (theta42 * y' + (1 - theta42) * (x' + y' - (x' * Y t + X t * y'))) t :=
    (hY.const_mul theta42).add (hS.const_mul (1 - theta42))
  have eS := hasDerivAt_ent hS hv.s0 hv.s1
  have eR := hasDerivAt_ent hR hv.r0 hv.r1
  have eX := hasDerivAt_ent hX hv.x0 hv.x1
  have eY := hasDerivAt_ent hY hv.y0 hv.y1
  have h := ((eS.sub ((hY.const_sub 1).mul eX)).sub ((hX.const_sub 1).mul eY)).const_mul lam42
    |>.add (eR.const_mul (1 - lam42))
  convert h using 1
  · funext u
    simp only [Fs, Pi.sub_apply, Pi.mul_apply, Pi.add_apply]
  · unfold Fx Fy
    ring

end UCFormal.FC
