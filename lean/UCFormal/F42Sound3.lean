module

public import UCFormal.F42Sound2
public import UCFormal.F42Bdry

@[expose] public section

/-!
# Soundness of `F42Comp` (part 3: one box via two mean value theorems, the recursion `chk`,
and the reduction of `F42Nonneg` to the kernel checks of the level-5 subtrees)
-/

open Real

namespace UCFormal.FC

lemma iabs_eq (a : ℤ) : iabs a = |a| := by
  unfold iabs; split_ifs with h
  · exact (abs_of_nonneg h).symm
  · exact (abs_of_neg (not_le.mp h)).symm

lemma abs_le_amax {X : I} {v : ℝ} (h : Mem X v) : |v| * O ≤ ((amax X : ℤ) : ℝ) := by
  obtain ⟨h1, h2⟩ := h
  have hO := O_pos
  have e : |v| * O = |v * O| := by rw [abs_mul, abs_of_pos hO]
  rw [e]
  simp only [amax, imax_eq, iabs_eq]
  push_cast
  rw [abs_le]
  constructor
  · have : -|((X.1 : ℤ) : ℝ)| ≤ ((X.1 : ℤ) : ℝ) := neg_abs_le _
    have : |((X.1 : ℤ) : ℝ)| ≤ max |((X.1 : ℤ) : ℝ)| |((X.2 : ℤ) : ℝ)| := le_max_left _ _
    linarith
  · have : ((X.2 : ℤ) : ℝ) ≤ |((X.2 : ℤ) : ℝ)| := le_abs_self _
    have : |((X.2 : ℤ) : ℝ)| ≤ max |((X.1 : ℤ) : ℝ)| |((X.2 : ℤ) : ℝ)| := le_max_right _ _
    linarith

lemma abs_dev {lo hi m : ℤ} {u : ℝ} (h1 : (lo : ℝ) ≤ u * O) (h2 : u * O ≤ hi) :
    |u - (m : ℝ) / O| * O ≤ ((imax (m - lo) (hi - m) : ℤ) : ℝ) := by
  have hO := O_pos
  have e : |u - (m : ℝ) / O| * O = |u * O - m| := by
    rw [← abs_of_pos hO, ← abs_mul, abs_of_pos hO, sub_mul, div_mul_cancel₀ _ hO.ne']
  rw [e, imax_eq]; push_cast
  rw [abs_le]; constructor
  · have := le_max_left ((m : ℝ) - lo) ((hi : ℝ) - m); linarith
  · have := le_max_right ((m : ℝ) - lo) ((hi : ℝ) - m); linarith

/-- one box: `boxOk` certifies `Fs > 0` on `[x0,x1] × [d0,d1]` (coordinates `x`, `d = y − x`) -/
theorem boxOk_sound {x0 x1 d0 d1 : ℤ} (h : boxOk x0 x1 d0 d1 = true) {x d : ℝ}
    (hx0 : (x0 : ℝ) ≤ x * O) (hx1 : x * O ≤ x1) (hd0 : (d0 : ℝ) ≤ d * O) (hd1 : d * O ≤ d1) :
    0 < Fs x (x + d) := by
  have hO := O_pos
  have hO' := hO.ne'
  simp only [boxOk, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hx, hd⟩, hv⟩, hvm⟩, hfin⟩ := h
  set mx := (x0 + x1) / 2 with hmx
  set md := (d0 + d1) / 2 with hmd
  have mx0 : x0 ≤ mx := by omega
  have mx1 : mx ≤ x1 := by omega
  have md0 : d0 ≤ md := by omega
  have md1 : md ≤ d1 := by omega
  set g := gradI (x0, x1) (x0 + d0, x1 + d1) with hg
  -- points of the box
  have memX : ∀ u : ℝ, (x0 : ℝ) ≤ u * O → u * O ≤ x1 → Mem (x0, x1) u := fun u a b => ⟨a, b⟩
  have memY : ∀ u v : ℝ, (x0 : ℝ) ≤ u * O → u * O ≤ x1 → (d0 : ℝ) ≤ v * O → v * O ≤ d1 →
      Mem (x0 + d0, x1 + d1) (u + v) := by
    intro u v a b c e
    simp only [Mem]; push_cast; constructor <;> linarith
  have gb : ∀ u v : ℝ, (x0 : ℝ) ≤ u * O → u * O ≤ x1 → (d0 : ℝ) ≤ v * O → v * O ≤ d1 →
      Valid u (u + v) ∧ |Fx u (u + v) + Fy u (u + v)| ≤ ((amax g.1 : ℤ) : ℝ) / O ∧
        |Fy u (u + v)| ≤ ((amax g.2 : ℤ) : ℝ) / O := by
    intro u v a b c e
    have mX := memX u a b
    have mY := memY u v a b c e
    obtain ⟨g1, g2⟩ := gradI_sound hv mX mY
    refine ⟨valid_of hv mX mY, ?_, ?_⟩
    · rw [le_div_iff₀ hO]; exact abs_le_amax g1
    · rw [le_div_iff₀ hO]; exact abs_le_amax g2
  -- interval of `x`, of `d`
  have toIcc : ∀ {lo hi : ℤ} {u : ℝ}, u ∈ Set.Icc ((lo : ℝ) / O) ((hi : ℝ) / O) →
      (lo : ℝ) ≤ u * O ∧ u * O ≤ hi := by
    intro lo hi u hu
    exact ⟨(div_le_iff₀ hO).1 hu.1, (le_div_iff₀ hO).1 hu.2⟩
  have ofIcc : ∀ {lo hi : ℤ} {u : ℝ}, (lo : ℝ) ≤ u * O → u * O ≤ hi →
      u ∈ Set.Icc ((lo : ℝ) / O) ((hi : ℝ) / O) := by
    intro lo hi u a b
    exact ⟨(div_le_iff₀ hO).2 a, (le_div_iff₀ hO).2 b⟩
  have mxO : ((mx : ℝ) / O) * O = mx := div_mul_cancel₀ _ hO'
  have mdO : ((md : ℝ) / O) * O = md := div_mul_cancel₀ _ hO'
  have mxa : (x0 : ℝ) ≤ ((mx : ℝ) / O) * O := by rw [mxO]; exact_mod_cast mx0
  have mxb : ((mx : ℝ) / O) * O ≤ x1 := by rw [mxO]; exact_mod_cast mx1
  have mda : (d0 : ℝ) ≤ ((md : ℝ) / O) * O := by rw [mdO]; exact_mod_cast md0
  have mdb : ((md : ℝ) / O) * O ≤ d1 := by rw [mdO]; exact_mod_cast md1
  -- MVT in `x` (with `d` fixed)
  have mvt1 : |Fs x (x + d) - Fs ((mx : ℝ) / O) ((mx : ℝ) / O + d)|
      ≤ ((amax g.1 : ℤ) : ℝ) / O * |x - (mx : ℝ) / O| := by
    have := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (f := fun u => Fs u (u + d)) (f' := fun u => Fx u (u + d) + Fy u (u + d))
      (s := Set.Icc ((x0 : ℝ) / O) ((x1 : ℝ) / O)) (C := ((amax g.1 : ℤ) : ℝ) / O)
      (fun u hu => by
        obtain ⟨a, b⟩ := toIcc hu
        have hvd := (gb u d a b hd0 hd1).1
        have h := hasDerivAt_Fs (X := fun u => u) (Y := fun u => u + d) (hasDerivAt_id u)
          ((hasDerivAt_id u).add_const d) hvd
        simp only [mul_one] at h
        exact h.hasDerivWithinAt)
      (fun u hu => by
        obtain ⟨a, b⟩ := toIcc hu
        exact (gb u d a b hd0 hd1).2.1)
      (convex_Icc _ _) (ofIcc mxa mxb) (ofIcc hx0 hx1)
    simpa only [Real.norm_eq_abs] using this
  -- MVT in `d` (with `x = mx` fixed)
  have mvt2 : |Fs ((mx : ℝ) / O) ((mx : ℝ) / O + d) - Fs ((mx : ℝ) / O) ((mx : ℝ) / O + (md : ℝ) / O)|
      ≤ ((amax g.2 : ℤ) : ℝ) / O * |d - (md : ℝ) / O| := by
    have := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (f := fun v => Fs ((mx : ℝ) / O) ((mx : ℝ) / O + v)) (f' := fun v => Fy ((mx : ℝ) / O) ((mx : ℝ) / O + v))
      (s := Set.Icc ((d0 : ℝ) / O) ((d1 : ℝ) / O)) (C := ((amax g.2 : ℤ) : ℝ) / O)
      (fun v hv' => by
        obtain ⟨a, b⟩ := toIcc hv'
        have hvd := (gb _ v mxa mxb a b).1
        have h := hasDerivAt_Fs (X := fun _ => (mx : ℝ) / O) (Y := fun v => (mx : ℝ) / O + v)
          (hasDerivAt_const v _) ((hasDerivAt_id v).const_add _) hvd
        simp only [mul_zero, mul_one, zero_add] at h
        exact h.hasDerivWithinAt)
      (fun v hv' => by
        obtain ⟨a, b⟩ := toIcc hv'
        exact (gb _ v mxa mxb a b).2.2)
      (convex_Icc _ _) (ofIcc mda mdb) (ofIcc hd0 hd1)
    simpa only [Real.norm_eq_abs] using this
  -- the centre value
  have hmid : Mem (FsI (mx, mx) (mx + md, mx + md)) (Fs ((mx : ℝ) / O) ((mx : ℝ) / O + (md : ℝ) / O)) := by
    apply FsI_sound hvm
    · simp only [Mem]; rw [mxO]; exact ⟨le_refl _, le_refl _⟩
    · simp only [Mem]; rw [add_mul, mxO, mdO]; push_cast; exact ⟨le_refl _, le_refl _⟩
  -- deviations
  have dx := abs_dev (m := mx) hx0 hx1
  have dd := abs_dev (m := md) hd0 hd1
  have a1 : (0 : ℝ) ≤ ((amax g.1 : ℤ) : ℝ) := (mul_nonneg (abs_nonneg _) hO.le).trans
    (abs_le_amax (gradI_sound hv (memX x hx0 hx1) (memY x d hx0 hx1 hd0 hd1)).1)
  have a2 : (0 : ℝ) ≤ ((amax g.2 : ℤ) : ℝ) := (mul_nonneg (abs_nonneg _) hO.le).trans
    (abs_le_amax (gradI_sound hv (memX x hx0 hx1) (memY x d hx0 hx1 hd0 hd1)).2)
  have t1 : ((amax g.1 : ℤ) : ℝ) / O * |x - (mx : ℝ) / O| * (O * O)
      ≤ ((amax g.1 : ℤ) : ℝ) * ((imax (mx - x0) (x1 - mx) : ℤ) : ℝ) := by
    have : ((amax g.1 : ℤ) : ℝ) / O * |x - (mx : ℝ) / O| * (O * O)
        = ((amax g.1 : ℤ) : ℝ) * (|x - (mx : ℝ) / O| * O) := by field_simp
    rw [this]; exact mul_le_mul_of_nonneg_left dx a1
  have t2 : ((amax g.2 : ℤ) : ℝ) / O * |d - (md : ℝ) / O| * (O * O)
      ≤ ((amax g.2 : ℤ) : ℝ) * ((imax (md - d0) (d1 - md) : ℤ) : ℝ) := by
    have : ((amax g.2 : ℤ) : ℝ) / O * |d - (md : ℝ) / O| * (O * O)
        = ((amax g.2 : ℤ) : ℝ) * (|d - (md : ℝ) / O| * O) := by field_simp
    rw [this]; exact mul_le_mul_of_nonneg_left dd a2
  have fin : ((amax g.1 : ℤ) : ℝ) * ((imax (mx - x0) (x1 - mx) : ℤ) : ℝ)
      + ((amax g.2 : ℤ) : ℝ) * ((imax (md - d0) (d1 - md) : ℤ) : ℝ)
      < (((FsI (mx, mx) (mx + md, mx + md)).1 : ℤ) : ℝ) * O := by
    rw [← one_cast]; exact_mod_cast hfin
  have c1 := (abs_le.1 mvt1).1
  have c2 := (abs_le.1 mvt2).1
  have c3 := mul_le_mul_of_nonneg_right hmid.1 hO.le
  have hOO : 0 < O * O := mul_pos hO hO
  have s1 : Fs ((mx : ℝ) / O) ((mx : ℝ) / O + (md : ℝ) / O)
      - ((amax g.1 : ℤ) : ℝ) / O * |x - (mx : ℝ) / O| - ((amax g.2 : ℤ) : ℝ) / O * |d - (md : ℝ) / O|
      ≤ Fs x (x + d) := by linarith
  have s2 := mul_le_mul_of_nonneg_right s1 hOO.le
  have key : 0 < Fs x (x + d) * (O * O) := by linarith
  by_contra hc
  push Not at hc
  nlinarith

/-! ## the recursion -/

def bx0 (L i : ℕ) : ℤ := aF + WF * (i : ℤ) / pw L
def bx1 (L i : ℕ) : ℤ := aF + WF * ((i : ℤ) + 1) / pw L
def bd0 (L j : ℕ) : ℤ := WF * (j : ℤ) / pw L
def bd1 (L j : ℕ) : ℤ := WF * ((j : ℤ) + 1) / pw L

/-- `Fs ≥ 0` on the part of box `(L,i,j)` below the line `x + d = b` -/
def Pbox (L i j : ℕ) : Prop :=
  ∀ x d : ℝ, ((bx0 L i : ℤ) : ℝ) ≤ x * O → x * O ≤ bx1 L i →
    ((bd0 L j : ℤ) : ℝ) ≤ d * O → d * O ≤ bd1 L j → (x + d) * O ≤ ((bF : ℤ) : ℝ) → 0 ≤ Fs x (x + d)

lemma pw_pos (L : ℕ) : 0 < pw L := by unfold pw; rw [Nat.pow_eq]; positivity

lemma pw_succ (L : ℕ) : pw (L + 1) = 2 * pw L := by unfold pw; rw [Nat.pow_eq, Nat.pow_eq]; push_cast; ring

lemma half_eq (a : ℤ) (L : ℕ) : (2 * a) / pw (L + 1) = a / pw L := by
  rw [pw_succ]; exact Int.mul_ediv_mul_of_pos _ _ (by norm_num)

lemma bx0_two (L i : ℕ) : bx0 (L + 1) (2 * i) = bx0 L i := by
  unfold bx0; push_cast; rw [show WF * (2 * (i : ℤ)) = 2 * (WF * i) by ring, half_eq]

lemma bx1_two (L i : ℕ) : bx1 (L + 1) (2 * i + 1) = bx1 L i := by
  unfold bx1; push_cast; rw [show WF * (2 * (i : ℤ) + 1 + 1) = 2 * (WF * ((i : ℤ) + 1)) by ring, half_eq]

lemma bx_mid (L i : ℕ) : bx1 (L + 1) (2 * i) = bx0 (L + 1) (2 * i + 1) := by
  unfold bx0 bx1; push_cast; rfl

lemma bd0_two (L j : ℕ) : bd0 (L + 1) (2 * j) = bd0 L j := by
  unfold bd0; push_cast; rw [show WF * (2 * (j : ℤ)) = 2 * (WF * j) by ring, half_eq]

lemma bd1_two (L j : ℕ) : bd1 (L + 1) (2 * j + 1) = bd1 L j := by
  unfold bd1; push_cast; rw [show WF * (2 * (j : ℤ) + 1 + 1) = 2 * (WF * ((j : ℤ) + 1)) by ring, half_eq]

lemma bd_mid (L j : ℕ) : bd1 (L + 1) (2 * j) = bd0 (L + 1) (2 * j + 1) := by
  unfold bd0 bd1; push_cast; rfl

lemma Pbox_split {L i j : ℕ} (h1 : Pbox (L + 1) (2 * i) (2 * j)) (h2 : Pbox (L + 1) (2 * i) (2 * j + 1))
    (h3 : Pbox (L + 1) (2 * i + 1) (2 * j)) (h4 : Pbox (L + 1) (2 * i + 1) (2 * j + 1)) : Pbox L i j := by
  intro x d a b c e f
  rcases le_or_gt (x * O) (bx1 (L + 1) (2 * i) : ℝ) with hx | hx <;>
  rcases le_or_gt (d * O) (bd1 (L + 1) (2 * j) : ℝ) with hd | hd
  · exact h1 x d (by rw [bx0_two]; exact a) hx (by rw [bd0_two]; exact c) hd f
  · exact h2 x d (by rw [bx0_two]; exact a) hx (by rw [← bd_mid]; exact hd.le) (by rw [bd1_two]; exact e) f
  · exact h3 x d (by rw [← bx_mid]; exact hx.le) (by rw [bx1_two]; exact b) (by rw [bd0_two]; exact c) hd f
  · exact h4 x d (by rw [← bx_mid]; exact hx.le) (by rw [bx1_two]; exact b) (by rw [← bd_mid]; exact hd.le)
      (by rw [bd1_two]; exact e) f

theorem chk_sound : ∀ f L i j : ℕ, chk L i j f = true → Pbox L i j := by
  intro f
  induction f with
  | zero =>
    intro L i j h
    rw [chk] at h
    try dsimp only at h
    split_ifs at h with hout hok
    · intro x d a b c e g
      exfalso
      have : ((bF : ℤ) : ℝ) < ((bx0 L i + bd0 L j : ℤ) : ℝ) := by exact_mod_cast hout
      push_cast at this; nlinarith
    · intro x d a b c e g
      exact (boxOk_sound hok a b c e).le
  | succ f ih =>
    intro L i j h
    rw [chk] at h
    try dsimp only at h
    split_ifs at h with hout hok
    · intro x d a b c e g
      exfalso
      have : ((bF : ℤ) : ℝ) < ((bx0 L i + bd0 L j : ℤ) : ℝ) := by exact_mod_cast hout
      push_cast at this; nlinarith
    · intro x d a b c e g
      exact (boxOk_sound hok a b c e).le
    · simp only [Bool.and_eq_true] at h
      obtain ⟨⟨⟨c1, c2⟩, c3⟩, c4⟩ := h
      exact Pbox_split (ih _ _ _ c1) (ih _ _ _ c2) (ih _ _ _ c3) (ih _ _ _ c4)

lemma Pbox_congr {L i j L' i' j' : ℕ} (h : Pbox L i j) (e1 : L = L') (e2 : i = i') (e3 : j = j') :
    Pbox L' i' j' := by subst e1 e2 e3; exact h

lemma Pbox_lift : ∀ n L i j : ℕ,
    (∀ a b : ℕ, a < 2 ^ n → b < 2 ^ n → Pbox (L + n) (2 ^ n * i + a) (2 ^ n * j + b)) → Pbox L i j := by
  intro n
  induction n with
  | zero =>
    intro L i j h
    exact Pbox_congr (h 0 0 (by norm_num) (by norm_num)) (by simp) (by simp) (by simp)
  | succ n ih =>
    intro L i j h
    have hp : 0 < 2 ^ n := by positivity
    have child : ∀ e f : ℕ, e < 2 → f < 2 → Pbox (L + 1) (2 * i + e) (2 * j + f) := by
      intro e f he hf
      apply ih (L + 1) (2 * i + e) (2 * j + f)
      intro a b ha hb
      have ha' : 2 ^ n * e + a < 2 ^ (n + 1) := by
        rw [pow_succ]; interval_cases e <;> omega
      have hb' : 2 ^ n * f + b < 2 ^ (n + 1) := by
        rw [pow_succ]; interval_cases f <;> omega
      exact Pbox_congr (h _ _ ha' hb') (by omega) (by rw [pow_succ]; ring) (by rw [pow_succ]; ring)
    exact Pbox_split (child 0 0 (by norm_num) (by norm_num)) (child 0 1 (by norm_num) (by norm_num))
      (child 1 0 (by norm_num) (by norm_num)) (child 1 1 (by norm_num) (by norm_num))

/-- the kernel checks of the 1024 level-5 subtrees give the whole interior box -/
theorem Pbox_of_level5 (h : ∀ t : ℕ, t < 1024 → chk 5 (t / 32) (t % 32) 26 = true) : Pbox 0 0 0 := by
  apply Pbox_lift 5 0 0 0
  intro a b ha hb
  norm_num at ha hb
  have := chk_sound _ _ _ _ (h (32 * a + b) (by omega))
  rw [show (32 * a + b) / 32 = a by omega, show (32 * a + b) % 32 = b by omega] at this
  exact Pbox_congr this (by norm_num) (by norm_num) (by norm_num)

/-! ## from the box to `F42Nonneg` -/

theorem F42_interior (hP : Pbox 0 0 0) {x y : ℝ} (hxy : x ≤ y) (hx : 1 / 10000 ≤ x)
    (hy : y ≤ 1 - 1 / 10000) : 0 ≤ F42 x y := by
  have hO := O_pos
  have e0 : bx0 0 0 = aF := by simp [bx0, pw]
  have e1 : bx1 0 0 = bF := by simp [bx1, pw, WF]
  have e2 : bd0 0 0 = 0 := by simp [bd0, pw]
  have e3 : bd1 0 0 = WF := by simp [bd1, pw]
  have haF : ((aF : ℤ) : ℝ) ≤ O / 10000 := by unfold aF O; norm_num
  have hbF : ((bF : ℤ) : ℝ) = O - aF := by unfold bF; push_cast; rw [one_cast]
  have hWF : ((WF : ℤ) : ℝ) = O - 2 * aF := by unfold WF; push_cast; rw [hbF]; ring
  have := hP x (y - x) (by rw [e0]; nlinarith) (by rw [e1, hbF]; nlinarith)
    (by rw [e2]; push_cast; nlinarith) (by rw [e3, hWF]; nlinarith) (by rw [hbF]; nlinarith)
  rw [show x + (y - x) = y by ring] at this
  exact UCFormal.nonneg_of_L_mul (by rw [Fs_eq_F42 hxy]; exact this)

theorem F42Nonneg_of_Pbox (hP : Pbox 0 0 0) : F42Nonneg := by
  intro x y hx0 hx1 hy0 hy1
  have main : ∀ x y : ℝ, 0 ≤ x → y ≤ 1 → x ≤ y → 0 ≤ F42 x y := by
    intro x y hx hy hxy
    by_cases hz : x ≤ 1 / 10000 ∨ 1 - 1 / 10000 ≤ y
    · exact UCFormal.F42_bdry x y hx hxy hy hz
    · push Not at hz
      exact F42_interior hP hxy hz.1.le hz.2.le
  rcases le_total x y with hxy | hxy
  · exact main x y hx0 hy1 hxy
  · rw [UCFormal.F42_symm]; exact main y x hy0 hx1 hxy

end UCFormal.FC
