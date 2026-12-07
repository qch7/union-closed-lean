module

public import UCFormal.PcSound6

@[expose] public section

/-!
# Soundness of `PcComp` (part 7: the recursion `chk` and a whole cell pair)
-/

open Finset Real Set UCFormal.FC

namespace UCFormal.PCC

/-! ## children -/

lemma Dn_succ (L : ℕ) : Dn (L + 1) = 2 * Dn L := by unfold Dn; ring

lemma xl_two (T : Task) (L a : ℕ) : xl T (L + 1) (2 * a) = xl T L a := by
  unfold xl; rw [Dn_succ]; have := Dn_pos L; push_cast; field_simp; ring
lemma xh_two (T : Task) (L a : ℕ) : xh T (L + 1) (2 * a + 1) = xh T L a := by
  unfold xh; rw [Dn_succ]; have := Dn_pos L; push_cast; field_simp; ring
lemma x_mid (T : Task) (L a : ℕ) : xh T (L + 1) (2 * a) = xl T (L + 1) (2 * a + 1) := by
  unfold xh xl; push_cast; ring
lemma yl_two (T : Task) (L b : ℕ) : yl T (L + 1) (2 * b) = yl T L b := by
  unfold yl; rw [Dn_succ]; have := Dn_pos L; push_cast; field_simp; ring
lemma yh_two (T : Task) (L b : ℕ) : yh T (L + 1) (2 * b + 1) = yh T L b := by
  unfold yh; rw [Dn_succ]; have := Dn_pos L; push_cast; field_simp; ring
lemma y_mid (T : Task) (L b : ℕ) : yh T (L + 1) (2 * b) = yl T (L + 1) (2 * b + 1) := by
  unfold yh yl; push_cast; ring
lemma dl_two (T : Task) (L b : ℕ) : dl T (L + 1) (2 * b) = dl T L b := by
  unfold dl; rw [Dn_succ]; have := Dn_pos L; push_cast; field_simp
lemma dh_two (T : Task) (L b : ℕ) : dh T (L + 1) (2 * b + 1) = dh T L b := by
  unfold dh; rw [Dn_succ]; have := Dn_pos L; push_cast; field_simp; ring
lemma d_mid (T : Task) (L b : ℕ) : dh T (L + 1) (2 * b) = dl T (L + 1) (2 * b + 1) := by
  unfold dh dl; push_cast; ring

/-! ## the box predicate -/

/-- every point of box `(L, a, b)` (in the triangle `y ≤ g_{i+1}` for a diagonal task) is certified -/
def PB (T : Task) (RT : RTask) (L a b : ℕ) : Prop :=
  if T.diag then
    ∀ x y : ℝ, xl T L a ≤ x → x ≤ xh T L a → dl T L b ≤ y - x → y - x ≤ dh T L b →
      y ≤ (T.pi1 : ℝ) / 1000000 → 0 ≤ Gr RT x y
  else
    ∀ x y : ℝ, xl T L a ≤ x → x ≤ xh T L a → yl T L b ≤ y → y ≤ yh T L b → 0 ≤ Gr RT x y

lemma PB_of_box {T : Task} {RT : RTask} (hT : TMem T RT) {L a b : ℕ} (h : boxOk T L a b = true) :
    PB T RT L a b := by
  unfold PB boxOk at *
  cases hd : T.diag <;> simp only [hd, Bool.false_eq_true, ite_false, ite_true] at h ⊢
  · intro x y h1 h2 h3 h4; exact boxO_sound hT h h1 h2 h3 h4
  · intro x y h1 h2 h3 h4 _; exact boxD_sound hT h h1 h2 h3 h4

lemma PB_of_skip {T : Task} {RT : RTask} {L a b : ℕ}
    (h : (T.diag && decide (Nat.mul T.pi1 (Nat.pow 2 L) < Nat.mul T.pi (Nat.pow 2 L) + (T.pi1 - T.pi) * (a + b)))
      = true) : PB T RT L a b := by
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨hd, hlt⟩ := h
  unfold PB; simp only [hd, ite_true]
  intro x y h1 _ h3 _ h5
  exfalso
  rw [Nat.mul_eq, Nat.mul_eq, Nat.pow_eq] at hlt
  have hr : (T.pi1 : ℝ) * 2 ^ L < (T.pi : ℝ) * 2 ^ L + Wx T * (a + b) := by
    unfold Wx; exact_mod_cast hlt
  have hD := Dn_pos L
  have e : xl T L a + dl T L b = ((T.pi : ℝ) * 2 ^ L + Wx T * (a + b)) / (1000000 * 2 ^ L) := by
    unfold xl dl Dn; field_simp; ring
  have : (T.pi1 : ℝ) / 1000000 < xl T L a + dl T L b := by
    rw [e, div_lt_div_iff₀ (by norm_num) (by positivity)]; nlinarith [pow_pos (two_pos (α := ℝ)) L]
  linarith

lemma PB_split {T : Task} {RT : RTask} {L a b : ℕ} (h1 : PB T RT (L + 1) (2 * a) (2 * b))
    (h2 : PB T RT (L + 1) (2 * a) (2 * b + 1)) (h3 : PB T RT (L + 1) (2 * a + 1) (2 * b))
    (h4 : PB T RT (L + 1) (2 * a + 1) (2 * b + 1)) : PB T RT L a b := by
  unfold PB at *
  cases hd : T.diag <;> simp only [hd, Bool.false_eq_true, ite_false, ite_true] at h1 h2 h3 h4 ⊢
  · intro x y a0 a1 b0 b1
    rcases le_or_gt x (xh T (L + 1) (2 * a)) with hx | hx <;>
    rcases le_or_gt y (yh T (L + 1) (2 * b)) with hy | hy
    · exact h1 x y (by rw [xl_two]; exact a0) hx (by rw [yl_two]; exact b0) hy
    · exact h2 x y (by rw [xl_two]; exact a0) hx (by rw [← y_mid]; exact hy.le) (by rw [yh_two]; exact b1)
    · exact h3 x y (by rw [← x_mid]; exact hx.le) (by rw [xh_two]; exact a1) (by rw [yl_two]; exact b0) hy
    · exact h4 x y (by rw [← x_mid]; exact hx.le) (by rw [xh_two]; exact a1) (by rw [← y_mid]; exact hy.le)
        (by rw [yh_two]; exact b1)
  · intro x y a0 a1 b0 b1 c
    rcases le_or_gt x (xh T (L + 1) (2 * a)) with hx | hx <;>
    rcases le_or_gt (y - x) (dh T (L + 1) (2 * b)) with hy | hy
    · exact h1 x y (by rw [xl_two]; exact a0) hx (by rw [dl_two]; exact b0) hy c
    · exact h2 x y (by rw [xl_two]; exact a0) hx (by rw [← d_mid]; exact hy.le) (by rw [dh_two]; exact b1) c
    · exact h3 x y (by rw [← x_mid]; exact hx.le) (by rw [xh_two]; exact a1) (by rw [dl_two]; exact b0) hy c
    · exact h4 x y (by rw [← x_mid]; exact hx.le) (by rw [xh_two]; exact a1) (by rw [← d_mid]; exact hy.le)
        (by rw [dh_two]; exact b1) c

theorem chk_sound {T : Task} {RT : RTask} (hT : TMem T RT) :
    ∀ f L a b : ℕ, chk T L a b f = true → PB T RT L a b := by
  intro f
  induction f with
  | zero =>
    intro L a b h
    rw [chk] at h
    split_ifs at h with hout hok
    · exact PB_of_skip hout
    · exact PB_of_box hT hok
  | succ f ih =>
    intro L a b h
    rw [chk] at h
    split_ifs at h with hout hok
    · exact PB_of_skip hout
    · exact PB_of_box hT hok
    · simp only [Bool.and_eq_true] at h
      obtain ⟨⟨⟨c1, c2⟩, c3⟩, c4⟩ := h
      exact PB_split (ih _ _ _ c1) (ih _ _ _ c2) (ih _ _ _ c3) (ih _ _ _ c4)

/-! ## a whole cell pair -/

lemma xl00 (T : Task) : xl T 0 0 = (T.pi : ℝ) / 1000000 := by
  unfold xl Dn; field_simp; ring
lemma xh00 (T : Task) (h : T.pi ≤ T.pi1) : xh T 0 0 = (T.pi1 : ℝ) / 1000000 := by
  unfold xh Dn Wx; rw [Nat.cast_sub h]; field_simp; ring

/-- off-diagonal task: `G ≥ 0` on `[g_i, g_{i+1}] × [g_j, g_{j+1}]` -/
theorem cellO_sound {T : Task} {RT : RTask} (hT : TMem T RT) (hd : T.diag = false)
    (hpi : T.pi ≤ T.pi1) (hpj : T.pj ≤ T.pj1) {f : ℕ} (h : chk T 0 0 0 f = true) {x y : ℝ}
    (hx0 : (T.pi : ℝ) / 1000000 ≤ x) (hx1 : x ≤ (T.pi1 : ℝ) / 1000000)
    (hy0 : (T.pj : ℝ) / 1000000 ≤ y) (hy1 : y ≤ (T.pj1 : ℝ) / 1000000) : 0 ≤ Gr RT x y := by
  have P := chk_sound hT f 0 0 0 h
  unfold PB at P; simp only [hd, Bool.false_eq_true, ite_false] at P
  have e1 : yl T 0 0 = (T.pj : ℝ) / 1000000 := by unfold yl Dn; field_simp; ring
  have e2 : yh T 0 0 = (T.pj1 : ℝ) / 1000000 := by
    unfold yh Dn Wy; rw [Nat.cast_sub hpj]; field_simp; ring
  exact P x y (by rw [xl00]; exact hx0) (by rw [xh00 T hpi]; exact hx1) (by rw [e1]; exact hy0)
    (by rw [e2]; exact hy1)

/-- diagonal task: `G ≥ 0` on the triangle `g_i ≤ x ≤ y ≤ g_{i+1}` -/
theorem cellD_sound {T : Task} {RT : RTask} (hT : TMem T RT) (hd : T.diag = true)
    (hpi : T.pi ≤ T.pi1) {f : ℕ} (h : chk T 0 0 0 f = true) {x y : ℝ}
    (hx0 : (T.pi : ℝ) / 1000000 ≤ x) (hxy : x ≤ y) (hy1 : y ≤ (T.pi1 : ℝ) / 1000000) : 0 ≤ Gr RT x y := by
  have P := chk_sound hT f 0 0 0 h
  unfold PB at P; simp only [hd, ite_true] at P
  have e1 : dl T 0 0 = 0 := by unfold dl; simp
  have e2 : dh T 0 0 = ((T.pi1 : ℝ) - T.pi) / 1000000 := by
    unfold dh Dn Wx; rw [Nat.cast_sub hpi]; field_simp; ring
  exact P x y (by rw [xl00]; exact hx0) (by rw [xh00 T hpi]; linarith) (by rw [e1]; linarith)
    (by rw [e2]; rw [sub_div]; linarith) hy1

end UCFormal.PCC
