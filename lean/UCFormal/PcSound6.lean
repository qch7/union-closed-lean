module

public import UCFormal.PcSound5

@[expose] public section

/-!
# Soundness of `PcComp` (part 6: box geometry, the recursion `chk`, a whole cell pair)

Grid numerators are over `10^6`.  Box `(L, a, b)` of a task:
`x ∈ [xl, xh] = (p_i + W [a, a+1] / 2^L) / 10^6`, and `y ∈ [yl, yh]` (off-diagonal) or
`d = y − x ∈ [dl, dh] = W [b, b+1] / 2^L / 10^6` (diagonal).
-/

open Finset Real Set UCFormal.FC

namespace UCFormal.PCC

/-! ## rational enclosures -/

lemma mem_q2 {n1 n2 d : ℕ} (hd : 0 < d) {v : ℝ} (h1 : (n1 : ℝ) / d ≤ v) (h2 : v ≤ (n2 : ℝ) / d) :
    Mem (flq n1 d, ceq n2 d) v := by
  have hO := O_pos
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  constructor
  · simp only [flq, Int.ofNat_eq_natCast, Int.cast_natCast, Nat.mul_eq]
    have := floorN_le (n1 * oneN) d
    push_cast at this; rw [oneN_cast] at this
    calc _ ≤ (n1 : ℝ) * O / d := this
      _ = (n1 : ℝ) / d * O := by ring
      _ ≤ v * O := mul_le_mul_of_nonneg_right h1 hO.le
  · simp only [ceq, Int.ofNat_eq_natCast, Int.cast_natCast, Nat.mul_eq]
    have := cdivN_ge (n2 * oneN) d hd
    push_cast at this; rw [oneN_cast] at this
    calc v * O ≤ (n2 : ℝ) / d * O := mul_le_mul_of_nonneg_right h2 hO.le
      _ = (n2 : ℝ) * O / d := by ring
      _ ≤ _ := this

lemma mem_q {n d : ℕ} (hd : 0 < d) : Mem (flq n d, ceq n d) ((n : ℝ) / d) := mem_q2 hd le_rfl le_rfl

lemma ceq_ge {n d : ℕ} (hd : 0 < d) : (n : ℝ) / d * O ≤ (ceq n d : ℝ) := (mem_q (n := n) hd).2

/-! ## real box coordinates -/

noncomputable def Wx (T : Task) : ℝ := ((T.pi1 - T.pi : ℕ) : ℝ)
noncomputable def Wy (T : Task) : ℝ := ((T.pj1 - T.pj : ℕ) : ℝ)
noncomputable def Dn (L : ℕ) : ℝ := 1000000 * 2 ^ (L + 1)

noncomputable def xl (T : Task) (L a : ℕ) : ℝ := ((T.pi : ℝ) * 2 ^ (L + 1) + Wx T * (2 * a)) / Dn L
noncomputable def xh (T : Task) (L a : ℕ) : ℝ := ((T.pi : ℝ) * 2 ^ (L + 1) + Wx T * (2 * a + 2)) / Dn L
noncomputable def yl (T : Task) (L b : ℕ) : ℝ := ((T.pj : ℝ) * 2 ^ (L + 1) + Wy T * (2 * b)) / Dn L
noncomputable def yh (T : Task) (L b : ℕ) : ℝ := ((T.pj : ℝ) * 2 ^ (L + 1) + Wy T * (2 * b + 2)) / Dn L
noncomputable def dl (T : Task) (L b : ℕ) : ℝ := Wx T * (2 * b) / Dn L
noncomputable def dh (T : Task) (L b : ℕ) : ℝ := Wx T * (2 * b + 2) / Dn L

lemma Dn_pos (L : ℕ) : 0 < Dn L := by unfold Dn; positivity

lemma D_cast (L : ℕ) : ((Nat.mul 1000000 (Nat.pow 2 (L + 1)) : ℕ) : ℝ) = Dn L := by
  rw [Nat.mul_eq, Nat.pow_eq]; unfold Dn; push_cast; ring

lemma D_pos (L : ℕ) : 0 < Nat.mul 1000000 (Nat.pow 2 (L + 1)) := by
  rw [Nat.mul_eq, Nat.pow_eq]; positivity

lemma p_cast (p W k L : ℕ) : ((Nat.mul p (Nat.pow 2 (L + 1)) + W * k : ℕ) : ℝ) = (p : ℝ) * 2 ^ (L + 1) + W * k := by
  rw [Nat.mul_eq, Nat.pow_eq]; push_cast; ring

/-! ## one box -/

theorem boxO_sound {T : Task} {RT : RTask} (hT : TMem T RT) {L a b : ℕ} (h : boxO T L a b = true)
    {x y : ℝ} (hx0 : xl T L a ≤ x) (hx1 : x ≤ xh T L a) (hy0 : yl T L b ≤ y) (hy1 : y ≤ yh T L b) :
    0 ≤ Gr RT x y := by
  have hD := D_pos L
  have hDr := Dn_pos L
  simp only [boxO] at h
  set W := T.pi1 - T.pi
  set V := T.pj1 - T.pj
  have eD := D_cast L
  set mx : ℝ := ((T.pi : ℝ) * 2 ^ (L + 1) + (W : ℝ) * (2 * a + 1)) / Dn L
  set my : ℝ := ((T.pj : ℝ) * 2 ^ (L + 1) + (V : ℝ) * (2 * b + 1)) / Dn L
  set ru : ℝ := (W : ℝ) / Dn L
  set rv : ℝ := (V : ℝ) / Dn L
  have qx : ∀ k : ℕ, ((Nat.mul T.pi (Nat.pow 2 (L + 1)) + W * k : ℕ) : ℝ) / (Nat.mul 1000000 (Nat.pow 2 (L + 1)) : ℕ)
      = ((T.pi : ℝ) * 2 ^ (L + 1) + W * k) / Dn L := fun k => by rw [p_cast, eD]
  have qy : ∀ k : ℕ, ((Nat.mul T.pj (Nat.pow 2 (L + 1)) + V * k : ℕ) : ℝ) / (Nat.mul 1000000 (Nat.pow 2 (L + 1)) : ℕ)
      = ((T.pj : ℝ) * 2 ^ (L + 1) + V * k) / Dn L := fun k => by rw [p_cast, eD]
  have hXm := mem_q (n := Nat.mul T.pi (Nat.pow 2 (L + 1)) + W * (2 * a + 1)) hD
  have hYm := mem_q (n := Nat.mul T.pj (Nat.pow 2 (L + 1)) + V * (2 * b + 1)) hD
  rw [qx] at hXm; rw [qy] at hYm
  have hRU := ceq_ge (n := W) hD
  have hRV := ceq_ge (n := V) hD
  rw [eD] at hRU hRV
  have key := boxTest_sound hT h (mx := mx) (my := my) (ru := ru) (rv := rv)
    (by push_cast at hXm ⊢; exact hXm) (by push_cast at hYm ⊢; exact hYm) hRU hRV
    (fun α β hα hβ => by
      rw [abs_le] at hα hβ
      constructor
      · apply mem_q2 hD
        · rw [qx]; push_cast; simp only [mx, ru] at hα ⊢
          rw [div_le_iff₀ hDr]; field_simp at hα ⊢; nlinarith [hα.1]
        · rw [qx]; push_cast; simp only [mx, ru] at hα ⊢
          rw [le_div_iff₀ hDr]; field_simp at hα ⊢; nlinarith [hα.2]
      · apply mem_q2 hD
        · rw [qy]; push_cast; simp only [my, rv] at hβ ⊢
          rw [div_le_iff₀ hDr]; field_simp at hβ ⊢; nlinarith [hβ.1]
        · rw [qy]; push_cast; simp only [my, rv] at hβ ⊢
          rw [le_div_iff₀ hDr]; field_simp at hβ ⊢; nlinarith [hβ.2])
    (α := x - mx) (β := y - my)
    (by
      rw [abs_le]; simp only [xl, xh, Wx, mx, ru] at hx0 hx1 ⊢
      constructor
      · rw [le_sub_iff_add_le]; field_simp at hx0 ⊢; nlinarith
      · rw [sub_le_iff_le_add]; field_simp at hx1 ⊢; nlinarith)
    (by
      rw [abs_le]; simp only [yl, yh, Wy, my, rv] at hy0 hy1 ⊢
      constructor
      · rw [le_sub_iff_add_le]; field_simp at hy0 ⊢; nlinarith
      · rw [sub_le_iff_le_add]; field_simp at hy1 ⊢; nlinarith)
  push_cast at key
  simpa using key

theorem boxD_sound {T : Task} {RT : RTask} (hT : TMem T RT) {L a b : ℕ} (h : boxD T L a b = true)
    {x y : ℝ} (hx0 : xl T L a ≤ x) (hx1 : x ≤ xh T L a) (hd0 : dl T L b ≤ y - x) (hd1 : y - x ≤ dh T L b) :
    0 ≤ Gr RT x y := by
  have hD := D_pos L
  have hDr := Dn_pos L
  simp only [boxD] at h
  set W := T.pi1 - T.pi
  have eD := D_cast L
  set mx : ℝ := ((T.pi : ℝ) * 2 ^ (L + 1) + (W : ℝ) * (2 * a + 1)) / Dn L
  set my : ℝ := ((T.pi : ℝ) * 2 ^ (L + 1) + (W : ℝ) * (2 * a + 2 * b + 2)) / Dn L
  set ru : ℝ := (W : ℝ) / Dn L
  have qx : ∀ k : ℕ, ((Nat.mul T.pi (Nat.pow 2 (L + 1)) + W * k : ℕ) : ℝ) / (Nat.mul 1000000 (Nat.pow 2 (L + 1)) : ℕ)
      = ((T.pi : ℝ) * 2 ^ (L + 1) + W * k) / Dn L := fun k => by rw [p_cast, eD]
  have hXm := mem_q (n := Nat.mul T.pi (Nat.pow 2 (L + 1)) + W * (2 * a + 1)) hD
  have hYm := mem_q (n := Nat.mul T.pi (Nat.pow 2 (L + 1)) + W * (2 * a + 2 * b + 2)) hD
  rw [qx] at hXm hYm
  have hRU := ceq_ge (n := W) hD
  rw [eD] at hRU
  have key := boxTest_sound hT h (mx := mx) (my := my) (ru := ru) (rv := ru)
    (by push_cast at hXm ⊢; exact hXm) (by push_cast at hYm ⊢; exact hYm) hRU hRU
    (fun α β hα hβ => by
      rw [abs_le] at hα hβ
      constructor
      · apply mem_q2 hD
        · rw [qx]; push_cast; simp only [mx, ru] at hα ⊢
          rw [div_le_iff₀ hDr]; field_simp at hα ⊢; nlinarith [hα.1]
        · rw [qx]; push_cast; simp only [mx, ru] at hα ⊢
          rw [le_div_iff₀ hDr]; field_simp at hα ⊢; nlinarith [hα.2]
      · apply mem_q2 hD
        · rw [qx]; push_cast; simp only [my, ru] at hα hβ ⊢
          rw [div_le_iff₀ hDr]; field_simp at hα hβ ⊢; nlinarith [hα.1, hβ.1]
        · rw [qx]; push_cast; simp only [my, ru] at hα hβ ⊢
          rw [le_div_iff₀ hDr]; field_simp at hα hβ ⊢; nlinarith [hα.2, hβ.2])
    (α := x - mx) (β := y - x - (my - mx))
    (by
      rw [abs_le]; simp only [xl, xh, Wx, mx, ru] at hx0 hx1 ⊢
      constructor
      · rw [le_sub_iff_add_le]; field_simp at hx0 ⊢; nlinarith
      · rw [sub_le_iff_le_add]; field_simp at hx1 ⊢; nlinarith)
    (by
      rw [abs_le]; simp only [dl, dh, Wx, mx, my, ru] at hd0 hd1 ⊢
      constructor
      · field_simp at hd0 ⊢; nlinarith
      · field_simp at hd1 ⊢; nlinarith)
  push_cast at key
  have e1 : mx + (x - mx) * 1 + (y - x - (my - mx)) * 0 = x := by ring
  have e2 : my + (x - mx) * 1 + (y - x - (my - mx)) * 1 = y := by ring
  rw [e1, e2] at key
  exact key

end UCFormal.PCC
