module

public import UCFormal.PcReduce3

@[expose] public section

/-!
# Interior region: splitting the kernel checks, task indexing, and gluing the cell pairs

* `chk_of_children`: four successful children give a successful parent (so a large subtree can be checked
  as several small `decide +kernel` theorems; kernel memory grows with the number of boxes per theorem).
* Tasks are indexed by `t < 14792`: `t = ((nm·2 + (w−1))·43 + i)·43 + j`; `chkT t` is `true` for
  index tuples outside `1 ≤ i ≤ j` (no computation) and is the check of the task otherwise.
* `interior_of`: the checks of all `903` cell pairs give `0 ≤ Ge nm w x y` on `g_1 ≤ x ≤ y ≤ g_43`.
-/

open Finset Real UCFormal.FC UCFormal.PC

namespace UCFormal.PCC

theorem chk_of_children {T : Task} {L a b f : ℕ}
    (h1 : chk T (L + 1) (2 * a) (2 * b) f = true) (h2 : chk T (L + 1) (2 * a) (2 * b + 1) f = true)
    (h3 : chk T (L + 1) (2 * a + 1) (2 * b) f = true) (h4 : chk T (L + 1) (2 * a + 1) (2 * b + 1) f = true) :
    chk T L a b (f + 1) = true := by
  rw [chk]
  split_ifs
  · rfl
  · rfl
  · simp [h1, h2, h3, h4]

/-! ## task index -/

def decT (t : ℕ) : ℕ × ℕ × ℕ × ℕ := (t / 3698, t / 1849 % 2 + 1, t / 43 % 43, t % 43)

def chkT (t : ℕ) : Bool :=
  !(decide (1 ≤ (decT t).2.2.1 ∧ (decT t).2.2.1 ≤ (decT t).2.2.2)) ||
    chk (mkTask hgComp (decT t).1 (decT t).2.1 (decT t).2.2.1 (decT t).2.2.2) 0 0 0 40

def RT' (t : ℕ) : Prop := chkT t = true

lemma ofRange {s n : ℕ} (h : ((List.range n).all fun u => chkT (s + u)) = true) :
    ∀ u < n, RT' (s + u) := fun u hu => List.all_eq_true.mp h u (List.mem_range.mpr hu)

lemma ofSingle {t nm w i j : ℕ} (h : chk (mkTask hgComp nm w i j) 0 0 0 40 = true)
    (ht : t = nm * 3698 + (w - 1) * 1849 + i * 43 + j) (hw : w = 1 ∨ w = 2) (hi : i < 43) (hj : j < 43) :
    ∀ u < 1, RT' (t + u) := by
  intro u hu
  obtain rfl : u = 0 := by omega
  unfold RT' chkT decT
  rw [show (t + 0) / 3698 = nm by omega, show (t + 0) / 1849 % 2 + 1 = w by omega,
    show (t + 0) / 43 % 43 = i by omega, show (t + 0) % 43 = j by omega, h]
  simp

lemma join {s n1 s2 n2 m : ℕ} (h1 : ∀ u < n1, RT' (s + u)) (h2 : ∀ u < n2, RT' (s2 + u))
    (hs : s + n1 = s2) (hm : n1 + n2 = m) : ∀ u < m, RT' (s + u) := by
  intro u hu
  by_cases h : u < n1
  · exact h1 u h
  · have := h2 (u - n1) (by omega)
    rw [show s2 + (u - n1) = s + u by omega] at this
    exact this

theorem chk_of_all (hall : ∀ u < 14792, RT' (0 + u)) {nm w i j : ℕ} (hnm : nm < 4) (hw : w = 1 ∨ w = 2)
    (hi : 1 ≤ i) (hij : i ≤ j) (hj : j ≤ 42) : chk (mkTask hgComp nm w i j) 0 0 0 40 = true := by
  have h := hall (nm * 3698 + (w - 1) * 1849 + i * 43 + j) (by omega)
  unfold RT' chkT decT at h
  rw [Nat.zero_add, show (nm * 3698 + (w - 1) * 1849 + i * 43 + j) / 3698 = nm by omega,
    show (nm * 3698 + (w - 1) * 1849 + i * 43 + j) / 1849 % 2 + 1 = w by omega,
    show (nm * 3698 + (w - 1) * 1849 + i * 43 + j) / 43 % 43 = i by omega,
    show (nm * 3698 + (w - 1) * 1849 + i * 43 + j) % 43 = j by omega] at h
  simpa [hi, hij] using h

/-! ## gluing the cell pairs -/

/-- `min (cellOf z) 42`: a cell `1 ≤ c ≤ 42` containing `z ∈ [g_1, g_43]` -/
noncomputable def cell42 (z : ℝ) : ℕ := min (cellOf z) 42

lemma cell42_spec {z : ℝ} (h0 : g 1 ≤ z) (h1 : z ≤ g 43) :
    1 ≤ cell42 z ∧ cell42 z ≤ 42 ∧ g (cell42 z) ≤ z ∧ z ≤ g (cell42 z + 1) := by
  classical
  have g1 : 0 < g 1 := by norm_num [g, gList]
  have g43 : g 43 < 1 := by norm_num [g, gList]
  have hc1 : 1 ≤ cellOf z := by
    unfold cellOf; exact Nat.le_findGreatest (by norm_num) h0
  obtain ⟨s1, s2⟩ := cellOf_spec (x := z) (by linarith) (by linarith)
  unfold cell42
  rcases lt_or_eq_of_le (cellOf_le z) with hlt | heq
  · rw [min_eq_left (by omega)]
    exact ⟨hc1, by omega, s1, s2⟩
  · rw [heq] at s1
    rw [heq, min_eq_right (by norm_num)]
    exact ⟨by norm_num, le_rfl, (g_mono (by norm_num) (by norm_num)).trans s1, h1⟩

lemma cell42_mono {x y : ℝ} (hxy : x ≤ y) : cell42 x ≤ cell42 y := by
  classical
  unfold cell42 cellOf
  apply min_le_min_right
  exact Nat.findGreatest_mono_left (fun k hk => le_trans hk hxy) 43

theorem interior_of {nm w : ℕ}
    (hall : ∀ i j, 1 ≤ i → i ≤ j → j ≤ 42 → chk (mkTask hgComp nm w i j) 0 0 0 40 = true)
    {x y : ℝ} (hx : g 1 ≤ x) (hxy : x ≤ y) (hy : y ≤ g 43) : 0 ≤ Ge nm w x y := by
  obtain ⟨a1, a2, a3, a4⟩ := cell42_spec hx (hxy.trans hy)
  obtain ⟨b1, b2, b3, b4⟩ := cell42_spec (hx.trans hxy) hy
  exact task_sound a1 (cell42_mono hxy) b2 (hall _ _ a1 (cell42_mono hxy) b2) a3 a4 b3 b4 hxy

end UCFormal.PCC
