module

public import UCFormal.F42Sound2
public import UCFormal.PcComp

@[expose] public section

/-!
# Soundness of `PcComp` (part 1: inverse, logarithms, the enclosures of `h, h', h''`, finite sums)
-/

open Finset Real UCFormal.FC

namespace UCFormal.PCC

/-! ## division -/

lemma ediv_le_div (a b : ℤ) (hb : 0 < b) : (((a / b : ℤ)) : ℝ) ≤ (a : ℝ) / b := by
  have hb' : (0 : ℝ) < b := by exact_mod_cast hb
  rw [le_div_iff₀ hb']
  have := Int.ediv_mul_le a hb.ne'
  exact_mod_cast this

lemma cdiv_ge_div (a b : ℤ) (hb : 0 < b) : (a : ℝ) / b ≤ ((cdiv a b : ℤ) : ℝ) := by
  unfold cdiv
  have h := ediv_le_div (-a) b hb
  push_cast at h ⊢
  have e : -(a : ℝ) / b = -((a : ℝ) / b) := by ring
  rw [e] at h
  linarith

lemma mem_zero : Mem zero 0 := by simp [Mem, zero]

lemma mem_ivec (k : ℤ) : Mem (ivec k) (k : ℝ) := by
  simp only [Mem, ivec]; push_cast; rw [one_cast]; exact ⟨le_refl _, le_refl _⟩

lemma mem_invPos {Y : I} {y : ℝ} (hy : Mem Y y) (hpos : 0 < Y.1) : Mem (invPos Y) (1 / y) := by
  have hO := O_pos
  obtain ⟨h1, h2⟩ := hy
  have a1 : (0 : ℝ) < (Y.1 : ℝ) := by exact_mod_cast hpos
  have a2 : (0 : ℝ) < (Y.2 : ℝ) := by linarith
  have hY2 : 0 < Y.2 := by exact_mod_cast a2
  have yO : 0 < y * O := by linarith
  have ypos : 0 < y := by
    by_contra h; push Not at h; nlinarith
  have e : 1 / y * O = O * O / (y * O) := by field_simp
  simp only [Mem, invPos]
  have c1 := ediv_le_div (one * one) Y.2 hY2
  have c2 := cdiv_ge_div (one * one) Y.1 hpos
  push_cast at c1 c2; rw [one_cast] at c1 c2
  rw [e]
  constructor
  · refine c1.trans ?_
    exact div_le_div_of_nonneg_left (by positivity) yO h2
  · refine le_trans ?_ c2
    exact div_le_div_of_nonneg_left (by positivity) a1 h1

lemma mem_invI {Y : I} {y : ℝ} (hy : Mem Y y) (hpos : 0 < Y.1) : Mem (invI Y) (1 / y) := by
  unfold invI; simp only [hpos, ite_true]; exact mem_invPos hy hpos

lemma mem_divI {X Y : I} {x y : ℝ} (hx : Mem X x) (hy : Mem Y y) (hpos : 0 < Y.1) :
    Mem (divI X Y) (x / y) :=
  (mem_mul hx (mem_invI hy hpos)).congr (by ring)

/-! ## constants -/

lemma mem_ln2I : Mem ln2I (Real.log 2) := by
  obtain ⟨a, b⟩ := l2_bounds
  exact ⟨by rw [mul_comm]; exact a, by rw [mul_comm]; exact b⟩

lemma ln2I_pos : 0 < ln2I.1 := by unfold ln2I l2lo; norm_num

noncomputable def thR : ℝ := 4 / 25

lemma mem_thP : Mem thP thR := by simp only [Mem, thP, thR, O]; norm_num
lemma mem_omtP : Mem omtP (1 - thR) := by simp only [Mem, omtP, thR, O]; norm_num

/-! ## `h`, `h'`, `h''` -/

/-- `h'(t)` in bits -/
noncomputable def hb1 (t : ℝ) : ℝ := (Real.log (1 - t) - Real.log t) / Real.log 2
/-- `h''(t)` in bits -/
noncomputable def hb2 (t : ℝ) : ℝ := -(1 / (Real.log 2 * (t * (1 - t))))

lemma posT_unit {T : I} {t : ℝ} (hv : posT T = true) (ht : Mem T t) : 0 < t ∧ t < 1 := by
  simp only [posT, Bool.and_eq_true] at hv
  exact inUnit_mem hv.1 ht

lemma hJ_sound {T : I} {t : ℝ} (hv : posT T = true) (ht : Mem T t) :
    Mem (hJ T).1 (hb t) ∧ Mem (hJ T).2.1 (hb1 t) ∧ Mem (hJ T).2.2 (hb2 t) := by
  simp only [posT, Bool.and_eq_true, decide_eq_true_eq] at hv
  obtain ⟨hu, hp⟩ := hv
  have e1 : lnI T = (lns T).1 := rfl
  have e2 : lnI (sub oneI T) = (lns T).2 := rfl
  have E := etaL_spec hu ht
  have Dd := detaL_spec hu ht
  have den : Mem (mul ln2I (mul T (sub oneI T))) (Real.log 2 * (t * (1 - t))) :=
    mem_mul mem_ln2I (mem_mul ht (mem_sub mem_oneI ht))
  refine ⟨?_, ?_, ?_⟩
  · simp only [hJ, e1, e2]
    exact (mem_divI E mem_ln2I ln2I_pos).congr (hb_eq_F t).symm
  · simp only [hJ, e1, e2]
    exact (mem_divI Dd mem_ln2I ln2I_pos).congr (by unfold deta hb1; rfl)
  · simp only [hJ]
    exact (mem_neg (mem_invI den hp)).congr (by unfold hb2; rfl)

/-! ## derivatives of `h` and `h'` -/

lemma hasDerivAt_hb {t : ℝ} (h0 : 0 < t) (h1 : t < 1) : HasDerivAt hb (hb1 t) t := by
  have h := (Real.hasDerivAt_binEntropy h0.ne' h1.ne).div_const (Real.log 2)
  have e : (fun x => binEntropy x / Real.log 2) = hb := by funext x; rw [hb_eq_F]
  rw [e] at h
  exact h

lemma hasDerivAt_hb1 {t : ℝ} (h0 : 0 < t) (h1 : t < 1) : HasDerivAt hb1 (hb2 t) t := by
  have a : HasDerivAt (fun x => Real.log (1 - x)) (-1 / (1 - t)) t := by
    have := ((hasDerivAt_id t).const_sub 1).log (by simp; linarith)
    simpa using this
  have b : HasDerivAt Real.log (1 / t) t := by
    have := Real.hasDerivAt_log h0.ne'; convert this using 1; simp
  have h := (a.sub b).div_const (Real.log 2)
  unfold hb1 hb2
  convert h using 1
  have l2 : Real.log 2 ≠ 0 := by positivity
  have t1 : 1 - t ≠ 0 := by linarith
  field_simp
  ring

/-! ## lists of intervals and finite sums -/

/-- the first six entries of `l` enclose `f` -/
def LMem (l : List I) (f : ℕ → ℝ) : Prop := ∀ k < 6, Mem (get l k) (f k)

lemma foldr_mem (F : ℕ → I) (f : ℕ → ℝ) :
    ∀ n (init : I) (c : ℝ), (∀ k < n, Mem (F k) (f k)) → Mem init c →
      Mem ((List.range n).foldr (fun k acc => add (F k) acc) init) (∑ k ∈ range n, f k + c) := by
  intro n
  induction n with
  | zero => intro init c _ h; simpa using h
  | succ n ih =>
    intro init c hF h
    rw [List.range_succ, List.foldr_append]
    simp only [List.foldr_cons, List.foldr_nil]
    have := ih (add (F n) init) (f n + c) (fun k hk => hF k (by omega)) (mem_add (hF n (by omega)) h)
    refine this.congr ?_
    rw [Finset.sum_range_succ]; ring

lemma sum6_mem {F : ℕ → I} {f : ℕ → ℝ} (h : ∀ k < 6, Mem (F k) (f k)) :
    Mem (sum6 F) (∑ k ∈ range 6, f k) :=
  (foldr_mem F f 6 zero 0 h mem_zero).congr (by ring)

lemma get_map (f : ℕ → I) {k : ℕ} (hk : k < 6) : get ((List.range 6).map f) k = f k := by
  unfold get
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hk]
  rfl

lemma amx_eq (X : I) : amx X = (amax X, amax X) := rfl

end UCFormal.PCC
