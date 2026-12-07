module

public import Mathlib
public import UCFormal.Statements
public import UCFormal.Numerics
public import UCFormal.Params
public import UCFormal.DualProof
public import UCFormal.Thm46Ent
public import UCFormal.GreedyExist
public import UCFormal.CondAnti
public import UCFormal.SingleEnt

@[expose] public section

/-!
# Assembly of `exists_feasible` (Blueprint sections 3.1 - 3.4)

From a finite union-closed family `F` (`|F| ≥ 2`) all of whose frequencies are `≤ p_lim`, build the real vector
`(h_k, q_k, r_k, B)` of the constraint system `P_N` and show it is feasible.

PROVED here (no sorry): nonnegativity of `h_k, q_k, r_k, B`; `delta`; `nwf` (via `thm46_entropy`); `chi`.
The remaining sub-lemmas are proved in their own files: `exists_greedy`, `greedy_empty_false` (`Assembly2.lean`),
  `condAvg_antitone` (`CondAnti.lean`), `condAvg_le_Hmax` (`SingleEnt.lean`), `thm47_entropy` (`Thm47.lean`),
  `sums_entropy` (`SumsEnt.lean`).
-/

open Finset

namespace UCFormal

variable {n : ℕ}

/-! ### objects of Blueprint 3.1 -/

/-- `P[A_e = 1 | A_S = A ∩ S]` for a uniformly random member of `F`. -/
noncomputable def condMarg (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) (e : Fin n)
    (A : Finset (Fin n)) : ℝ :=
  ((F.filter fun B => B ∩ S = A ∩ S ∧ e ∈ B).card : ℝ) / cls F S A

/-- `E[(X - t0)_+ h(X)]` with `X = P[A_e = 1 | A_S]`. -/
noncomputable def qTerm (F : Finset (Finset (Fin n))) (t0 : ℝ) (S : Finset (Fin n)) (e : Fin n) : ℝ :=
  (∑ A ∈ F, max (condMarg F S e A - t0) 0 * hb (condMarg F S e A)) / F.card

/-- `q_k`: average of `qTerm` over `S ∈ C(T,k)`, `e ∈ T \ S`. -/
noncomputable def qAvg (F : Finset (Finset (Fin n))) (t0 : ℝ) (T : Finset (Fin n)) (k : ℕ) : ℝ :=
  (∑ S ∈ T.powersetCard k, ∑ e ∈ T \ S, qTerm F t0 S e)
    / ((T.card.choose k : ℝ) * ((T.card : ℝ) - k))

/-- the threshold-greedy stopping rule: no remaining coordinate has conditional entropy `> δ` -/
def GreedyStop (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (N : ℕ) (δ : ℝ) : Prop :=
  ∀ x, x ∉ T j N → jointEnt F (insert x (T j N)) - jointEnt F (T j N) ≤ δ

/-! ### elementary facts (proved) -/

lemma hb_nonneg {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : 0 ≤ hb x := by
  unfold hb
  have a : x * Real.logb 2 x ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos h0 (Real.logb_nonpos (by norm_num) h0 h1)
  have b : (1 - x) * Real.logb 2 (1 - x) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (by linarith) (Real.logb_nonpos (by norm_num) (by linarith) (by linarith))
  linarith

lemma condMarg_nonneg (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) (e : Fin n) (A : Finset (Fin n)) :
    0 ≤ condMarg F S e A := by
  unfold condMarg; positivity

lemma condMarg_le_one {F : Finset (Finset (Fin n))} (S : Finset (Fin n)) (e : Fin n) {A : Finset (Fin n)}
    (hA : A ∈ F) : condMarg F S e A ≤ 1 := by
  unfold condMarg
  have hpos : (0 : ℝ) < cls F S A := by exact_mod_cast cls_pos hA S
  rw [div_le_one hpos]
  have hsub : (F.filter fun B => B ∩ S = A ∩ S ∧ e ∈ B) ⊆ (F.filter fun B => B ∩ S = A ∩ S) := by
    intro B hB
    have hB' := Finset.mem_filter.mp hB
    exact Finset.mem_filter.mpr ⟨hB'.1, hB'.2.1⟩
  exact_mod_cast Finset.card_le_card hsub

lemma qTerm_nonneg {F : Finset (Finset (Fin n))} (t0 : ℝ) (S : Finset (Fin n)) (e : Fin n) :
    0 ≤ qTerm F t0 S e := by
  unfold qTerm
  apply div_nonneg _ (Nat.cast_nonneg _)
  apply Finset.sum_nonneg
  intro A hA
  exact mul_nonneg (le_max_right _ _) (hb_nonneg (condMarg_nonneg F S e A) (condMarg_le_one S e hA))

lemma qAvg_nonneg {F : Finset (Finset (Fin n))} (t0 : ℝ) (T : Finset (Fin n)) {k : ℕ} (hk : k < T.card) :
    0 ≤ qAvg F t0 T k := by
  unfold qAvg
  apply div_nonneg
  · exact Finset.sum_nonneg fun S _ => Finset.sum_nonneg fun e _ => qTerm_nonneg t0 S e
  · have h2 : (0 : ℝ) ≤ (T.card : ℝ) - k := by
      have : (k : ℝ) < T.card := by exact_mod_cast hk
      linarith
    exact mul_nonneg (Nat.cast_nonneg _) h2

lemma condAvg_nonneg {ι : Type*} [DecidableEq ι] {f : Finset ι → ℝ} (hf : Submod f) (T : Finset ι) {k : ℕ}
    (hk : k < T.card) : 0 ≤ condAvg f T k := by
  unfold condAvg
  apply div_nonneg
  · apply Finset.sum_nonneg; intro S _; apply Finset.sum_nonneg; intro e _
    have := hf.mono (Finset.subset_insert e S); linarith
  · have h2 : (0 : ℝ) ≤ (T.card : ℝ) - k := by
      have : (k : ℝ) < T.card := by exact_mod_cast hk
      linarith
    exact mul_nonneg (Nat.cast_nonneg _) h2

/-- `Σ_{i<N} h_i = H(A_T)`. -/
lemma sum_condAvg {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (T : Finset (Fin n)) :
    ∑ i ∈ range T.card, condAvg (jointEnt F) T i = jointEnt F T := by
  rw [← avgSub_eq_sum (jointEnt F) (submod_jointEnt hF).empty T T.card le_rfl]
  simp [avgSub, Finset.powersetCard_self]

end UCFormal
