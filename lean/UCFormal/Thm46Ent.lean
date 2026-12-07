module

public import Mathlib
public import UCFormal.Thm46
public import UCFormal.Chain
public import UCFormal.EntropySubmod

@[expose] public section

/-!
# Theorem 46 for the real Shannon entropy of a union-closed (indeed any) finite family

`thm46_entropy`:  for the greedy universe `T = {j_0,…,j_{N-1}}` of the set function `f = H(A_·)` with threshold
`δ`, and `h_i := condAvg f T i` (average conditional entropy of the `(i+1)`-st coordinate of a uniformly random
ordering of `T`),
    (1 - (1 - k/N)^(N/m)) · Σ_{i<m} h_i + (N-k) δ  ≤  H(A_T).
No `sorry`.
-/

open Finset

namespace UCFormal

variable {ι : Type*} [DecidableEq ι]

/-- `F_m = Σ_{i<m} h_i` -/
theorem avgSub_eq_sum (f : Finset ι → ℝ) (hf0 : f ∅ = 0) (T : Finset ι) :
    ∀ m, m ≤ T.card → avgSub f T m = ∑ i ∈ range m, condAvg f T i := by
  intro m
  induction m with
  | zero => intro _; simp [avgSub, hf0]
  | succ m ih =>
    intro hm
    rw [avgSub_succ f T (by omega), ih (by omega), Finset.sum_range_succ]

variable {n : ℕ}

theorem thm46_entropy {F : Finset (Finset (Fin n))} (hF : F.Nonempty) {j : ℕ → Fin n} {N : ℕ} {δ : ℝ}
    (hg : Greedy (jointEnt F) j N δ) {m k : ℕ} (hm : 1 ≤ m) (hmN : m ≤ N) (hk : k ≤ N) :
    (1 - (1 - (k : ℝ) / N) ^ ((N : ℝ) / m)) * ∑ i ∈ range m, condAvg (jointEnt F) (T j N) i
      + ((N : ℝ) - k) * δ ≤ jointEnt F (T j N) := by
  have h := thm46 (submod_jointEnt hF) hg hm hmN hk
  have hcard : (T j N).card = N := card_T hg.inj le_rfl
  rw [avgSub_eq_sum (jointEnt F) (submod_jointEnt hF).empty (T j N) m (by omega)] at h
  exact h

end UCFormal
