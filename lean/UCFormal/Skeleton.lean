import Mathlib
import UCFormal.Statements
import UCFormal.DualProof
import UCFormal.Params
import UCFormal.Numerics
import UCFormal.Assembly2

/-!
# The conditional theorem  `thm48_of_numerics`  (Blueprint section 5)

PROVED in Lean (no `sorry` in this file): weak duality (`infeasible_of_cert`), the reduction
`noFeasible_of_dual`, and `thm48_of_numerics` itself, *given*
  * `DualCerts`        -- dual certificates for all N >= 1 (checked by the kernel for several N, rest pending),
  * `F42Nonneg`, `PointwiseCerts` -- numerical facts verified OUTSIDE Lean with rigorous Arb ball arithmetic,
  * `exists_feasible`  -- assembled in `Assembly.lean` from six explicit sub-lemmas that are still `sorry`
    (`exists_greedy`, `condAvg_antitone`, `condAvg_le_Hmax`, `thm47_entropy`, `sums_entropy`,
    `greedy_empty_false`).
-/

open Finset

namespace UCFormal

/-- A valid finite dual certificate for every `N ≥ 1` (Blueprint 4.3 and 4.4).  `N = 1..8` are already checked in
Lean (`Inst.lean`); `N ≤ 1299` and `N ≥ 1300` remain. -/
def DualCerts : Prop := ∀ N : ℕ, 1 ≤ N → ∃ C : Cert par N, C.Valid

/-- `exists_feasible` is now ASSEMBLED in `Assembly.lean` from six explicit sub-lemmas
(`exists_greedy`, `condAvg_antitone`, `condAvg_le_Hmax`, `thm47_entropy`, `sums_entropy`, `greedy_empty_false`);
see that file for the statements still to be proved. -/
theorem exists_feasible (hF42 : F42Nonneg) (hPt : PointwiseCerts)
    {n : ℕ} (F : Finset (Finset (Fin n))) (hU : UnionClosed F) (hcard : 2 ≤ F.card)
    (hlim : ∀ i, freq F i ≤ 19159 / 50000) :
    ∃ (N : ℕ) (h q r : ℕ → ℝ) (B : ℝ), 1 ≤ N ∧ Feas par N h q r B :=
  exists_feasible' hF42 hPt hU hcard hlim

/-- Proved: dual certificates for all `N ≥ 1` make every `P_N` infeasible. -/
theorem noFeasible_of_dual (hD : DualCerts) {N : ℕ} (hN : 1 ≤ N) :
    ¬ ∃ (h q r : ℕ → ℝ) (B : ℝ), Feas par N h q r B := by
  rintro ⟨h, q, r, B, hf⟩
  obtain ⟨C, hC⟩ := hD N hN
  exact infeasible_of_cert C hC hf

/-- **Conditional Theorem 48.**  (Proved modulo `exists_feasible` and the three numerical hypotheses.) -/
theorem thm48_of_numerics (hD : DualCerts) (hF42 : F42Nonneg) (hPt : PointwiseCerts) :
    Thm48Claim := by
  intro n F hU hcard
  by_contra hne
  push_neg at hne
  have hlim : ∀ i, freq F i ≤ 19159 / 50000 := by
    intro i
    have := hne i
    norm_num at this ⊢
    linarith
  obtain ⟨N, h, q, r, B, hN, hf⟩ := exists_feasible hF42 hPt F hU hcard hlim
  exact noFeasible_of_dual hD hN ⟨h, q, r, B, hf⟩

end UCFormal
