module

public import Mathlib
public import UCFormal.Statements
public import UCFormal.DualProof
public import UCFormal.Params
public import UCFormal.Numerics
public import UCFormal.Assembly2

@[expose] public section

/-!
# The conditional theorem  `thm48_of_numerics`  (Blueprint section 5)

PROVED in Lean (no `sorry` in this file): weak duality (`infeasible_of_cert`), the reduction
`noFeasible_of_dual`, and `thm48_of_numerics` itself, *given* the hypotheses below.  All of them are
discharged in Lean elsewhere; the unconditional theorem is `UCFormal.thm48` in `Thm48.lean`.
  * `DualCerts`        -- dual certificates for all N >= 1; proved as `dualCerts_all` in `DualFinal.lean`,
  * `F42Nonneg`        -- proved as `FC.F42Nonneg_proof` in `F42Final.lean` (kernel checks `F42Run_*`),
  * `PointwiseCerts`   -- proved as `pointwiseCerts_proof` in `Thm48.lean` (kernel checks `PcRun_*`, `PbAll`).
`exists_feasible` (below) is assembled in `Assembly.lean` / `Assembly2.lean` from six explicit sub-lemmas
(`exists_greedy`, `condAvg_antitone`, `condAvg_le_Hmax`, `thm47_entropy`, `sums_entropy`,
`greedy_empty_false`), all proved.
-/

open Finset

namespace UCFormal

/-- A valid finite dual certificate for every `N ≥ 1` (Blueprint 4.3 and 4.4).  Proved as `dualCerts_all` in
`DualFinal.lean`: `N ≤ 1299` by kernel-checked reflective certificates, `N ≥ 1300` by the analytic family. -/
def DualCerts : Prop := ∀ N : ℕ, 1 ≤ N → ∃ C : Cert par N, C.Valid

/-- `exists_feasible` is assembled in `Assembly.lean` / `Assembly2.lean` from six explicit sub-lemmas
(`exists_greedy`, `condAvg_antitone`, `condAvg_le_Hmax`, `thm47_entropy`, `sums_entropy`, `greedy_empty_false`),
all proved. -/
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

/-- **Conditional Theorem 48.**  (Proved modulo the hypotheses `DualCerts`, `F42Nonneg`, `PointwiseCerts`,
all discharged elsewhere; see `UCFormal.thm48` in `Thm48.lean`.) -/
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
