module

public import Mathlib
public import UCFormal.Skeleton
public import UCFormal.ReflectFast
public import UCFormal.DualAll
public import UCFormal.TailCert

@[expose] public section

/-!
# `DualCerts` for all `N ≤ 1299`, kernel-checked

`dualCerts_le`: for every `1 ≤ N ≤ 1299` the fast reflective checker accepts rational dual data
(`ok2_all`, each instance by `decide +kernel`), hence a valid real certificate exists (`ok2_sound`).
The tail `N ≥ 1300` (`DualCertsTail`) is `dualCertsTail_proof` (`TailCert.lean`), giving `dualCerts_all`.   No `sorry`.
-/

namespace UCFormal

theorem dualCerts_le : ∀ N : ℕ, 1 ≤ N → N ≤ 1299 → ∃ C : Cert par N, C.Valid := by
  intro N h1 h2
  obtain ⟨C, hC⟩ := ok2_all N h1 h2
  exact ⟨C.ofQ N, ok2_sound hC⟩

/-- the tail of `DualCerts`: the analytic family `N ≥ 1300` (Blueprint 4.3), proved in `TailCert.lean` -/
def DualCertsTail : Prop := ∀ N : ℕ, 1300 ≤ N → ∃ C : Cert par N, C.Valid

theorem dualCerts_of_tail (h : DualCertsTail) : DualCerts := by
  intro N hN
  by_cases hle : N ≤ 1299
  · exact dualCerts_le N hN hle
  · exact h N (by omega)

/-- **Theorem 48, conditional only on the tail `N ≥ 1300` of the dual certificates**, `F42Nonneg`, `PointwiseCerts`. -/
theorem thm48_of_tail (hT : DualCertsTail) (hF42 : F42Nonneg) (hPt : PointwiseCerts) : Thm48Claim :=
  thm48_of_numerics (dualCerts_of_tail hT) hF42 hPt

/-- **`DualCerts` holds for every `N ≥ 1`**: `N ≤ 1299` by kernel-checked reflective certificates,
`N ≥ 1300` by the analytic family (`TailCert.lean`). -/
theorem dualCerts_all : DualCerts := dualCerts_of_tail dualCertsTail_proof

/-- **Theorem 48, conditional only on the two Arb-verified numerical statements** `F42Nonneg` and `PointwiseCerts`. -/
theorem thm48_of_arb (hF42 : F42Nonneg) (hPt : PointwiseCerts) : Thm48Claim :=
  thm48_of_numerics dualCerts_all hF42 hPt

end UCFormal
