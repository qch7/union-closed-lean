module

public import Mathlib

@[expose] public section

/-!
# Advertised statement

Every union-closed family of at least two subsets of `Fin n` has an element that lies in at least a
`0.38318` fraction of its members.

This file is the trusted surface a reader should audit. The three definitions below are copied
verbatim from `UCFormal/Statements.lean`, and the proof of `UCFormal.thm48` is in `UCFormal/Thm48.lean`;
`Solution.lean` re-exports that proof, and Comparator checks that the definitions and the statement
of `UCFormal.thm48` are the same in both modules.

* `UnionClosed F`: `A ∪ B ∈ F` for all `A, B ∈ F`.
* `freq F i`: the fraction of members of `F` that contain `i` (as a real number; `0` if `F` is empty).
* `Thm48Claim`: for every `n` and every union-closed `F : Finset (Finset (Fin n))` with `2 ≤ F.card`,
  some `i` has `freq F i ≥ 383180000 / 1000000000 = 0.38318`.

The statement allows any `n`, any family of size at least `2`, and has no further hypotheses. The
bound `0.38318` is smaller than the true value of the constant (conjecturally `1/2`), so this is a
weaker statement than Frankl's union-closed sets conjecture, which is *not* formalized here.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

/-- A finite family of subsets of `Fin n` is union-closed. -/
def UnionClosed (F : Finset (Finset (Fin n))) : Prop :=
  ∀ A ∈ F, ∀ B ∈ F, A ∪ B ∈ F

/-- Frequency of the element `i` in the family `F`: the fraction of members containing `i`. -/
noncomputable def freq (F : Finset (Finset (Fin n))) (i : Fin n) : ℝ :=
  ((F.filter (fun A => i ∈ A)).card : ℝ) / F.card

/-- The headline claim: some element lies in at least a `0.38318` fraction of every union-closed
family of at least two sets (proved as `UCFormal.thm48` in `UCFormal/Thm48.lean`). -/
def Thm48Claim : Prop :=
  ∀ (n : ℕ) (F : Finset (Finset (Fin n))), UnionClosed F → 2 ≤ F.card →
    ∃ i : Fin n, (383180000 / 1000000000 : ℝ) ≤ freq F i

/-- Every union-closed family of at least two sets has an element in at least a `0.38318` fraction
of its members. -/
theorem thm48 : Thm48Claim := by
  sorry

end UCFormal
