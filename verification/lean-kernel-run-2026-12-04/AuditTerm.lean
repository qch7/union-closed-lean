import UCFormal.Thm48

/-- Restated from scratch, without UnionClosed / freq / Thm48Claim. -/
theorem indep_thm48 :
    ∀ (n : ℕ) (F : Finset (Finset (Fin n))),
      (∀ A ∈ F, ∀ B ∈ F, A ∪ B ∈ F) → 2 ≤ F.card →
      ∃ i : Fin n, (383180000 / 1000000000 : ℝ) ≤ ((F.filter (fun A => i ∈ A)).card : ℝ) / F.card :=
  UCFormal.thm48

example : (383180000 / 1000000000 : ℝ) = 0.38318 := by norm_num

#print axioms indep_thm48
#print axioms UCFormal.thm48
#print axioms UCFormal.thm48_of_arb
#print axioms UCFormal.thm48_of_pointwise
#print axioms UCFormal.FC.F42Nonneg_proof
#print axioms UCFormal.PCC.interior_all
#print axioms UCFormal.PCC.pointwise_of_interior
