import UCFormal.Thm48

theorem indep_thm48' :
    ∀ (n : ℕ) (F : Finset (Finset (Fin n))),
      (∀ A ∈ F, ∀ B ∈ F, A ∪ B ∈ F) → 2 ≤ F.card →
      ∃ i : Fin n, (0.38318 : ℝ) ≤ ((F.filter (fun A => i ∈ A)).card : ℝ) / F.card := by
  intro n F h1 h2
  obtain ⟨i, hi⟩ := UCFormal.thm48 n F h1 h2
  refine ⟨i, ?_⟩
  have e : (383180000 / 1000000000 : ℝ) = 0.38318 := by norm_num
  rw [← e]; exact hi

#print axioms indep_thm48'
