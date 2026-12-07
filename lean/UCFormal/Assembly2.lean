module

public import Mathlib
public import UCFormal.Assembly
public import UCFormal.ChainLift
public import UCFormal.SumsEnt
public import UCFormal.Thm47

@[expose] public section

/-!
# Assembly of `exists_feasible` (Blueprint 3.1 - 3.4), part 2

Definitions and elementary facts are in `Assembly.lean`; here the sub-lemmas that need the coupling machinery
(`ChainLift`) and the final assembly.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

/-! ### sub-lemmas (explicit statements; all proved, here or in the files named below) -/

/-- Existence of a threshold-greedy universe (finite argmax recursion); proved in `GreedyExist.lean`.
(`0 < n` is needed so that a sequence `j : ℕ → Fin n` exists at all.) -/
theorem exists_greedy {F : Finset (Finset (Fin n))} (hn : 0 < n) (δ : ℝ) :
    ∃ (N : ℕ) (j : ℕ → Fin n), Greedy (jointEnt F) j N δ ∧ GreedyStop F j N δ := by
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  exact exists_greedy_generic (jointEnt F) δ

-- Blueprint L3.1(2) (`condAvg_antitone`) is proved in `CondAnti.lean`.

-- Blueprint L3.1(1) (`condAvg_le_Hmax`: `h_k ≤ h(p_lim) < H_max`) is proved in `SingleEnt.lean`
-- (with the numerical fact `h(19159/50000) < 480129/500000` proved in `HbBound.lean`).

-- Blueprint Theorem 47 (`thm47_entropy`) is proved in `Thm47.lean`;
-- Blueprint Lemma L3.2 (`sums_entropy`) is proved in `SumsEnt.lean`.

/-- Blueprint Lemma L4.2: the greedy universe cannot be empty (all single-coordinate entropies `≤ δ`
would give `0 ≥ g_t H(A) > 0`). -/
theorem greedy_empty_false (hF42 : F42Nonneg) (hPt : PointwiseCerts) {F : Finset (Finset (Fin n))}
    (hU : UnionClosed F) (hcard : 2 ≤ F.card) (hlim : ∀ i, freq F i ≤ 19159 / 50000)
    {j : ℕ → Fin n} (hg : Greedy (jointEnt F) j 0 par.δ) (hstop : GreedyStop F j 0 par.δ) : False := by
  have hF : F.Nonempty := Finset.card_pos.mp (by omega)
  have hn : 0 < n := by
    rcases Nat.eq_zero_or_pos n with h | h
    · subst h
      have := Finset.card_le_univ F
      simp at this
      omega
    · exact h
  obtain ⟨_, _, hCgt, _⟩ := hPt
  -- any ordering of the coordinates
  let j' : ℕ → Fin n := fun k => if h : k < n then ⟨k, h⟩ else ⟨0, hn⟩
  have hj' : Set.InjOn j' (Finset.range n : Set ℕ) := by
    intro a ha b hb hab
    simp only [Finset.coe_range, Set.mem_Iio] at ha hb
    simp only [j', dif_pos ha, dif_pos hb, Fin.mk.injEq] at hab
    exact hab
  have hsub := submod_jointEnt hF
  have hδ : par.δ = 3 / 10 := rfl
  have hsingle : ∀ x : Fin n, jointEnt F {x} ≤ 3 / 10 := by
    intro x
    have := hstop x (by simp [T_zero])
    rw [T_zero, Finset.insert_empty, hsub.empty, sub_zero] at this
    linarith
  have hHH : ∀ k < n, HH F j' k ≤ 3 / 10 := by
    intro k hk
    rw [HH_eq hF hj' hk, T_succ]
    have h := hsub.submod (j' k) (Finset.empty_subset (T j' k))
    rw [Finset.insert_empty, hsub.empty, sub_zero] at h
    linarith [hsingle (j' k)]
  have hB3 : ∀ k ∈ Finset.range n, par.gt * HH F j' k ≤ EE F j' k := fun k hk =>
    EE_B3 hF hj' (Finset.mem_range.mp hk).le (hlim _) hCgt (hHH k (Finset.mem_range.mp hk))
  have hsum := sum_EE_nonpos hF hU hj'
  have hH : ∑ k ∈ Finset.range n, HH F j' k = jointEnt F Finset.univ := by
    rw [← jointEnt_telescope hF hj']
    exact Finset.sum_congr rfl (fun k hk => HH_eq hF hj' (Finset.mem_range.mp hk))
  have h1 : par.gt * jointEnt F Finset.univ ≤ 0 := by
    calc par.gt * jointEnt F Finset.univ = ∑ k ∈ Finset.range n, par.gt * HH F j' k := by
          rw [← Finset.mul_sum, hH]
      _ ≤ ∑ k ∈ Finset.range n, EE F j' k := Finset.sum_le_sum hB3
      _ ≤ 0 := hsum
  have hpos : 0 < jointEnt F Finset.univ := by
    rw [jointEnt_univ hF]
    apply div_pos _ (Real.log_pos (by norm_num))
    apply Real.log_pos
    have : (1 : ℝ) < F.card := by exact_mod_cast (by omega : 1 < F.card)
    exact this
  have hgt : 0 < par.gt := by
    show (0 : ℝ) < 152303 / 10000000
    norm_num
  nlinarith [mul_pos hgt hpos]

/-! ### the assembly (proved modulo the sub-lemmas above) -/

theorem feasible_of_greedy (hF42 : F42Nonneg) (hPt : PointwiseCerts) {F : Finset (Finset (Fin n))}
    (hU : UnionClosed F) (hcard : 2 ≤ F.card) (hlim : ∀ i, freq F i ≤ 19159 / 50000)
    {j : ℕ → Fin n} {N : ℕ} (hg : Greedy (jointEnt F) j N par.δ) (hstop : GreedyStop F j N par.δ)
    (hN : 1 ≤ N) :
    ∃ (h q r : ℕ → ℝ) (B : ℝ), Feas par N h q r B := by
  have hF : F.Nonempty := Finset.card_pos.mp (by omega)
  have hsub := submod_jointEnt hF
  have hcard' : (T j N).card = N := card_T hg.inj le_rfl
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hsum := sum_condAvg hF (T j N)
  rw [hcard'] at hsum
  obtain ⟨hs1, hs2⟩ := sums_entropy hF42 hPt hF hU hlim hg hstop hN
  refine ⟨fun k => condAvg (jointEnt F) (T j N) k, fun k => qAvg F par.t0 (T j N) k,
    fun k => max (condAvg (jointEnt F) (T j N) k - par.Hc) 0,
    (jointEnt F univ - jointEnt F (T j N)) / N, ?_⟩
  refine ⟨hN, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k hk; exact condAvg_nonneg hsub (T j N) (by omega)
  · intro k hk; exact condAvg_le_Hmax hF hlim (T j N) (by omega)
  · intro k hk; exact qAvg_nonneg par.t0 (T j N) (by omega)
  · intro k hk; exact le_max_right _ _
  · exact div_nonneg (by linarith [hsub.mono (Finset.subset_univ (T j N))]) hNpos.le
  · intro k hk; exact condAvg_antitone hsub (T j N) (by omega)
  · -- delta
    have hg0 := gain_sum hg (k := 0) N (by omega)
    rw [zero_add, T_zero, hsub.empty, sub_zero] at hg0
    rw [hsum, one_div, ← div_eq_inv_mul, le_div_iff₀ hNpos]
    linarith
  · -- nwf (Theorem 46)
    intro m k hm1 hmN hk1 hkN
    have h46 := thm46_entropy hF hg hm1 hmN.le hkN.le
    rw [hsum]
    have hcN : cN N m k = 1 - (1 - (k : ℝ) / N) ^ ((N : ℝ) / m) := rfl
    rw [hcN]
    have e : (1 - (k : ℝ) / N) * par.δ = ((N : ℝ) - k) * par.δ / N := by field_simp
    rw [e, div_mul_eq_mul_div, ← add_div, div_le_iff₀ hNpos]
    have : (1 / (N : ℝ)) * jointEnt F (T j N) * N = jointEnt F (T j N) := by field_simp
    nlinarith [h46]
  · intro k hk; exact thm47_entropy hF42 hF hU (T j N) (by omega) |>.trans_eq' (by rw [hcard'])
  · intro k hk; linarith [le_max_left (condAvg (jointEnt F) (T j N) k - par.Hc) 0]
  · simpa using hs1
  · simpa using hs2

/-- **`exists_feasible`** assembled from the sub-lemmas. -/
theorem exists_feasible' (hF42 : F42Nonneg) (hPt : PointwiseCerts) {F : Finset (Finset (Fin n))}
    (hU : UnionClosed F) (hcard : 2 ≤ F.card) (hlim : ∀ i, freq F i ≤ 19159 / 50000) :
    ∃ (N : ℕ) (h q r : ℕ → ℝ) (B : ℝ), 1 ≤ N ∧ Feas par N h q r B := by
  have hF : F.Nonempty := Finset.card_pos.mp (by omega)
  have hn : 0 < n := by
    rcases Nat.eq_zero_or_pos n with h | h
    · subst h
      have := Finset.card_le_univ F
      simp at this
      omega
    · exact h
  obtain ⟨N, j, hg, hstop⟩ := exists_greedy hn par.δ
  by_cases hN : N = 0
  · subst hN
    exact (greedy_empty_false hF42 hPt hU hcard hlim hg hstop).elim
  · obtain ⟨h, q, r, B, hf⟩ := feasible_of_greedy hF42 hPt hU hcard hlim hg hstop (Nat.one_le_iff_ne_zero.mpr hN)
    exact ⟨N, h, q, r, B, Nat.one_le_iff_ne_zero.mpr hN, hf⟩

end UCFormal
