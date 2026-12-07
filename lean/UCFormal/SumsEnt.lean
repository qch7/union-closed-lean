module

public import Mathlib
public import UCFormal.ChainLift
public import UCFormal.OrdAvg

@[expose] public section

/-!
# Lemma L3.2 (`sumA`, `sumB`) for the real entropy   (Blueprint 3.2)

For every ordering `jo` of the greedy universe `T`: extend it to an ordering `j'` of all coordinates (tail steps have
`H ≤ δ` by submodularity and the stopping rule), apply the single-step bounds `EE_B2`/`EE_B14` on the head and
`EE_B3` on the tail, and the root inequality `Σ EE ≤ 0`.  Averaging over all orderings (`avg_le_of_orderings`)
and Jensen for `max(·-H_c,0)` give `sumA`, `sumB`.   No `sorry`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

lemma avgPair_max_ge {ι : Type*} [DecidableEq ι] (T' : Finset ι) (Δ : Finset ι → ι → ℝ) (Hc : ℝ) {k : ℕ}
    (hk : k < T'.card) :
    max (avgPair T' Δ k - Hc) 0 ≤ avgPair T' (fun S e => max (Δ S e - Hc) 0) k := by
  apply max_le
  · have := avgPair_mono T' (g := fun S e => Δ S e - Hc) (g' := fun S e => max (Δ S e - Hc) 0)
      (fun S e => le_max_left _ _) hk
    rwa [avgPair_sub_const T' Δ Hc hk] at this
  · have := avgPair_mono T' (g := fun _ _ => (0 : ℝ)) (g' := fun S e => max (Δ S e - Hc) 0)
      (fun S e => le_max_right _ _) hk
    rwa [avgPair_const T' 0 hk] at this

section orderings

variable {F : Finset (Finset (Fin n))}

lemma sum_HH (hF : F.Nonempty) {j : ℕ → Fin n} (hj : Set.InjOn j (Finset.range n : Set ℕ)) {m : ℕ}
    (hm : m ≤ n) : ∑ k ∈ Finset.range m, HH F j k = jointEnt F (T j m) := by
  have h1 : ∑ k ∈ Finset.range m, HH F j k
      = ∑ k ∈ Finset.range m, (jointEnt F (T j (k + 1)) - jointEnt F (T j k)) :=
    Finset.sum_congr rfl (fun k hk => HH_eq hF hj (by have := Finset.mem_range.mp hk; omega))
  have h2 : ∑ k ∈ Finset.range m, (jointEnt F (T j (k + 1)) - jointEnt F (T j k))
      = jointEnt F (T j m) - jointEnt F (T j 0) :=
    Finset.sum_range_sub (fun k => jointEnt F (T j k)) m
  rw [h1, h2, T_zero, (submod_jointEnt hF).empty]; ring

/-- per-ordering bound: head `EE` sum plus `g_t` times the tail entropy is `≤ 0` -/
theorem per_order (hF : F.Nonempty) (hU : UnionClosed F) (hlim : ∀ i, freq F i ≤ 19159 / 50000)
    {jg : ℕ → Fin n} {N : ℕ} (hstop : GreedyStop F jg N par.δ) (hCgt : CertGt)
    {jo : ℕ → Fin n} (hinj : Set.InjOn jo (Finset.range N : Set ℕ)) (hT : T jo N = T jg N) (hNn : N ≤ n) :
    ∃ j' : ℕ → Fin n, Set.InjOn j' (Finset.range n : Set ℕ) ∧ (∀ k < N, j' k = jo k) ∧
      ∑ k ∈ Finset.range N, EE F j' k + par.gt * (jointEnt F Finset.univ - jointEnt F (T jg N)) ≤ 0 := by
  obtain ⟨j', hag, hi, hTu⟩ := extend_to (Finset.univ : Finset (Fin n)) (n - N) N jo hinj
    (Finset.subset_univ _) (by simp; omega)
  have hj' : Set.InjOn j' (Finset.range n : Set ℕ) := by simpa using hi
  have hTn : T j' n = Finset.univ := by simpa using hTu
  have hTN : T j' N = T jg N := (T_congr (fun i hi => hag i hi)).trans hT
  refine ⟨j', hj', hag, ?_⟩
  have hsum := sum_EE_nonpos hF hU hj'
  have hsub := submod_jointEnt hF
  have htail : ∀ k ∈ Finset.Ico N n, par.gt * HH F j' k ≤ EE F j' k := by
    intro k hk
    have hk' := Finset.mem_Ico.mp hk
    have hkn : k < n := hk'.2
    have hek := j_not_mem_T hj' hkn
    have hP : T jg N ⊆ T j' k := by
      have := T_mono j' hk'.1; rwa [hTN] at this
    have hHH : HH F j' k ≤ 3 / 10 := by
      rw [HH_eq hF hj' hkn, T_succ]
      have h1 := hsub.submod (j' k) hP
      have h2 := hstop (j' k) (fun hm => hek (hP hm))
      have : par.δ = 3 / 10 := rfl
      linarith
    exact EE_B3 hF hj' hkn.le (hlim _) hCgt hHH
  have hs1 := Finset.sum_range_add_sum_Ico (fun k => EE F j' k) hNn
  have hs2 := Finset.sum_range_add_sum_Ico (fun k => HH F j' k) hNn
  rw [sum_HH hF hj' le_rfl, sum_HH hF hj' hNn, hTn, hTN] at hs2
  have hs3' : ∑ k ∈ Finset.Ico N n, HH F j' k = jointEnt F Finset.univ - jointEnt F (T jg N) := by
    linarith
  have hs3 : par.gt * (jointEnt F Finset.univ - jointEnt F (T jg N))
      = ∑ k ∈ Finset.Ico N n, par.gt * HH F j' k := by
    rw [← Finset.mul_sum, hs3']
  have hs4 : ∑ k ∈ Finset.Ico N n, par.gt * HH F j' k ≤ ∑ k ∈ Finset.Ico N n, EE F j' k :=
    Finset.sum_le_sum htail
  linarith

end orderings

/-- Blueprint Lemma L3.2 (`sumA`, `sumB`). -/
theorem sums_entropy (hF42 : F42Nonneg) (hPt : PointwiseCerts) {F : Finset (Finset (Fin n))}
    (hF : F.Nonempty) (hU : UnionClosed F) (hlim : ∀ i, freq F i ≤ 19159 / 50000)
    {j : ℕ → Fin n} {N : ℕ} (hg : Greedy (jointEnt F) j N par.δ) (hstop : GreedyStop F j N par.δ)
    (hN : 1 ≤ N) :
    (-par.L * ((1 / (N : ℝ)) * ∑ i ∈ range N, condAvg (jointEnt F) (T j N) i)
        + par.cs * ((1 / (N : ℝ)) * ∑ i ∈ range N, qAvg F par.t0 (T j N) i)
        + par.gt * ((jointEnt F univ - jointEnt F (T j N)) / N) ≤ 0) ∧
    (-par.L * ((1 / (N : ℝ)) * ∑ i ∈ range N, condAvg (jointEnt F) (T j N) i)
        + par.chi * ((1 / (N : ℝ)) * ∑ i ∈ range N, max (condAvg (jointEnt F) (T j N) i - par.Hc) 0)
        + par.gt * ((jointEnt F univ - jointEnt F (T j N)) / N) ≤ 0) := by
  obtain ⟨hCl, hCcs, hCgt, hCchi⟩ := hPt
  have hcardT : (T j N).card = N := card_T hg.inj le_rfl
  have hNn : N ≤ n := by
    have := Finset.card_le_univ (T j N)
    simpa [hcardT] using this
  have : Nonempty (Fin n) := ⟨⟨0, by omega⟩⟩
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hD : ∀ jo : ℕ → Fin n, Set.InjOn jo (Finset.range N : Set ℕ) → T jo N = T j N →
      ∃ j' : ℕ → Fin n, Set.InjOn j' (Finset.range n : Set ℕ) ∧ (∀ k < N, j' k = jo k) ∧
        ∑ k ∈ Finset.range N, EE F j' k
          + par.gt * (jointEnt F Finset.univ - jointEnt F (T j N)) ≤ 0 :=
    fun jo hi hT => per_order hF hU hlim hstop hCgt hi hT hNn
  -- the per-step identifications along an extended ordering
  have hstep : ∀ (jo j' : ℕ → Fin n), Set.InjOn j' (Finset.range n : Set ℕ) → (∀ k < N, j' k = jo k) →
      ∀ k < N, HH F j' k = jointEnt F (insert (jo k) (T jo k)) - jointEnt F (T jo k) ∧
        PP F j' k = qTerm F par.t0 (T jo k) (jo k) := by
    intro jo j' hj' hag k hkN
    have hkn : k < n := by omega
    have hTk : T j' k = T jo k := T_congr (fun i hi => hag i (by omega))
    have hjk : j' k = jo k := hag k hkN
    refine ⟨?_, ?_⟩
    · rw [HH_eq hF hj' hkn, T_succ, hjk, hTk]
    · rw [← hTk, ← hjk]
      unfold PP
      rw [qTerm_eq hF]
      exact Finset.sum_congr rfl (fun a _ => rfl)
  have hLn : par.L = 33083 / 50000000 := rfl
  have hCsn : par.cs = 94691 / 2000000 := rfl
  have hHcn : par.Hc = 21 / 25 := rfl
  constructor
  · -- sumA
    let gA : Finset (Fin n) → Fin n → ℝ := fun S e =>
      (-par.L) * (jointEnt F (insert e S) - jointEnt F S) + par.cs * qTerm F par.t0 S e
    have hA : ∑ k ∈ Finset.range N, avgPair (T j N) gA k
        ≤ -par.gt * (jointEnt F Finset.univ - jointEnt F (T j N)) := by
      apply avg_le_of_orderings N (T j N) gA _ hcardT
      intro jo hi hT
      obtain ⟨j', hj', hag, hEE⟩ := hD jo hi hT
      have hle : ∀ k ∈ Finset.range N, gA (T jo k) (jo k) ≤ EE F j' k := by
        intro k hk
        have hkN := Finset.mem_range.mp hk
        have hkn : k < n := by omega
        have hB2 := EE_B2 hF hj' hkn.le (hlim (j' k)) hCcs
        obtain ⟨h1, h2⟩ := hstep jo j' hj' hag k hkN
        rw [h1, h2] at hB2
        simp only [gA, hLn, hCsn]
        linarith
      have := Finset.sum_le_sum hle
      linarith
    have hAv : ∀ k, avgPair (T j N) gA k
        = -par.L * condAvg (jointEnt F) (T j N) k + par.cs * qAvg F par.t0 (T j N) k := by
      intro k
      show avgPair (T j N) (fun S e => (-par.L) * (jointEnt F (insert e S) - jointEnt F S)
        + par.cs * qTerm F par.t0 S e) k = _
      rw [avgPair_add, avgPair_smul, avgPair_smul]
      rfl
    simp only [hAv] at hA
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hA
    have : -par.L * ((1 / (N : ℝ)) * ∑ i ∈ range N, condAvg (jointEnt F) (T j N) i)
        + par.cs * ((1 / (N : ℝ)) * ∑ i ∈ range N, qAvg F par.t0 (T j N) i)
        + par.gt * ((jointEnt F univ - jointEnt F (T j N)) / N)
        = (1 / (N : ℝ)) * (-par.L * ∑ i ∈ range N, condAvg (jointEnt F) (T j N) i
          + par.cs * ∑ i ∈ range N, qAvg F par.t0 (T j N) i
          + par.gt * (jointEnt F univ - jointEnt F (T j N))) := by ring
    rw [this]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
  · -- sumB
    let gB : Finset (Fin n) → Fin n → ℝ := fun S e =>
      (-par.L) * (jointEnt F (insert e S) - jointEnt F S)
        + par.chi * max (jointEnt F (insert e S) - jointEnt F S - par.Hc) 0
    have hB : ∑ k ∈ Finset.range N, avgPair (T j N) gB k
        ≤ -par.gt * (jointEnt F Finset.univ - jointEnt F (T j N)) := by
      apply avg_le_of_orderings N (T j N) gB _ hcardT
      intro jo hi hT
      obtain ⟨j', hj', hag, hEE⟩ := hD jo hi hT
      have hle : ∀ k ∈ Finset.range N, gB (T jo k) (jo k) ≤ EE F j' k := by
        intro k hk
        have hkN := Finset.mem_range.mp hk
        have hkn : k < n := by omega
        have hB14 := EE_B14 hF hj' hkn.le (hlim (j' k)) hCl hCchi
        obtain ⟨h1, -⟩ := hstep jo j' hj' hag k hkN
        rw [h1] at hB14
        simp only [gB, hLn, hHcn]
        have hchi : par.chi = 36061 / 2000000 := rfl
        rw [hchi]
        linarith
      have := Finset.sum_le_sum hle
      linarith
    have hchi0 : 0 ≤ par.chi := by
      show (0 : ℝ) ≤ 36061 / 2000000
      norm_num
    have hBv : ∀ k ∈ Finset.range N,
        -par.L * condAvg (jointEnt F) (T j N) k
          + par.chi * max (condAvg (jointEnt F) (T j N) k - par.Hc) 0 ≤ avgPair (T j N) gB k := by
      intro k hk
      have hkN : k < (T j N).card := by rw [hcardT]; exact Finset.mem_range.mp hk
      have hj := avgPair_max_ge (T j N) (fun S e => jointEnt F (insert e S) - jointEnt F S) par.Hc hkN
      have e : avgPair (T j N) gB k
          = -par.L * condAvg (jointEnt F) (T j N) k
            + par.chi * avgPair (T j N) (fun S e => max (jointEnt F (insert e S) - jointEnt F S - par.Hc) 0) k := by
        show avgPair (T j N) (fun S e => (-par.L) * (jointEnt F (insert e S) - jointEnt F S)
          + par.chi * max (jointEnt F (insert e S) - jointEnt F S - par.Hc) 0) k = _
        rw [avgPair_add, avgPair_smul, avgPair_smul]
        rfl
      rw [e]
      have : max (condAvg (jointEnt F) (T j N) k - par.Hc) 0
          ≤ avgPair (T j N) (fun S e => max (jointEnt F (insert e S) - jointEnt F S - par.Hc) 0) k := hj
      nlinarith [mul_le_mul_of_nonneg_left this hchi0]
    have hsum := Finset.sum_le_sum hBv
    have hsum2 := hsum.trans hB
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hsum2
    have : -par.L * ((1 / (N : ℝ)) * ∑ i ∈ range N, condAvg (jointEnt F) (T j N) i)
        + par.chi * ((1 / (N : ℝ)) * ∑ i ∈ range N, max (condAvg (jointEnt F) (T j N) i - par.Hc) 0)
        + par.gt * ((jointEnt F univ - jointEnt F (T j N)) / N)
        = (1 / (N : ℝ)) * (-par.L * ∑ i ∈ range N, condAvg (jointEnt F) (T j N) i
          + par.chi * ∑ i ∈ range N, max (condAvg (jointEnt F) (T j N) i - par.Hc) 0
          + par.gt * (jointEnt F univ - jointEnt F (T j N))) := by ring
    rw [this]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)

end UCFormal
