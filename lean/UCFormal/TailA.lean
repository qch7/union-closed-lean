module

public import UCFormal.TailDef

@[expose] public section

open Finset

namespace UCFormal
namespace Tail

noncomputable section

lemma A_fubini (g : ℕ → ℝ) (s : ℕ) :
    ∑ j ∈ range (s + 1), ∑ k ∈ range (j + 1), g k
      = ∑ k ∈ range (s + 1), ((s : ℝ) + 1 - k) * g k := by
  induction s with
  | zero => simp
  | succ s ih =>
    rw [Finset.sum_range_succ (fun j => ∑ k ∈ range (j + 1), g k) (s + 1), ih]
    have h1 : ∑ k ∈ range (s + 1 + 1), g k = ∑ k ∈ range (s + 1), g k + g (s + 1) :=
      sum_range_succ _ _
    have h2 : ∑ k ∈ range (s + 1 + 1), (((s + 1 : ℕ) : ℝ) + 1 - k) * g k
        = ∑ k ∈ range (s + 1), (((s + 1 : ℕ) : ℝ) + 1 - k) * g k
          + (((s + 1 : ℕ) : ℝ) + 1 - ((s + 1 : ℕ) : ℝ)) * g (s + 1) := sum_range_succ _ _
    rw [h1, h2]
    have h3 : ∑ k ∈ range (s + 1), (((s + 1 : ℕ) : ℝ) + 1 - k) * g k
        = ∑ k ∈ range (s + 1), (((s : ℝ) + 1 - k) * g k + g k) := by
      apply sum_congr rfl
      intro k _
      push_cast
      ring
    rw [h3, sum_add_distrib]
    ring

lemma A_x_le_log (a θ : ℝ) (ha : 0 < a) (hθ : θ < a) :
    θ * (1 / a) ≤ Real.log a - Real.log (a - θ) := by
  have h0 : 0 < a - θ := by linarith
  have h := Real.log_le_sub_one_of_pos (div_pos h0 ha)
  rw [Real.log_div h0.ne' ha.ne'] at h
  have e : (a - θ) / a - 1 = -(θ * (1 / a)) := by field_simp; ring
  linarith

lemma A_harmonic (N : ℕ) : ∀ n : ℕ, n + 1 ≤ N →
    ∑ k ∈ range n, 1 / ((N : ℝ) - k) ≤ Real.log N - Real.log ((N : ℝ) - n) := by
  intro n
  induction n with
  | zero => intro _; simp
  | succ n ih =>
    intro hn
    have h1 := ih (by omega)
    rw [sum_range_succ]
    have h2 : (2 : ℝ) ≤ (N : ℝ) - n := by
      have h : n + 2 ≤ N := by omega
      have h' : ((n : ℝ) + 2 ≤ N) := by exact_mod_cast h
      linarith
    have h3 := A_x_le_log ((N : ℝ) - n) 1 (by linarith) (by linarith)
    rw [one_mul] at h3
    have h4 : (N : ℝ) - n - 1 = (N : ℝ) - ((n + 1 : ℕ) : ℝ) := by push_cast; ring
    rw [h4] at h3
    linarith

lemma A_KA_facts (N : ℕ) (hN : 1300 ≤ N) :
    (KA N : ℝ) ≤ tA * N ∧ tA * N < KA N + 1 ∧ KA N + 2 ≤ N := by
  have h1 : 10000000 * KA N ≤ 4174739 * N := by unfold KA; omega
  have h2 : 4174739 * N < 10000000 * (KA N + 1) := by unfold KA; omega
  have h3 : KA N + 2 ≤ N := by unfold KA; omega
  have h1' : (10000000 : ℝ) * KA N ≤ 4174739 * N := by exact_mod_cast h1
  have h2' : (4174739 : ℝ) * N < 10000000 * (KA N + 1) := by exact_mod_cast h2
  refine ⟨?_, ?_, h3⟩
  · unfold tA; linarith
  · unfold tA; linarith

lemma A_sum_uAt_lt (N s : ℕ) (hs : s < KA N) (g : ℕ → ℝ) :
    ∑ k ∈ range (s + 1), uAt N k * g k = capA * ∑ k ∈ range (s + 1), g k := by
  rw [mul_sum]
  apply sum_congr rfl
  intro k hk
  have : k < KA N := by have := mem_range.mp hk; omega
  simp [uAt, this]

lemma A_sum_uAt_ge (N s : ℕ) (hs : KA N ≤ s) (g : ℕ → ℝ) :
    ∑ k ∈ range (s + 1), uAt N k * g k
      = capA * ∑ k ∈ range (KA N), g k + θN N * capA * g (KA N) := by
  have hsub : range (KA N + 1) ⊆ range (s + 1) := Finset.range_subset_range.mpr (by omega)
  have h0 : ∀ k ∈ range (s + 1), k ∉ range (KA N + 1) → uAt N k * g k = 0 := by
    intro k hk hk'
    simp only [mem_range, not_lt] at hk hk'
    have h1 : ¬ k < KA N := by omega
    have h2 : k ≠ KA N := by omega
    simp [uAt, h1, h2]
  rw [← sum_subset hsub h0, sum_range_succ, mul_sum]
  congr 1
  · apply sum_congr rfl
    intro k hk
    have : k < KA N := mem_range.mp hk
    simp [uAt, this]
  · simp [uAt]

lemma A_log_sub_mul (M x : ℝ) (hM : 0 < M) (hx : 0 < x) :
    Real.log M - Real.log (M * x) = -Real.log x := by
  rw [Real.log_mul hM.ne' hx.ne']; ring

lemma A_S_eq (N s : ℕ) (hs : s < N) :
    ∑ k ∈ range (s + 1), ((s : ℝ) + 1 - k) * (uAt N k / ((N : ℝ) - k)) =
      ∑ k ∈ range (s + 1), uAt N k
        - ((N : ℝ) - s - 1) * ∑ k ∈ range (s + 1), uAt N k * (1 / ((N : ℝ) - k)) := by
  rw [mul_sum, ← sum_sub_distrib]
  apply sum_congr rfl
  intro k hk
  have hk' : k < s + 1 := mem_range.mp hk
  have h1 : (k : ℝ) + 1 ≤ N := by exact_mod_cast (by omega : k + 1 ≤ N)
  have : (N : ℝ) - k ≠ 0 := ne_of_gt (by linarith)
  field_simp
  ring

lemma A_core (N : ℕ) (hN : 1300 ≤ N) (s : ℕ) (hs : s < N) :
    capA * ((N : ℝ) * min (((s : ℝ) + 1) / N) tA) ≤ ∑ k ∈ range (s + 1), uAt N k ∧
    ∑ k ∈ range (s + 1), uAt N k * (1 / ((N : ℝ) - k))
      ≤ capA * (-Real.log (1 - min (((s : ℝ) + 1) / N) tA)) := by
  obtain ⟨hKA1, hKA2, hKA3⟩ := A_KA_facts N hN
  have hN' : (1300 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hcap : 0 < capA := by unfold capA αA csR; norm_num
  have htA : tA < 1 := by unfold tA; norm_num
  rcases lt_or_ge s (KA N) with h | h
  · -- case s < KA N
    have hs1' : s + 1 ≤ KA N := h
    have hs1 : (s : ℝ) + 1 ≤ KA N := by exact_mod_cast hs1'
    have ht : ((s : ℝ) + 1) / N ≤ tA := by
      rw [div_le_iff₀ hNpos]; linarith
    rw [min_eq_left ht]
    have hNt : (N : ℝ) * (((s : ℝ) + 1) / N) = (s : ℝ) + 1 := by field_simp
    have hP := A_sum_uAt_lt N s h (fun _ => 1)
    have hQ := A_sum_uAt_lt N s h (fun k => 1 / ((N : ℝ) - k))
    have hP' : ∑ k ∈ range (s + 1), uAt N k = capA * ((s : ℝ) + 1) := by simpa using hP
    constructor
    · rw [hP', hNt]
    · rw [hQ]
      have hH := A_harmonic N (s + 1) (by omega)
      have hpos : 0 < 1 - ((s : ℝ) + 1) / N := by linarith
      have hlog : Real.log N - Real.log ((N : ℝ) - ((s + 1 : ℕ) : ℝ))
          = -Real.log (1 - ((s : ℝ) + 1) / N) := by
        have e : (N : ℝ) - ((s + 1 : ℕ) : ℝ) = N * (1 - ((s : ℝ) + 1) / N) := by
          push_cast; field_simp
        rw [e]
        exact A_log_sub_mul _ _ hNpos hpos
      rw [← hlog]
      exact mul_le_mul_of_nonneg_left hH hcap.le
  · -- case KA N ≤ s
    have hs1 : (KA N : ℝ) ≤ s := by exact_mod_cast h
    have ht : tA ≤ ((s : ℝ) + 1) / N := by
      rw [le_div_iff₀ hNpos]; linarith
    rw [min_eq_right ht]
    have hθ : θN N = tA * N - KA N := rfl
    have hθ0 : 0 ≤ θN N := by rw [hθ]; linarith
    have hθ1 : θN N < 1 := by rw [hθ]; linarith
    have hP := A_sum_uAt_ge N s h (fun _ => 1)
    have hQ := A_sum_uAt_ge N s h (fun k => 1 / ((N : ℝ) - k))
    beta_reduce at hQ
    have hP' : ∑ k ∈ range (s + 1), uAt N k = capA * KA N + θN N * capA := by simpa using hP
    constructor
    · rw [hP', hθ]; apply le_of_eq; ring
    · rw [hQ]
      have hKAN : KA N + 1 ≤ N := by omega
      have hH := A_harmonic N (KA N) hKAN
      have ha2 : (2 : ℝ) ≤ (N : ℝ) - KA N := by
        have h' : ((KA N : ℝ) + 2 ≤ N) := by exact_mod_cast hKA3
        linarith
      have hx := A_x_le_log ((N : ℝ) - KA N) (θN N) (by linarith) (by linarith)
      have e : (N : ℝ) - KA N - θN N = N * (1 - tA) := by rw [hθ]; ring
      rw [e] at hx
      have hlog : Real.log N - Real.log (N * (1 - tA)) = -Real.log (1 - tA) :=
        A_log_sub_mul _ _ hNpos (by linarith)
      have hm := mul_le_mul_of_nonneg_left (add_le_add hH hx) hcap.le
      rw [← hlog]
      nlinarith [hm]

theorem A_lower (N : ℕ) (hN : 1300 ≤ N) (s : ℕ) (hs : s < N) :
    kap * aLB (((s : ℝ) + 1) / N) ≤
      (c42R - t0R) / N * ∑ j ∈ range (s + 1), ∑ k ∈ range (j + 1), uAt N k / ((N : ℝ) - k) := by
  have hN' : (1300 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hs' : (s : ℝ) + 1 ≤ N := by exact_mod_cast hs
  obtain ⟨hP, hQ⟩ := A_core N hN s hs
  rw [A_fubini (fun k => uAt N k / ((N : ℝ) - k)) s]
  rw [A_S_eq N s hs]
  have hm : (0 : ℝ) ≤ (N : ℝ) - s - 1 := by linarith
  have hmQ := mul_le_mul_of_nonneg_left hQ hm
  have hm2 : (N : ℝ) * (1 - ((s : ℝ) + 1) / N) = (N : ℝ) - s - 1 := by field_simp; ring
  have hS : capA * N * aLB (((s : ℝ) + 1) / N) ≤
      ∑ k ∈ range (s + 1), uAt N k
        - ((N : ℝ) - s - 1) * ∑ k ∈ range (s + 1), uAt N k * (1 / ((N : ℝ) - k)) := by
    have e : capA * N * aLB (((s : ℝ) + 1) / N)
        = capA * (N * min (((s : ℝ) + 1) / N) tA)
          + ((N : ℝ) * (1 - ((s : ℝ) + 1) / N))
            * (capA * Real.log (1 - min (((s : ℝ) + 1) / N) tA)) := by
      unfold aLB; ring
    rw [e, hm2]
    nlinarith [hP, hmQ]
  have hk : kap = (c42R - t0R) * capA := by unfold kap capA; ring
  have hpos : 0 ≤ (c42R - t0R) / N := div_nonneg (by norm_num [c42R, t0R]) hNpos.le
  calc kap * aLB (((s : ℝ) + 1) / N)
      = (c42R - t0R) / N * (capA * N * aLB (((s : ℝ) + 1) / N)) := by
        rw [hk]; field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left hS hpos

end

end Tail
end UCFormal
