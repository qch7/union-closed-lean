module

public import Mathlib

@[expose] public section

/-!
# Abel summation lemmas used by the weak-duality argument (Blueprint Lemma L4.1, step 5)
-/

open Finset

namespace UCFormal

/-- Abel summation identity:
`Σ_{j<n} W_j h_j = Σ_{s<n} (h_s - h_{s+1}) P_s + h_n Σ_{j<n} W_j`, with `P_s = Σ_{j≤s} W_j`. -/
lemma abel_sum (n : ℕ) (W h : ℕ → ℝ) :
    ∑ j ∈ range n, W j * h j
      = ∑ s ∈ range n, (h s - h (s + 1)) * (∑ j ∈ range (s + 1), W j)
        + h n * ∑ j ∈ range n, W j := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ih, Finset.sum_range_succ (fun s => (h s - h (s + 1)) * ∑ j ∈ range (s + 1), W j),
      Finset.sum_range_succ W n]
    ring

/-- If `h` is nonincreasing and nonnegative on `[0,N)`, `h 0 ≤ Hmax`, and all partial sums of `W`
are `≥ M' (≤ 0)`, then `Σ_{j<N} W_j h_j ≥ M' * Hmax`. -/
lemma abel_lower {N : ℕ} (hN : 0 < N) (W h : ℕ → ℝ)
    (hmono : ∀ k, k + 1 < N → h (k + 1) ≤ h k) (hnn : ∀ k < N, 0 ≤ h k)
    {M' Hmax : ℝ} (hM : ∀ s < N, M' ≤ ∑ j ∈ range (s + 1), W j) (hM0 : M' ≤ 0)
    (hle : h 0 ≤ Hmax) :
    M' * Hmax ≤ ∑ j ∈ range N, W j * h j := by
  set h2 : ℕ → ℝ := fun j => if j < N then h j else 0 with hh2
  have e1 : ∑ j ∈ range N, W j * h j = ∑ j ∈ range N, W j * h2 j := by
    apply Finset.sum_congr rfl
    intro j hj
    simp [hh2, Finset.mem_range.mp hj]
  have hN2 : h2 N = 0 := by simp [hh2]
  have h20 : h2 0 = h 0 := by simp [hh2, hN]
  have hdiff : ∀ s ∈ range N, 0 ≤ h2 s - h2 (s + 1) := by
    intro s hs
    have hs' : s < N := Finset.mem_range.mp hs
    by_cases hs1 : s + 1 < N
    · simp only [hh2, hs', hs1, if_true]
      linarith [hmono s hs1]
    · have : s + 1 = N := by omega
      simp only [hh2, hs', this, lt_irrefl, if_true, if_false]
      linarith [hnn s hs']
  rw [e1, abel_sum N W h2, hN2, zero_mul, add_zero]
  calc M' * Hmax ≤ M' * h 0 := by nlinarith
    _ = ∑ s ∈ range N, (h2 s - h2 (s + 1)) * M' := by
        rw [← Finset.sum_mul, Finset.sum_range_sub' h2 N, hN2, h20]; ring
    _ ≤ ∑ s ∈ range N, (h2 s - h2 (s + 1)) * (∑ j ∈ range (s + 1), W j) := by
        apply Finset.sum_le_sum
        intro s hs
        exact mul_le_mul_of_nonneg_left (hM s (Finset.mem_range.mp hs)) (hdiff s hs)

end UCFormal
