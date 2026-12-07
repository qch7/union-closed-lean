module

public import Mathlib
public import UCFormal.Dual

@[expose] public section

/-!
# Weak duality (Blueprint Lemma L4.1): a valid dual certificate is incompatible with any feasible point.
No `sorry` in this file.
-/

open Finset

namespace UCFormal

/-- exchange of summation order for `Σ_{k<N} a_k Σ_{j∈[k,N)} h_j`. -/
lemma swap_A (N : ℕ) (a h : ℕ → ℝ) :
    ∑ k ∈ range N, a k * ∑ j ∈ Ico k N, h j = ∑ j ∈ range N, h j * ∑ k ∈ range (j + 1), a k := by
  simp only [Finset.mul_sum]
  have key := Finset.sum_comm' (s := range N) (t := fun k => Ico k N) (t' := range N)
    (s' := fun j => range (j + 1)) (f := fun k j => a k * h j)
    (by intro k j; simp only [mem_range, mem_Ico]; omega)
  rw [key]
  apply Finset.sum_congr rfl; intro j _
  apply Finset.sum_congr rfl; intro k _
  ring

/-- exchange for the NWF terms. -/
lemma swap_nwf (N R : ℕ) (nu c : ℕ → ℝ) (m : ℕ → ℕ) (h : ℕ → ℝ) (hm : ∀ r < R, m r ≤ N) :
    ∑ j ∈ range N, (∑ r ∈ range R, (if j < m r then nu r * c r else 0)) * h j
      = ∑ r ∈ range R, nu r * c r * ∑ j ∈ range (m r), h j := by
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro r hr
  have hmr := hm r (Finset.mem_range.mp hr)
  have e1 : ∀ j, (if j < m r then nu r * c r else 0) * h j
      = if j < m r then nu r * c r * h j else 0 := by
    intro j; split_ifs <;> simp
  simp_rw [e1]
  rw [← Finset.sum_filter]
  have e2 : (range N).filter (fun j => j < m r) = range (m r) := by
    ext j; simp only [mem_filter, mem_range]; constructor
    · intro hj; exact hj.2
    · intro hj; exact ⟨lt_of_lt_of_le hj hmr, hj⟩
  rw [e2, Finset.mul_sum]

namespace Cert

variable {P : Par} {N : ℕ} (C : Cert P N)

/-- expansion of `Σ_j W_j h_j`. -/
lemma sumW (hm : ∀ r < C.R, C.m r ≤ N) (h : ℕ → ℝ) :
    ∑ j ∈ range N, C.W j * h j
      = (-(C.aA + C.aB) * P.L - C.nu0 - ∑ r ∈ range C.R, C.nu r) * ∑ j ∈ range N, h j
        + ∑ r ∈ range C.R, C.nu r * C.c r * ∑ j ∈ range (C.m r), h j
        + (P.c42 - P.t0) * ∑ j ∈ range N, h j * ∑ k ∈ range (j + 1), C.uA k / ((N : ℝ) - k)
        + ∑ j ∈ range N, C.uB j * h j := by
  have e : ∀ j, C.W j * h j
      = (-(C.aA + C.aB) * P.L - C.nu0 - ∑ r ∈ range C.R, C.nu r) * h j
        + (∑ r ∈ range C.R, (if j < C.m r then C.nu r * C.c r else 0)) * h j
        + (P.c42 - P.t0) * (h j * ∑ k ∈ range (j + 1), C.uA k / ((N : ℝ) - k))
        + C.uB j * h j := by
    intro j; unfold W; ring
  rw [Finset.sum_congr rfl (fun j _ => e j)]
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [swap_nwf N C.R C.nu C.c C.m h hm]

end Cert

/-- expansion of the `A`-multiplier sum (uses `swap_A`). -/
lemma XA_expand (N : ℕ) (uA h : ℕ → ℝ) (c42 t0 B : ℝ) :
    ∑ k ∈ range N, uA k * ((c42 - t0) / ((N : ℝ) - k) * ∑ j ∈ Ico k N, h j
        - (1 - c42) * N / ((N : ℝ) - k) * B)
      = (c42 - t0) * ∑ j ∈ range N, h j * ∑ k ∈ range (j + 1), uA k / ((N : ℝ) - k)
        - (1 - c42) * N * B * ∑ k ∈ range N, uA k / ((N : ℝ) - k) := by
  have e : ∀ k, uA k * ((c42 - t0) / ((N : ℝ) - k) * ∑ j ∈ Ico k N, h j
        - (1 - c42) * N / ((N : ℝ) - k) * B)
      = (c42 - t0) * ((uA k / ((N : ℝ) - k)) * ∑ j ∈ Ico k N, h j)
        - (1 - c42) * N * B * (uA k / ((N : ℝ) - k)) := by
    intro k; ring
  rw [Finset.sum_congr rfl (fun k _ => e k), Finset.sum_sub_distrib, ← Finset.mul_sum,
    ← Finset.mul_sum, swap_A N (fun k => uA k / ((N : ℝ) - k)) h]

/-- expansion of the NWF-multiplier sum. -/
lemma nwf_expand (R : ℕ) (nu c kk S : ℕ → ℝ) (δ n Hs : ℝ) :
    ∑ r ∈ range R, nu r * ((1 - kk r / n) * δ + (c r / n) * S r - (1 / n) * Hs)
      = ∑ r ∈ range R, nu r * (1 - kk r / n) * δ
        + (1 / n) * ∑ r ∈ range R, nu r * c r * S r
        - (1 / n) * (∑ r ∈ range R, nu r) * Hs := by
  have e : ∀ r, nu r * ((1 - kk r / n) * δ + (c r / n) * S r - (1 / n) * Hs)
      = nu r * (1 - kk r / n) * δ + (1 / n) * (nu r * c r * S r) - (1 / n) * Hs * nu r := by
    intro r; ring
  rw [Finset.sum_congr rfl (fun r _ => e r), Finset.sum_sub_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum]
  ring

/-- **Weak duality** (Blueprint Lemma L4.1): a valid certificate excludes every feasible point. -/
theorem infeasible_of_cert {P : Par} {N : ℕ} (C : Cert P N) (hv : C.Valid)
    {h q r : ℕ → ℝ} {B : ℝ} (hf : Feas P N h q r B) : False := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hf.hN
  have hmN : ∀ ρ < C.R, C.m ρ ≤ N := fun ρ hρ => (hv.idx ρ hρ).2.1.le
  set iN : ℝ := 1 / (N : ℝ) with hiN
  have hiN_pos : 0 < iN := by rw [hiN]; positivity
  have hiNN : iN * (N : ℝ) = 1 := by rw [hiN]; field_simp
  -- (1) the weighted combination of sumA, sumB is nonpositive
  have hT := add_nonpos (mul_nonpos_of_nonneg_of_nonpos hv.aA_nn hf.sumA)
    (mul_nonpos_of_nonneg_of_nonpos hv.aB_nn hf.sumB)
  -- (2) removing q_k with thm47
  have hA1 : ∀ k ∈ range N, C.uA k * ((P.c42 - P.t0) / ((N : ℝ) - k) * ∑ j ∈ Ico k N, h j
      - (1 - P.c42) * N / ((N : ℝ) - k) * B) ≤ C.aA * P.cs * q k := by
    intro k hk
    have hk' := Finset.mem_range.mp hk
    obtain ⟨u0, u1⟩ := hv.uA_ok k hk'
    calc _ ≤ C.uA k * q k := mul_le_mul_of_nonneg_left (hf.thm47 k hk') u0
      _ ≤ C.aA * P.cs * q k := mul_le_mul_of_nonneg_right u1 (hf.q_nonneg k hk')
  have hA := Finset.sum_le_sum hA1
  rw [XA_expand N C.uA h P.c42 P.t0 B, ← Finset.mul_sum] at hA
  -- (3) removing r_k with chi
  have hB1 : ∀ k ∈ range N, C.uB k * (h k - P.Hc) ≤ C.aB * P.chi * r k := by
    intro k hk
    have hk' := Finset.mem_range.mp hk
    obtain ⟨u0, u1⟩ := hv.uB_ok k hk'
    have := hf.chi k hk'
    calc _ ≤ C.uB k * r k := mul_le_mul_of_nonneg_left (by linarith) u0
      _ ≤ C.aB * P.chi * r k := mul_le_mul_of_nonneg_right u1 (hf.r_nonneg k hk')
  have hB := Finset.sum_le_sum hB1
  rw [← Finset.mul_sum] at hB
  have hB2 : ∑ k ∈ range N, C.uB k * (h k - P.Hc)
      = ∑ k ∈ range N, C.uB k * h k - P.Hc * ∑ k ∈ range N, C.uB k := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro k _; ring
  -- (4) delta and nwf
  have hDelta : C.nu0 * (P.δ - iN * ∑ j ∈ range N, h j) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos hv.nu0_nn (by linarith [hf.delta])
  have hNwf1 : ∀ ρ ∈ range C.R, C.nu ρ * ((1 - (C.k ρ : ℝ) / N) * P.δ
      + (C.c ρ / N) * ∑ j ∈ range (C.m ρ), h j - iN * ∑ j ∈ range N, h j) ≤ 0 := by
    intro ρ hρ
    have hρ' := Finset.mem_range.mp hρ
    obtain ⟨i1, i2, i3, i4⟩ := hv.idx ρ hρ'
    have hS : 0 ≤ ∑ j ∈ range (C.m ρ), h j :=
      Finset.sum_nonneg (fun j hj => hf.h_nonneg j (lt_trans (Finset.mem_range.mp hj) i2))
    have h1 := hf.nwf (C.m ρ) (C.k ρ) i1 i2 i3 i4
    have h2 : (C.c ρ / N) * ∑ j ∈ range (C.m ρ), h j
        ≤ (cN N (C.m ρ) (C.k ρ) / N) * ∑ j ∈ range (C.m ρ), h j := by
      apply mul_le_mul_of_nonneg_right _ hS
      exact div_le_div_of_nonneg_right (hv.c_le ρ hρ') hNpos.le
    exact mul_nonpos_of_nonneg_of_nonpos (hv.nu_nn ρ hρ') (by linarith)
  have hNwf := Finset.sum_nonpos hNwf1
  rw [nwf_expand C.R C.nu C.c (fun ρ => (C.k ρ : ℝ)) (fun ρ => ∑ j ∈ range (C.m ρ), h j) P.δ N
    (∑ j ∈ range N, h j)] at hNwf
  -- (5) Abel summation
  have hM' : ∀ s < N, (N : ℝ) * C.M ≤ ∑ j ∈ range (s + 1), C.W j := by
    intro s hs
    have := mul_le_mul_of_nonneg_left (hv.M_le s hs) hNpos.le
    have e : (N : ℝ) * ((1 / (N : ℝ)) * ∑ j ∈ range (s + 1), C.W j) = ∑ j ∈ range (s + 1), C.W j := by
      field_simp
    linarith
  have hAbel := abel_lower hf.hN C.W h hf.mono hf.h_nonneg hM'
    (mul_nonpos_of_nonneg_of_nonpos hNpos.le hv.M_nonpos) (hf.h_le 0 hf.hN)
  rw [Cert.sumW C hmN h] at hAbel
  have hAbel2 := mul_le_mul_of_nonneg_left hAbel hiN_pos.le
  have e1 : iN * ((N : ℝ) * C.M * P.Hmax) = C.M * P.Hmax := by
    calc iN * ((N : ℝ) * C.M * P.Hmax) = (iN * N) * C.M * P.Hmax := by ring
      _ = C.M * P.Hmax := by rw [hiNN]; ring
  rw [e1] at hAbel2
  -- (6) scale (2),(3) by iN and simplify the N-factor
  have hA2 := mul_le_mul_of_nonneg_left hA hiN_pos.le
  have e2 : iN * ((1 - P.c42) * N * B * ∑ k ∈ range N, C.uA k / ((N : ℝ) - k))
      = (1 - P.c42) * B * ∑ k ∈ range N, C.uA k / ((N : ℝ) - k) := by
    calc _ = (iN * N) * ((1 - P.c42) * B * ∑ k ∈ range N, C.uA k / ((N : ℝ) - k)) := by ring
      _ = _ := by rw [hiNN]; ring
  have hB3 := mul_le_mul_of_nonneg_left hB hiN_pos.le
  have hHc : P.Hc / (N : ℝ) = P.Hc * iN := by rw [hiN]; ring
  have hCBnn := mul_nonneg hv.CB_nn hf.B_nonneg
  have hCB : C.CB = (C.aA + C.aB) * P.gt - (1 - P.c42) * ∑ k ∈ range N, C.uA k / ((N : ℝ) - k) := rfl
  have hConst : C.Const = C.nu0 * P.δ + ∑ ρ ∈ range C.R, C.nu ρ * (1 - (C.k ρ : ℝ) / N) * P.δ
      - P.Hc * iN * ∑ k ∈ range N, C.uB k := by
    unfold Cert.Const; rw [hHc]
  rw [hB2] at hB3
  rw [hCB] at hCBnn
  have hmargin := hv.margin
  rw [hConst] at hmargin
  rw [← hiN] at hT hNwf
  linarith [hT, hA2, hB3, hDelta, hNwf, hAbel2, hCBnn, hmargin, e2]

end UCFormal
