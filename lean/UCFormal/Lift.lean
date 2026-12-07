module

public import Mathlib
public import UCFormal.Loewner
public import UCFormal.Numerics

@[expose] public section

/-!
# Lemma L2.1 (RLT–copositive lifting), abstract form   (Blueprint 2.3)

`LiftData`: a finite probability vector `pw` on an index type, points `xv ∈ [0,1]`, a symmetric nonnegative coupling
`Wt` with both marginals `pw`, `Wt - pw ⊗ pw` positive semidefinite, and `Σ pw·xv ≤ p_lim`.
Given the certificate witnesses (`CertLfl`, `CertCs`, `CertGt`, `CertChi`, see `Numerics.lean`) we prove the
single-step surplus bounds (B1), (B2), (B3), (B4), (B1+4) for
`Es = λ Σ pw pw R_0 + (1-λ) Σ Wt R_θ - H`.   No `sorry`.
-/

open Finset

namespace UCFormal

section abstract

variable {ι : Type*} [Fintype ι]

lemma psdKernel_form {P : ℝ → ℝ → ℝ} (hP : PsdKernel P) (x : ι → ℝ) (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 1)
    (c : ι → ℝ) : 0 ≤ ∑ i, ∑ j, c i * P (x i) (x j) * c j := by
  classical
  let e := Fintype.equivFin ι
  have h := hP.2 (Fintype.card ι) (fun k => x (e.symm k)) (fun k => hx _) (fun k => c (e.symm k))
  have h2 : ∑ k, ∑ l, c (e.symm k) * P (x (e.symm k)) (x (e.symm l)) * c (e.symm l)
      = ∑ i, ∑ j, c i * P (x i) (x j) * c j := by
    rw [← Equiv.sum_comp e.symm (fun i => ∑ j, c i * P (x i) (x j) * c j)]
    apply Finset.sum_congr rfl; intro k _
    exact Equiv.sum_comp e.symm (fun j => c (e.symm k) * P (x (e.symm k)) (x j) * c j)
  rw [← h2]; exact h

lemma psd_pair [DecidableEq ι] {D : ι → ι → ℝ} (hD : ∀ a b, D a b = D b a)
    (hDq : ∀ c : ι → ℝ, 0 ≤ ∑ a, ∑ b, c a * D a b * c b)
    {P : ℝ → ℝ → ℝ} (hP : PsdKernel P) (x : ι → ℝ) (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 1) :
    0 ≤ ∑ a, ∑ b, D a b * P (x a) (x b) := by
  have h1 : (Matrix.of D).PosSemidef := psd_of_form (M := Matrix.of D) (fun a b => hD a b) hDq
  have h2 : (Matrix.of fun a b => P (x a) (x b)).PosSemidef :=
    psd_of_form (M := Matrix.of fun a b => P (x a) (x b)) (fun a b => hP.1 _ _) (psdKernel_form hP x hx)
  have h3 := psd_form (h1.hadamard h2) (fun _ => (1 : ℝ))
  simpa [Matrix.hadamard_apply] using h3

lemma S2c (c : ℝ) (f : ι → ι → ℝ) : ∑ a, ∑ b, c * f a b = c * ∑ a, ∑ b, f a b := by
  rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro a _; rw [Finset.mul_sum]

end abstract

structure LiftData (ι : Type*) [Fintype ι] where
  xv : ι → ℝ
  pw : ι → ℝ
  Wt : ι → ι → ℝ
  hx : ∀ i, 0 ≤ xv i ∧ xv i ≤ 1
  hπ0 : ∀ a, 0 ≤ pw a
  hπ1 : ∑ a, pw a = 1
  hW0 : ∀ a b, 0 ≤ Wt a b
  hWs : ∀ a b, Wt a b = Wt b a
  hm : ∀ a, ∑ b, Wt a b = pw a
  hD : ∀ c : ι → ℝ, 0 ≤ ∑ a, ∑ b, c a * (Wt a b - pw a * pw b) * c b
  hmean : ∑ a, pw a * xv a ≤ plimC

namespace LiftData

variable {ι : Type*} [Fintype ι] (d : LiftData ι)

noncomputable def Hs : ℝ := ∑ a, d.pw a * hb (d.xv a)
noncomputable def Ps : ℝ := ∑ a, d.pw a * psiC (d.xv a)
noncomputable def Es : ℝ :=
  lamC * ∑ a, ∑ b, d.pw a * d.pw b * Rth 0 (d.xv a) (d.xv b)
    + (1 - lamC) * ∑ a, ∑ b, d.Wt a b * Rth thC (d.xv a) (d.xv b) - d.Hs

lemma hm' (b : ι) : ∑ a, d.Wt a b = d.pw b := by
  rw [← d.hm b]; exact Finset.sum_congr rfl (fun a _ => d.hWs a b)

lemma sum_pp_left (f : ι → ℝ) : ∑ a, ∑ b, d.pw a * d.pw b * f a = ∑ a, d.pw a * f a := by
  apply Finset.sum_congr rfl; intro a _
  rw [← Finset.sum_mul, ← Finset.mul_sum, d.hπ1]; ring

lemma sum_pp_right (f : ι → ℝ) : ∑ a, ∑ b, d.pw a * d.pw b * f b = ∑ a, d.pw a * f a := by
  have : ∀ a, ∑ b, d.pw a * d.pw b * f b = d.pw a * ∑ b, d.pw b * f b := by
    intro a; rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro b _; ring
  rw [Finset.sum_congr rfl (fun a _ => this a), ← Finset.sum_mul, d.hπ1, one_mul]

lemma sum_pp_mix (g h : ι → ℝ) :
    ∑ a, ∑ b, d.pw a * d.pw b * (g a * h b) = (∑ a, d.pw a * g a) * ∑ a, d.pw a * h a := by
  rw [Finset.sum_mul_sum]
  apply Finset.sum_congr rfl; intro a _
  apply Finset.sum_congr rfl; intro b _
  ring

lemma sum_pp_one : ∑ a, ∑ b, d.pw a * d.pw b = 1 := by
  rw [← Finset.sum_mul_sum, d.hπ1]; norm_num

lemma sum_W_left (f : ι → ℝ) : ∑ a, ∑ b, d.Wt a b * f a = ∑ a, d.pw a * f a := by
  apply Finset.sum_congr rfl; intro a _
  rw [← Finset.sum_mul, d.hm a]

lemma sum_W_right (f : ι → ℝ) : ∑ a, ∑ b, d.Wt a b * f b = ∑ a, d.pw a * f a := by
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro b _
  rw [← Finset.sum_mul, d.hm' b]

lemma avg_sum (f : ι → ℝ) :
    ∑ a, ∑ b, d.pw a * d.pw b * ((f a + f b) / 2) = ∑ a, d.pw a * f a := by
  have step : ∀ a b, d.pw a * d.pw b * ((f a + f b) / 2)
      = (1 / 2) * (d.pw a * d.pw b * f a) + (1 / 2) * (d.pw a * d.pw b * f b) := by
    intro a b; ring
  simp only [step, Finset.sum_add_distrib, S2c]
  rw [d.sum_pp_left f, d.sum_pp_right f]; ring

lemma sum_pi_const_sub (c : ℝ) (f : ι → ℝ) :
    ∑ a, d.pw a * (c - f a) = c - ∑ a, d.pw a * f a := by
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, d.hπ1, one_mul, mul_comm (d.pw _) c]
  rw [← Finset.mul_sum, d.hπ1, mul_one]

lemma sum_pi_sub_const (f : ι → ℝ) (c : ℝ) :
    ∑ a, d.pw a * (f a - c) = ∑ a, d.pw a * f a - c := by
  have := d.sum_pi_const_sub c f
  have e : ∑ a, d.pw a * (f a - c) = -∑ a, d.pw a * (c - f a) := by
    rw [← Finset.sum_neg_distrib]; apply Finset.sum_congr rfl; intro a _; ring
  rw [e, this]; ring

lemma sum_pi_nonneg (f : ι → ℝ) (hf : ∀ a, 0 ≤ f a) : 0 ≤ ∑ a, d.pw a * f a :=
  Finset.sum_nonneg fun a _ => mul_nonneg (d.hπ0 a) (hf a)

lemma sum_pp_le {u v : ι → ι → ℝ} (h : ∀ a b, u a b ≤ v a b) :
    ∑ a, ∑ b, d.pw a * d.pw b * u a b ≤ ∑ a, ∑ b, d.pw a * d.pw b * v a b := by
  apply Finset.sum_le_sum; intro a _; apply Finset.sum_le_sum; intro b _
  exact mul_le_mul_of_nonneg_left (h a b) (mul_nonneg (d.hπ0 a) (d.hπ0 b))

/-- the core lifting inequality `(⋆)` -/
theorem core {P S : ℝ → ℝ → ℝ} {φ w : ℝ → ℝ} (hP : PsdKernel P) (hS : PsdKernel S)
    (hw : ∀ t, 0 ≤ t → t ≤ 1 → 0 ≤ w t) (hG1 : ∀ a b, 0 ≤ G1fun P φ (d.xv a) (d.xv b)) :
    ∑ a, ∑ b, d.pw a * d.pw b * Qfun P S φ w (d.xv a) (d.xv b) ≤ d.Es := by
  classical
  have hpair := psd_pair (D := fun a b => d.Wt a b - d.pw a * d.pw b)
    (fun a b => by rw [d.hWs a b]; ring) d.hD hP d.xv d.hx
  have hSq := psdKernel_form hS d.xv d.hx d.pw
  -- Σ Wt P ≥ Σ π π P
  have hWP : ∑ a, ∑ b, d.pw a * d.pw b * P (d.xv a) (d.xv b)
      ≤ ∑ a, ∑ b, d.Wt a b * P (d.xv a) (d.xv b) := by
    have : ∑ a, ∑ b, (d.Wt a b - d.pw a * d.pw b) * P (d.xv a) (d.xv b)
        = ∑ a, ∑ b, d.Wt a b * P (d.xv a) (d.xv b)
          - ∑ a, ∑ b, d.pw a * d.pw b * P (d.xv a) (d.xv b) := by
      simp only [sub_mul, Finset.sum_sub_distrib]
    linarith
  -- B ≥ Σ Wt (P + φ + φ)
  have hB : ∑ a, ∑ b, d.Wt a b * (P (d.xv a) (d.xv b) + φ (d.xv a) + φ (d.xv b))
      ≤ ∑ a, ∑ b, d.Wt a b * Rth thC (d.xv a) (d.xv b) := by
    apply Finset.sum_le_sum; intro a _; apply Finset.sum_le_sum; intro b _
    have := hG1 a b
    unfold G1fun at this
    exact mul_le_mul_of_nonneg_left (by linarith) (d.hW0 a b)
  have hBexp : ∑ a, ∑ b, d.Wt a b * (P (d.xv a) (d.xv b) + φ (d.xv a) + φ (d.xv b))
      = ∑ a, ∑ b, d.Wt a b * P (d.xv a) (d.xv b) + 2 * ∑ a, d.pw a * φ (d.xv a) := by
    simp only [mul_add, Finset.sum_add_distrib]
    have e1 : ∑ a, ∑ b, d.Wt a b * φ (d.xv a) = ∑ a, d.pw a * φ (d.xv a) :=
      d.sum_W_left (fun a => φ (d.xv a))
    have e2 : ∑ a, ∑ b, d.Wt a b * φ (d.xv b) = ∑ a, d.pw a * φ (d.xv a) :=
      d.sum_W_right (fun a => φ (d.xv a))
    rw [e1, e2]; ring
  -- expansion of the π π Q sum
  have step : ∀ a b, d.pw a * d.pw b * Qfun P S φ w (d.xv a) (d.xv b)
      = lamC * (d.pw a * d.pw b * Rth 0 (d.xv a) (d.xv b))
        + (1 - lamC) * (d.pw a * d.pw b * P (d.xv a) (d.xv b))
        + (1 - lamC) * (d.pw a * d.pw b * φ (d.xv a))
        + (1 - lamC) * (d.pw a * d.pw b * φ (d.xv b))
        - (1 / 2) * (d.pw a * d.pw b * hb (d.xv a))
        - (1 / 2) * (d.pw a * d.pw b * hb (d.xv b))
        - d.pw a * S (d.xv a) (d.xv b) * d.pw b
        - d.pw a * d.pw b * ((plimC - d.xv a) * w (d.xv b))
        - d.pw a * d.pw b * (w (d.xv a) * (plimC - d.xv b)) := by
    intro a b; unfold Qfun; ring
  have hQ : ∑ a, ∑ b, d.pw a * d.pw b * Qfun P S φ w (d.xv a) (d.xv b)
      = lamC * ∑ a, ∑ b, d.pw a * d.pw b * Rth 0 (d.xv a) (d.xv b)
        + (1 - lamC) * ∑ a, ∑ b, d.pw a * d.pw b * P (d.xv a) (d.xv b)
        + (1 - lamC) * ∑ a, d.pw a * φ (d.xv a)
        + (1 - lamC) * ∑ a, d.pw a * φ (d.xv a)
        - (1 / 2) * d.Hs - (1 / 2) * d.Hs
        - ∑ a, ∑ b, d.pw a * S (d.xv a) (d.xv b) * d.pw b
        - (plimC - ∑ a, d.pw a * d.xv a) * ∑ a, d.pw a * w (d.xv a)
        - (∑ a, d.pw a * w (d.xv a)) * (plimC - ∑ a, d.pw a * d.xv a) := by
    simp only [step, Finset.sum_add_distrib, Finset.sum_sub_distrib, S2c]
    have e1 : ∑ a, ∑ b, d.pw a * d.pw b * φ (d.xv a) = ∑ a, d.pw a * φ (d.xv a) :=
      d.sum_pp_left (fun a => φ (d.xv a))
    have e2 : ∑ a, ∑ b, d.pw a * d.pw b * φ (d.xv b) = ∑ a, d.pw a * φ (d.xv a) :=
      d.sum_pp_right (fun a => φ (d.xv a))
    have e3 : ∑ a, ∑ b, d.pw a * d.pw b * hb (d.xv a) = d.Hs := d.sum_pp_left (fun a => hb (d.xv a))
    have e4 : ∑ a, ∑ b, d.pw a * d.pw b * hb (d.xv b) = d.Hs := d.sum_pp_right (fun a => hb (d.xv a))
    have e5 : ∑ a, ∑ b, d.pw a * d.pw b * ((plimC - d.xv a) * w (d.xv b))
        = (plimC - ∑ a, d.pw a * d.xv a) * ∑ a, d.pw a * w (d.xv a) := by
      have := d.sum_pp_mix (fun a => plimC - d.xv a) (fun a => w (d.xv a))
      rw [d.sum_pi_const_sub plimC d.xv] at this
      exact this
    have e6 : ∑ a, ∑ b, d.pw a * d.pw b * (w (d.xv a) * (plimC - d.xv b))
        = (∑ a, d.pw a * w (d.xv a)) * (plimC - ∑ a, d.pw a * d.xv a) := by
      have := d.sum_pp_mix (fun a => w (d.xv a)) (fun a => plimC - d.xv a)
      rw [d.sum_pi_const_sub plimC d.xv] at this
      exact this
    rw [e1, e2, e3, e4, e5, e6]
  have hws : 0 ≤ ∑ a, d.pw a * w (d.xv a) :=
    d.sum_pi_nonneg _ (fun a => hw _ (d.hx a).1 (d.hx a).2)
  have hcross : 0 ≤ (plimC - ∑ a, d.pw a * d.xv a) * ∑ a, d.pw a * w (d.xv a) :=
    mul_nonneg (by linarith [d.hmean]) hws
  have hl : (1 - lamC) = 41 / 250 := by unfold lamC; norm_num
  rw [hQ]
  unfold Es
  rw [hl]
  nlinarith [hB, hBexp, hWP, hSq, hcross]

/-- (B1) -/
theorem B1 (h : CertLfl) : -(33083 / 50000000) * d.Hs ≤ d.Es := by
  obtain ⟨P, S, φ, w, hP, hS, hw, hpt⟩ := h
  have hc := d.core hP hS hw (fun a b => (hpt _ _ (d.hx a).1 (d.hx a).2 (d.hx b).1 (d.hx b).2).1)
  have h1 := d.sum_pp_le (u := fun a b => -(33083 / 50000000) * ((hb (d.xv a) + hb (d.xv b)) / 2))
    (v := fun a b => Qfun P S φ w (d.xv a) (d.xv b)) (fun a b => by
      have := (hpt _ _ (d.hx a).1 (d.hx a).2 (d.hx b).1 (d.hx b).2).2
      linarith)
  have h2 : ∑ a, ∑ b, d.pw a * d.pw b * (-(33083 / 50000000) * ((hb (d.xv a) + hb (d.xv b)) / 2))
      = -(33083 / 50000000) * d.Hs := by
    have step : ∀ a b, d.pw a * d.pw b * (-(33083 / 50000000) * ((hb (d.xv a) + hb (d.xv b)) / 2))
        = -(33083 / 50000000) * (d.pw a * d.pw b * ((hb (d.xv a) + hb (d.xv b)) / 2)) := by
      intro a b; ring
    simp only [step, S2c]
    rw [d.avg_sum (fun a => hb (d.xv a))]; rfl
  linarith

/-- (B2) -/
theorem B2 (h : CertCs) : -(33083 / 50000000) * d.Hs + (94691 / 2000000) * d.Ps ≤ d.Es := by
  obtain ⟨P, S, φ, w, hP, hS, hw, hpt⟩ := h
  have hc := d.core hP hS hw (fun a b => (hpt _ _ (d.hx a).1 (d.hx a).2 (d.hx b).1 (d.hx b).2).1)
  have h1 := d.sum_pp_le
    (u := fun a b => -(33083 / 50000000) * ((hb (d.xv a) + hb (d.xv b)) / 2)
      + (94691 / 2000000) * ((psiC (d.xv a) + psiC (d.xv b)) / 2))
    (v := fun a b => Qfun P S φ w (d.xv a) (d.xv b)) (fun a b => by
      have := (hpt _ _ (d.hx a).1 (d.hx a).2 (d.hx b).1 (d.hx b).2).2
      linarith)
  have h2 : ∑ a, ∑ b, d.pw a * d.pw b * (-(33083 / 50000000) * ((hb (d.xv a) + hb (d.xv b)) / 2)
      + (94691 / 2000000) * ((psiC (d.xv a) + psiC (d.xv b)) / 2))
      = -(33083 / 50000000) * d.Hs + (94691 / 2000000) * d.Ps := by
    have step : ∀ a b, d.pw a * d.pw b * (-(33083 / 50000000) * ((hb (d.xv a) + hb (d.xv b)) / 2)
        + (94691 / 2000000) * ((psiC (d.xv a) + psiC (d.xv b)) / 2))
        = -(33083 / 50000000) * (d.pw a * d.pw b * ((hb (d.xv a) + hb (d.xv b)) / 2))
          + (94691 / 2000000) * (d.pw a * d.pw b * ((psiC (d.xv a) + psiC (d.xv b)) / 2)) := by
      intro a b; ring
    simp only [step, Finset.sum_add_distrib, S2c]
    rw [d.avg_sum (fun a => hb (d.xv a)), d.avg_sum (fun a => psiC (d.xv a))]; rfl
  linarith

/-- (B3): low-entropy gain -/
theorem B3 (h : CertGt) (hH : d.Hs ≤ 3 / 10) : (152303 / 10000000) * d.Hs ≤ d.Es := by
  obtain ⟨P, S, φ, w, v, hP, hS, hw, hv, hpt⟩ := h
  have hc := d.core hP hS hw (fun a b => (hpt _ _ (d.hx a).1 (d.hx a).2 (d.hx b).1 (d.hx b).2).1)
  have h1 := d.sum_pp_le
    (u := fun a b => (152303 / 10000000) * ((hb (d.xv a) + hb (d.xv b)) / 2)
      + ((3 / 10 - hb (d.xv a)) * v (d.xv b) + v (d.xv a) * (3 / 10 - hb (d.xv b))))
    (v := fun a b => Qfun P S φ w (d.xv a) (d.xv b)) (fun a b => by
      have := (hpt _ _ (d.hx a).1 (d.hx a).2 (d.hx b).1 (d.hx b).2).2
      linarith)
  have h2 : ∑ a, ∑ b, d.pw a * d.pw b * ((152303 / 10000000) * ((hb (d.xv a) + hb (d.xv b)) / 2)
      + ((3 / 10 - hb (d.xv a)) * v (d.xv b) + v (d.xv a) * (3 / 10 - hb (d.xv b))))
      = (152303 / 10000000) * d.Hs
        + 2 * ((3 / 10 - d.Hs) * ∑ a, d.pw a * v (d.xv a)) := by
    have step : ∀ a b, d.pw a * d.pw b * ((152303 / 10000000) * ((hb (d.xv a) + hb (d.xv b)) / 2)
      + ((3 / 10 - hb (d.xv a)) * v (d.xv b) + v (d.xv a) * (3 / 10 - hb (d.xv b))))
        = (152303 / 10000000) * (d.pw a * d.pw b * ((hb (d.xv a) + hb (d.xv b)) / 2))
          + d.pw a * d.pw b * ((3 / 10 - hb (d.xv a)) * v (d.xv b))
          + d.pw a * d.pw b * (v (d.xv a) * (3 / 10 - hb (d.xv b))) := by
      intro a b; ring
    simp only [step, Finset.sum_add_distrib, S2c]
    have e1 := d.sum_pp_mix (fun a => 3 / 10 - hb (d.xv a)) (fun a => v (d.xv a))
    have e2 := d.sum_pp_mix (fun a => v (d.xv a)) (fun a => 3 / 10 - hb (d.xv a))
    rw [d.sum_pi_const_sub (3 / 10) (fun a => hb (d.xv a))] at e1 e2
    rw [d.avg_sum (fun a => hb (d.xv a))]
    have e1' : ∑ a, ∑ b, d.pw a * d.pw b * ((3 / 10 - hb (d.xv a)) * v (d.xv b))
        = (3 / 10 - d.Hs) * ∑ a, d.pw a * v (d.xv a) := e1
    have e2' : ∑ a, ∑ b, d.pw a * d.pw b * (v (d.xv a) * (3 / 10 - hb (d.xv b)))
        = (∑ a, d.pw a * v (d.xv a)) * (3 / 10 - d.Hs) := e2
    rw [e1', e2']; unfold Hs; ring
  have hvs : 0 ≤ ∑ a, d.pw a * v (d.xv a) := d.sum_pi_nonneg _ (fun a => hv _ (d.hx a).1 (d.hx a).2)
  have hx : 0 ≤ (3 / 10 - d.Hs) * ∑ a, d.pw a * v (d.xv a) := mul_nonneg (by linarith) hvs
  linarith

/-- (B4): high-entropy gain -/
theorem B4 (h : CertChi) (hH : 21 / 25 ≤ d.Hs) :
    -(33083 / 50000000) * d.Hs + (36061 / 2000000) * (d.Hs - 21 / 25) ≤ d.Es := by
  obtain ⟨P, S, φ, w, v, hP, hS, hw, hv, hpt⟩ := h
  have hc := d.core hP hS hw (fun a b => (hpt _ _ (d.hx a).1 (d.hx a).2 (d.hx b).1 (d.hx b).2).1)
  have h1 := d.sum_pp_le
    (u := fun a b => -(33083 / 50000000) * ((hb (d.xv a) + hb (d.xv b)) / 2)
      + (36061 / 2000000) * ((hb (d.xv a) + hb (d.xv b)) / 2 - 21 / 25)
      + ((hb (d.xv a) - 21 / 25) * v (d.xv b) + v (d.xv a) * (hb (d.xv b) - 21 / 25)))
    (v := fun a b => Qfun P S φ w (d.xv a) (d.xv b)) (fun a b => by
      have := (hpt _ _ (d.hx a).1 (d.hx a).2 (d.hx b).1 (d.hx b).2).2
      linarith)
  have h2 : ∑ a, ∑ b, d.pw a * d.pw b * (-(33083 / 50000000) * ((hb (d.xv a) + hb (d.xv b)) / 2)
      + (36061 / 2000000) * ((hb (d.xv a) + hb (d.xv b)) / 2 - 21 / 25)
      + ((hb (d.xv a) - 21 / 25) * v (d.xv b) + v (d.xv a) * (hb (d.xv b) - 21 / 25)))
      = -(33083 / 50000000) * d.Hs + (36061 / 2000000) * (d.Hs - 21 / 25)
        + 2 * ((d.Hs - 21 / 25) * ∑ a, d.pw a * v (d.xv a)) := by
    have step : ∀ a b, d.pw a * d.pw b * (-(33083 / 50000000) * ((hb (d.xv a) + hb (d.xv b)) / 2)
      + (36061 / 2000000) * ((hb (d.xv a) + hb (d.xv b)) / 2 - 21 / 25)
      + ((hb (d.xv a) - 21 / 25) * v (d.xv b) + v (d.xv a) * (hb (d.xv b) - 21 / 25)))
        = (-(33083 / 50000000) + 36061 / 2000000) * (d.pw a * d.pw b * ((hb (d.xv a) + hb (d.xv b)) / 2))
          - (36061 / 2000000 * (21 / 25)) * (d.pw a * d.pw b)
          + d.pw a * d.pw b * ((hb (d.xv a) - 21 / 25) * v (d.xv b))
          + d.pw a * d.pw b * (v (d.xv a) * (hb (d.xv b) - 21 / 25)) := by
      intro a b; ring
    simp only [step, Finset.sum_add_distrib, Finset.sum_sub_distrib, S2c]
    have e1 := d.sum_pp_mix (fun a => hb (d.xv a) - 21 / 25) (fun a => v (d.xv a))
    have e2 := d.sum_pp_mix (fun a => v (d.xv a)) (fun a => hb (d.xv a) - 21 / 25)
    rw [d.sum_pi_sub_const (fun a => hb (d.xv a)) (21 / 25)] at e1 e2
    rw [d.avg_sum (fun a => hb (d.xv a)), d.sum_pp_one]
    have e1' : ∑ a, ∑ b, d.pw a * d.pw b * ((hb (d.xv a) - 21 / 25) * v (d.xv b))
        = (d.Hs - 21 / 25) * ∑ a, d.pw a * v (d.xv a) := e1
    have e2' : ∑ a, ∑ b, d.pw a * d.pw b * (v (d.xv a) * (hb (d.xv b) - 21 / 25))
        = (∑ a, d.pw a * v (d.xv a)) * (d.Hs - 21 / 25) := e2
    rw [e1', e2']; unfold Hs; ring
  have hvs : 0 ≤ ∑ a, d.pw a * v (d.xv a) := d.sum_pi_nonneg _ (fun a => hv _ (d.hx a).1 (d.hx a).2)
  have hx : 0 ≤ (d.Hs - 21 / 25) * ∑ a, d.pw a * v (d.xv a) := mul_nonneg (by linarith) hvs
  linarith

/-- (B1+4): unified truncated high-entropy bound, valid for every `μ` -/
theorem B14 (h1 : CertLfl) (h4 : CertChi) :
    -(33083 / 50000000) * d.Hs + (36061 / 2000000) * max (d.Hs - 21 / 25) 0 ≤ d.Es := by
  by_cases hH : 21 / 25 ≤ d.Hs
  · rw [max_eq_left (by linarith)]; exact d.B4 h4 hH
  · rw [max_eq_right (by linarith)]
    have := d.B1 h1
    linarith

end LiftData

end UCFormal
