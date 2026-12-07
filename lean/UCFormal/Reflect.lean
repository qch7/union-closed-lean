module

public import Mathlib
public import UCFormal.DualProof
public import UCFormal.CertLemmas
public import UCFormal.Params

@[expose] public section

/-!
# Reflective certificate checker over ℚ

`QCert` is rational certificate DATA (lists).  `Ok C N` is a decidable proposition over ℚ (it can be decided by the
Lean kernel with `decide +kernel`).  `ok_sound` proves once and for all that `Ok C N` implies the real-number
conditions `Cert.Valid` of Lemma L4.1; hence `Ok C N` together with `infeasible_of_cert` shows that the constraint
system `P_N` has no real solution.  The data are untrusted: everything is re-checked.
-/

open Finset

namespace UCFormal

def Lq : ℚ := 33083 / 50000000
def csq : ℚ := 94691 / 2000000
def gtq : ℚ := 152303 / 10000000
def chiq : ℚ := 36061 / 2000000
def δq : ℚ := 3 / 10
def Hcq : ℚ := 21 / 25
def Hmaxq : ℚ := 480129 / 500000
def c42q : ℚ := 382885259 / 1000000000
def t0q : ℚ := 83 / 250

lemma par_L : par.L = (Lq : ℝ) := by simp [par, Lq]
lemma par_cs : par.cs = (csq : ℝ) := by simp [par, csq]
lemma par_gt : par.gt = (gtq : ℝ) := by simp [par, gtq]
lemma par_chi : par.chi = (chiq : ℝ) := by simp [par, chiq]
lemma par_δ : par.δ = (δq : ℝ) := by simp [par, δq]
lemma par_Hc : par.Hc = (Hcq : ℝ) := by simp [par, Hcq]
lemma par_Hmax : par.Hmax = (Hmaxq : ℝ) := by simp [par, Hmaxq]
lemma par_c42 : par.c42 = (c42q : ℝ) := by simp [par, c42q]
lemma par_t0 : par.t0 = (t0q : ℝ) := by simp [par, t0q]

/-- Rational certificate data. -/
structure QCert where
  aA : ℚ
  aB : ℚ
  nu0 : ℚ
  M : ℚ
  nu : List ℚ
  m : List ℕ
  k : List ℕ
  c : List ℚ
  uA : List ℚ
  uB : List ℚ

namespace QCert

variable (C : QCert)

def R : ℕ := C.nu.length
def nuv (r : ℕ) : ℚ := C.nu.getD r 0
def mv (r : ℕ) : ℕ := C.m.getD r 0
def kv (r : ℕ) : ℕ := C.k.getD r 0
def cv (r : ℕ) : ℚ := C.c.getD r 0
def uAv (k : ℕ) : ℚ := C.uA.getD k 0
def uBv (k : ℕ) : ℚ := C.uB.getD k 0

def CBq (N : ℕ) : ℚ := (C.aA + C.aB) * gtq - (1 - c42q) * ∑ k ∈ range N, C.uAv k / ((N : ℚ) - k)

def Constq (N : ℕ) : ℚ :=
  C.nu0 * δq + ∑ r ∈ range C.R, C.nuv r * (1 - (C.kv r : ℚ) / N) * δq
    - Hcq / N * ∑ k ∈ range N, C.uBv k

def Wq (N : ℕ) (j : ℕ) : ℚ :=
  -(C.aA + C.aB) * Lq - C.nu0 - ∑ r ∈ range C.R, C.nuv r
    + ∑ r ∈ range C.R, (if j < C.mv r then C.nuv r * C.cv r else 0)
    + (c42q - t0q) * ∑ k ∈ range (j + 1), C.uAv k / ((N : ℚ) - k) + C.uBv j

/-- single pass computing the prefix sums `S_s` and checking `M ≤ S_s / N` -/
def go (N : ℕ) : ℕ → ℕ → ℚ → ℚ → Bool
  | 0, _, _, _ => true
  | n + 1, i, pA, S =>
      let pA' := pA + C.uAv i / ((N : ℚ) - i)
      let W := -(C.aA + C.aB) * Lq - C.nu0 - ∑ r ∈ range C.R, C.nuv r
        + ∑ r ∈ range C.R, (if i < C.mv r then C.nuv r * C.cv r else 0)
        + (c42q - t0q) * pA' + C.uBv i
      let S' := S + W
      decide (C.M ≤ 1 / (N : ℚ) * S') && go N n (i + 1) pA' S'

lemma go_sound (N : ℕ) : ∀ (n i : ℕ) (pA S : ℚ), C.go N n i pA S = true →
    pA = ∑ k ∈ range i, C.uAv k / ((N : ℚ) - k) →
    S = ∑ j ∈ range i, C.Wq N j →
    ∀ s, i ≤ s → s < i + n → C.M ≤ 1 / (N : ℚ) * ∑ j ∈ range (s + 1), C.Wq N j := by
  intro n
  induction n with
  | zero => intro i pA S _ _ _ s h1 h2; omega
  | succ n ih =>
    intro i pA S hgo hpA hS s his hs
    simp only [go, Bool.and_eq_true, decide_eq_true_eq] at hgo
    obtain ⟨hcheck, hrest⟩ := hgo
    have hpA' : pA + C.uAv i / ((N : ℚ) - i) = ∑ k ∈ range (i + 1), C.uAv k / ((N : ℚ) - k) := by
      rw [Finset.sum_range_succ, hpA]
    have hW : (-(C.aA + C.aB) * Lq - C.nu0 - ∑ r ∈ range C.R, C.nuv r
        + ∑ r ∈ range C.R, (if i < C.mv r then C.nuv r * C.cv r else 0)
        + (c42q - t0q) * (pA + C.uAv i / ((N : ℚ) - i)) + C.uBv i) = C.Wq N i := by
      rw [hpA']; rfl
    have hS' : S + (-(C.aA + C.aB) * Lq - C.nu0 - ∑ r ∈ range C.R, C.nuv r
        + ∑ r ∈ range C.R, (if i < C.mv r then C.nuv r * C.cv r else 0)
        + (c42q - t0q) * (pA + C.uAv i / ((N : ℚ) - i)) + C.uBv i)
        = ∑ j ∈ range (i + 1), C.Wq N j := by
      rw [hW, Finset.sum_range_succ, hS]
    rw [hS'] at hcheck
    by_cases hsi : s = i
    · subst hsi; exact hcheck
    · exact ih (i + 1) _ _ hrest hpA' hS' s (by omega) (by omega)

/-- The decidable acceptance condition (Lemma L4.1, over ℚ). -/
def Ok (C : QCert) (N : ℕ) : Prop :=
  0 < N ∧ 0 ≤ C.aA ∧ 0 ≤ C.aB ∧ 0 ≤ C.nu0 ∧
  (∀ r ∈ range C.R, 0 ≤ C.nuv r ∧ 1 ≤ C.mv r ∧ C.mv r < N ∧ 1 ≤ C.kv r ∧ C.kv r < N ∧
      0 ≤ C.cv r ∧ C.cv r ≤ 1 ∧ (1 - (C.kv r : ℚ) / N) ^ N ≤ (1 - C.cv r) ^ (C.mv r)) ∧
  (∀ k ∈ range N, 0 ≤ C.uAv k ∧ C.uAv k ≤ C.aA * csq ∧ 0 ≤ C.uBv k ∧ C.uBv k ≤ C.aB * chiq) ∧
  0 ≤ C.CBq N ∧ C.M ≤ 0 ∧ 0 < C.Constq N + Hmaxq * C.M ∧ C.go N N 0 0 0 = true

instance (C : QCert) (N : ℕ) : Decidable (C.Ok N) := by unfold Ok; infer_instance

end QCert

end UCFormal
