module

public import Mathlib
public import UCFormal.Reflect

@[expose] public section

/-!
# Soundness of the reflective checker: `Ok C N → (ofQ C N).Valid`  and hence  `¬ Feas par N`.
No `sorry` in this file.
-/

open Finset

namespace UCFormal

/-- the real certificate associated with rational data -/
noncomputable def QCert.ofQ (C : QCert) (N : ℕ) : Cert par N where
  aA := (C.aA : ℝ)
  aB := (C.aB : ℝ)
  nu0 := (C.nu0 : ℝ)
  R := C.R
  nu := fun r => (C.nuv r : ℝ)
  m := C.mv
  k := C.kv
  c := fun r => (C.cv r : ℝ)
  uA := fun k => (C.uAv k : ℝ)
  uB := fun k => (C.uBv k : ℝ)
  M := (C.M : ℝ)

namespace QCert

variable (C : QCert) (N : ℕ)

lemma cast_CB : ((C.CBq N : ℚ) : ℝ) = (C.ofQ N).CB := by
  simp only [CBq, Cert.CB, ofQ, par_gt, par_c42]
  push_cast
  rfl

lemma cast_Const : ((C.Constq N : ℚ) : ℝ) = (C.ofQ N).Const := by
  simp only [Constq, Cert.Const, ofQ, par_δ, par_Hc]
  push_cast
  rfl

lemma cast_ite_term (j r : ℕ) :
    ((if j < C.mv r then C.nuv r * C.cv r else 0 : ℚ) : ℝ)
      = if j < C.mv r then (C.nuv r : ℝ) * (C.cv r : ℝ) else 0 := by
  split_ifs <;> simp

lemma cast_W (j : ℕ) : ((C.Wq N j : ℚ) : ℝ) = (C.ofQ N).W j := by
  have e : (C.ofQ N).W j
      = -((C.aA : ℝ) + (C.aB : ℝ)) * par.L - (C.nu0 : ℝ) - ∑ r ∈ range C.R, (C.nuv r : ℝ)
        + ∑ r ∈ range C.R, (if j < C.mv r then (C.nuv r : ℝ) * (C.cv r : ℝ) else 0)
        + (par.c42 - par.t0) * ∑ k ∈ range (j + 1), (C.uAv k : ℝ) / ((N : ℝ) - k)
        + (C.uBv j : ℝ) := rfl
  rw [e]
  simp only [Wq, par_L, par_c42, par_t0]
  push_cast
  simp only [cast_ite_term]

end QCert

/-- **Soundness of the checker.** -/
theorem ok_sound {C : QCert} {N : ℕ} (h : C.Ok N) : (C.ofQ N).Valid := by
  obtain ⟨hN, hA, hB, h0, hnw, huv, hCB, hM0, hmar, hgo⟩ := h
  have hNr : 0 < N := hN
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · show (0 : ℝ) ≤ (C.aA : ℝ); exact_mod_cast hA
  · show (0 : ℝ) ≤ (C.aB : ℝ); exact_mod_cast hB
  · show (0 : ℝ) ≤ (C.nu0 : ℝ); exact_mod_cast h0
  · intro r hr
    have := (hnw r (Finset.mem_range.mpr hr)).1
    show (0 : ℝ) ≤ (C.nuv r : ℝ); exact_mod_cast this
  · intro r hr
    obtain ⟨_, a, b, c, d, _⟩ := hnw r (Finset.mem_range.mpr hr)
    exact ⟨a, b, c, d⟩
  · intro r hr
    obtain ⟨_, _, _, _, _, e, _⟩ := hnw r (Finset.mem_range.mpr hr)
    show (0 : ℝ) ≤ (C.cv r : ℝ); exact_mod_cast e
  · intro r hr
    obtain ⟨_, a, _, _, d, e, f, hp⟩ := hnw r (Finset.mem_range.mpr hr)
    apply c_le_cN hNr a d.le
    · show (C.cv r : ℝ) ≤ 1; exact_mod_cast f
    · show (1 - ((C.kv r : ℕ) : ℝ) / N) ^ N ≤ (1 - (C.cv r : ℝ)) ^ (C.mv r)
      have h3 := (Rat.cast_le (K := ℝ)).mpr hp
      push_cast at h3
      exact h3
  · intro k hk
    obtain ⟨a, b, _, _⟩ := huv k (Finset.mem_range.mpr hk)
    refine ⟨?_, ?_⟩
    · show (0 : ℝ) ≤ (C.uAv k : ℝ); exact_mod_cast a
    · show (C.uAv k : ℝ) ≤ (C.aA : ℝ) * par.cs
      rw [par_cs]; exact_mod_cast b
  · intro k hk
    obtain ⟨_, _, a, b⟩ := huv k (Finset.mem_range.mpr hk)
    refine ⟨?_, ?_⟩
    · show (0 : ℝ) ≤ (C.uBv k : ℝ); exact_mod_cast a
    · show (C.uBv k : ℝ) ≤ (C.aB : ℝ) * par.chi
      rw [par_chi]; exact_mod_cast b
  · show 0 ≤ (C.ofQ N).CB
    rw [← QCert.cast_CB]; exact_mod_cast hCB
  · show (C.M : ℝ) ≤ 0; exact_mod_cast hM0
  · intro s hs
    have h1 := QCert.go_sound C N N 0 0 0 hgo (by simp) (by simp) s (Nat.zero_le _) (by omega)
    show (C.M : ℝ) ≤ 1 / (N : ℝ) * ∑ j ∈ range (s + 1), (C.ofQ N).W j
    have h2 : (C.M : ℝ) ≤ ((1 / (N : ℚ) * ∑ j ∈ range (s + 1), C.Wq N j : ℚ) : ℝ) := by
      exact_mod_cast h1
    rw [Rat.cast_mul, Rat.cast_sum] at h2
    simp only [QCert.cast_W] at h2
    push_cast at h2
    exact h2
  · show 0 < (C.ofQ N).Const + par.Hmax * (C.M : ℝ)
    rw [← QCert.cast_Const, par_Hmax]
    exact_mod_cast hmar

/-- **Main consequence**: a rational datum accepted by the checker excludes every real solution of `P_N`. -/
theorem noFeas_of_ok {C : QCert} {N : ℕ} (h : C.Ok N) :
    ¬ ∃ (h' q r : ℕ → ℝ) (B : ℝ), Feas par N h' q r B := by
  rintro ⟨h', q, r, B, hf⟩
  exact infeasible_of_cert (C.ofQ N) (ok_sound h) hf

end UCFormal
