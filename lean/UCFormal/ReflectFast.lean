module

public import Mathlib
public import UCFormal.ReflectSound

@[expose] public section

/-!
# A fast reflective checker `Ok2` (linear in `N`, no huge denominators)

`Reflect.lean`'s `Ok` evaluates `Σ_k u_k/(N-k)` exactly (denominators ~ lcm(1..N)) with `List.getD` (quadratic).
Here the same Lemma L4.1 conditions are checked

* with lists consumed sequentially (no `getD`),
* with the harmonic weights replaced by directed roundings `invLo ≤ 1/(N-i) ≤ invHi` with denominator `10^30`
  (valid because all `u_k ≥ 0`, and `c42 - t0 > 0`, `1 - c42 > 0`).

`ok2_sound : C.Ok2 N → (C.ofQ N).Valid`.  No `sorry`.
-/

open Finset

namespace UCFormal

namespace QCert

def Dq : ℕ := 1000000000000000000000000000000

/-- lower rounding of `1/(N-i)` -/
def invLo (N i : ℕ) : ℚ := ((Dq / (N - i) : ℕ) : ℚ) / (Dq : ℚ)
/-- upper rounding of `1/(N-i)` -/
def invHi (N i : ℕ) : ℚ := ((Dq / (N - i) : ℕ) : ℚ) / (Dq : ℚ) + 1 / (Dq : ℚ)

lemma Dq_pos : (0 : ℚ) < (Dq : ℚ) := by unfold Dq; norm_num

lemma invLo_le {N i : ℕ} (h : i < N) : invLo N i ≤ 1 / ((N : ℚ) - i) := by
  have hd : ((N - i : ℕ) : ℚ) = (N : ℚ) - i := by rw [Nat.cast_sub h.le]
  have hdpos : (0 : ℚ) < ((N - i : ℕ) : ℚ) := by exact_mod_cast Nat.sub_pos_of_lt h
  have h1 : ((Dq / (N - i) : ℕ) : ℚ) * ((N - i : ℕ) : ℚ) ≤ (Dq : ℚ) := by
    exact_mod_cast Nat.div_mul_le_self Dq (N - i)
  unfold invLo
  rw [← hd, div_le_div_iff₀ Dq_pos hdpos]
  linarith

lemma le_invHi {N i : ℕ} (h : i < N) : 1 / ((N : ℚ) - i) ≤ invHi N i := by
  have hd : ((N - i : ℕ) : ℚ) = (N : ℚ) - i := by rw [Nat.cast_sub h.le]
  have hdpos : (0 : ℚ) < ((N - i : ℕ) : ℚ) := by exact_mod_cast Nat.sub_pos_of_lt h
  have h2 : (Dq : ℚ) ≤ (((Dq / (N - i) : ℕ) : ℚ) + 1) * ((N - i : ℕ) : ℚ) := by
    have h3 := Nat.div_add_mod Dq (N - i)
    have h4 := Nat.mod_lt Dq (Nat.sub_pos_of_lt h)
    have h5 : Dq ≤ ((Dq / (N - i)) + 1) * (N - i) := by nlinarith
    exact_mod_cast h5
  unfold invHi
  rw [← hd, ← add_div, div_le_div_iff₀ hdpos Dq_pos]
  linarith

variable (C : QCert)

def baseq : ℚ := -(C.aA + C.aB) * Lq - C.nu0 - ∑ r ∈ range C.R, C.nuv r

def nwfAt (i : ℕ) : ℚ := ∑ r ∈ range C.R, (if i < C.mv r then C.nuv r * C.cv r else 0)

def stepW (i : ℕ) (pA b : ℚ) : ℚ := C.baseq + C.nwfAt i + (c42q - t0q) * pA + b

lemma Wq_eq (N j : ℕ) :
    C.Wq N j = C.stepW j (∑ k ∈ range (j + 1), C.uAv k / ((N : ℚ) - k)) (C.uBv j) := rfl

def chkB (capA capB : ℚ) : List ℚ → List ℚ → Bool
  | [], [] => true
  | a :: la, b :: lb => decide (0 ≤ a ∧ a ≤ capA ∧ 0 ≤ b ∧ b ≤ capB) && chkB capA capB la lb
  | _, _ => false

lemma chkB_sound (capA capB : ℚ) : ∀ (la lb : List ℚ), chkB capA capB la lb = true →
    la.length = lb.length ∧ ∀ t < la.length,
      0 ≤ la.getD t 0 ∧ la.getD t 0 ≤ capA ∧ 0 ≤ lb.getD t 0 ∧ lb.getD t 0 ≤ capB := by
  intro la
  induction la with
  | nil =>
    intro lb h
    cases lb with
    | nil => exact ⟨rfl, fun t ht => by simp at ht⟩
    | cons b lb => simp [chkB] at h
  | cons a la ih =>
    intro lb h
    cases lb with
    | nil => simp [chkB] at h
    | cons b lb =>
      simp only [chkB, Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨h1, h2⟩ := h
      obtain ⟨hl, hr⟩ := ih lb h2
      refine ⟨by simp [hl], fun t ht => ?_⟩
      cases t with
      | zero => simpa using h1
      | succ t =>
        have := hr t (by simpa using ht)
        simpa using this

def sumHi (N : ℕ) : ℕ → List ℚ → ℚ → ℚ
  | _, [], acc => acc
  | i, a :: la, acc => sumHi N (i + 1) la (acc + a * invHi N i)

lemma sumHi_spec (N : ℕ) : ∀ (la : List ℚ) (i : ℕ) (acc : ℚ),
    sumHi N i la acc = acc + ∑ t ∈ range la.length, la.getD t 0 * invHi N (i + t) := by
  intro la
  induction la with
  | nil => intro i acc; simp [sumHi]
  | cons a la ih =>
    intro i acc
    rw [sumHi, ih, List.length_cons, Finset.sum_range_succ']
    simp only [List.getD_cons_succ, List.getD_cons_zero, add_zero]
    have : ∀ t, i + 1 + t = i + (t + 1) := fun t => by ring
    simp only [this]
    ring

def sumL : List ℚ → ℚ → ℚ
  | [], acc => acc
  | b :: lb, acc => sumL lb (acc + b)

lemma sumL_spec : ∀ (lb : List ℚ) (acc : ℚ), sumL lb acc = acc + ∑ t ∈ range lb.length, lb.getD t 0 := by
  intro lb
  induction lb with
  | nil => intro acc; simp [sumL]
  | cons b lb ih =>
    intro acc
    rw [sumL, ih, List.length_cons, Finset.sum_range_succ']
    simp only [List.getD_cons_succ, List.getD_cons_zero, add_zero]
    ring

def CBq2 (N : ℕ) : ℚ := (C.aA + C.aB) * gtq - (1 - c42q) * sumHi N 0 C.uA 0

def Constq2 (N : ℕ) : ℚ :=
  C.nu0 * δq + ∑ r ∈ range C.R, C.nuv r * (1 - (C.kv r : ℚ) / N) * δq - Hcq / N * sumL C.uB 0

/-- the single pass -/
def go2 (N : ℕ) : List ℚ → List ℚ → ℕ → ℚ → ℚ → Bool
  | [], _, _, _, _ => true
  | _ :: _, [], _, _, _ => false
  | a :: la, b :: lb, i, pA, S =>
      decide (C.M ≤ 1 / (N : ℚ) * (S + C.stepW i (pA + a * invLo N i) b))
        && go2 N la lb (i + 1) (pA + a * invLo N i) (S + C.stepW i (pA + a * invLo N i) b)

lemma go2_sound (N : ℕ) (hnn : ∀ k < N, 0 ≤ C.uAv k) :
    ∀ (la lb : List ℚ) (i : ℕ) (pA S : ℚ), C.go2 N la lb i pA S = true →
      (∀ t, la.getD t 0 = C.uAv (i + t)) → (∀ t, lb.getD t 0 = C.uBv (i + t)) →
      i + la.length ≤ N →
      pA ≤ ∑ k ∈ range i, C.uAv k / ((N : ℚ) - k) →
      S ≤ ∑ j ∈ range i, C.Wq N j →
      ∀ s, i ≤ s → s < i + la.length → C.M ≤ 1 / (N : ℚ) * ∑ j ∈ range (s + 1), C.Wq N j := by
  intro la
  induction la with
  | nil => intro lb i pA S _ _ _ _ _ _ s h1 h2; simp at h2; omega
  | cons a la ih =>
    intro lb i pA S hgo hla hlb hlen hpA hS s his hs
    cases lb with
    | nil => simp [go2] at hgo
    | cons b lb =>
      simp only [go2, Bool.and_eq_true, decide_eq_true_eq] at hgo
      obtain ⟨hcheck, hrest⟩ := hgo
      have hiN : i < N := by simp at hlen; omega
      have ha : a = C.uAv i := by simpa using hla 0
      have hb : b = C.uBv i := by simpa using hlb 0
      have hpA' : pA + a * invLo N i ≤ ∑ k ∈ range (i + 1), C.uAv k / ((N : ℚ) - k) := by
        rw [Finset.sum_range_succ]
        have h1 : a * invLo N i ≤ C.uAv i / ((N : ℚ) - i) := by
          rw [ha, div_eq_mul_one_div]
          exact mul_le_mul_of_nonneg_left (invLo_le hiN) (hnn i hiN)
        linarith
      have hcoef : 0 ≤ c42q - t0q := by unfold c42q t0q; norm_num
      have hW : C.stepW i (pA + a * invLo N i) b ≤ C.Wq N i := by
        rw [Wq_eq, ← hb]
        unfold stepW
        have := mul_le_mul_of_nonneg_left hpA' hcoef
        linarith
      have hS' : S + C.stepW i (pA + a * invLo N i) b ≤ ∑ j ∈ range (i + 1), C.Wq N j := by
        rw [Finset.sum_range_succ]; linarith
      by_cases hsi : s = i
      · subst hsi
        have hNpos : (0 : ℚ) < N := by exact_mod_cast (by omega : 0 < N)
        have : 1 / (N : ℚ) * (S + C.stepW s (pA + a * invLo N s) b)
            ≤ 1 / (N : ℚ) * ∑ j ∈ range (s + 1), C.Wq N j :=
          mul_le_mul_of_nonneg_left hS' (by positivity)
        linarith
      · refine ih lb (i + 1) _ _ hrest ?_ ?_ ?_ hpA' hS' s (by omega) (by simp at hs; omega)
        · intro t
          have := hla (t + 1)
          simp only [List.getD_cons_succ] at this
          rw [this]; congr 1; ring
        · intro t
          have := hlb (t + 1)
          simp only [List.getD_cons_succ] at this
          rw [this]; congr 1; ring
        · simp at hlen; omega

/-- the fast acceptance condition -/
def Ok2 (N : ℕ) : Prop :=
  0 < N ∧ 0 ≤ C.aA ∧ 0 ≤ C.aB ∧ 0 ≤ C.nu0 ∧
  (∀ r ∈ range C.R, 0 ≤ C.nuv r ∧ 1 ≤ C.mv r ∧ C.mv r < N ∧ 1 ≤ C.kv r ∧ C.kv r < N ∧
      0 ≤ C.cv r ∧ C.cv r ≤ 1 ∧ (1 - (C.kv r : ℚ) / N) ^ N ≤ (1 - C.cv r) ^ (C.mv r)) ∧
  C.uA.length = N ∧ chkB (C.aA * csq) (C.aB * chiq) C.uA C.uB = true ∧
  0 ≤ C.CBq2 N ∧ C.M ≤ 0 ∧ 0 < C.Constq2 N + Hmaxq * C.M ∧ C.go2 N C.uA C.uB 0 0 0 = true

instance (N : ℕ) : Decidable (C.Ok2 N) := by unfold Ok2; infer_instance

end QCert

open QCert

theorem ok2_sound {C : QCert} {N : ℕ} (h : C.Ok2 N) : (C.ofQ N).Valid := by
  obtain ⟨hN, hA, hB, h0, hnw, hlenA, hchk, hCB, hM0, hmar, hgo⟩ := h
  have hNr : 0 < N := hN
  obtain ⟨hlen, hbd⟩ := chkB_sound _ _ _ _ hchk
  have hlenB : C.uB.length = N := by rw [← hlen]; exact hlenA
  have huv : ∀ k < N, 0 ≤ C.uAv k ∧ C.uAv k ≤ C.aA * csq ∧ 0 ≤ C.uBv k ∧ C.uBv k ≤ C.aB * chiq := by
    intro k hk
    exact hbd k (by rw [hlenA]; exact hk)
  have hnn : ∀ k < N, 0 ≤ C.uAv k := fun k hk => (huv k hk).1
  -- relate CBq2 / Constq2 to the exact ones
  have hCBq : C.CBq2 N ≤ C.CBq N := by
    unfold CBq2 CBq
    rw [sumHi_spec, hlenA]
    have hc : 0 ≤ 1 - c42q := by unfold c42q; norm_num
    have : ∑ k ∈ range N, C.uAv k / ((N : ℚ) - k)
        ≤ 0 + ∑ t ∈ range N, C.uA.getD t 0 * invHi N (0 + t) := by
      rw [zero_add]
      apply Finset.sum_le_sum
      intro k hk
      have hk' := Finset.mem_range.mp hk
      rw [zero_add, div_eq_mul_one_div]
      exact mul_le_mul_of_nonneg_left (le_invHi hk') (hnn k hk')
    have := mul_le_mul_of_nonneg_left this hc
    linarith
  have hConst : C.Constq2 N = C.Constq N := by
    unfold Constq2 Constq
    rw [sumL_spec, hlenB]
    simp [uBv]
  have hgo' := go2_sound C N hnn C.uA C.uB 0 0 0 hgo (by intro t; simp [uAv]) (by intro t; simp [uBv])
    (by omega) (by simp) (by simp)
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
    obtain ⟨a, b, _, _⟩ := huv k hk
    refine ⟨?_, ?_⟩
    · show (0 : ℝ) ≤ (C.uAv k : ℝ); exact_mod_cast a
    · show (C.uAv k : ℝ) ≤ (C.aA : ℝ) * par.cs
      rw [par_cs]; exact_mod_cast b
  · intro k hk
    obtain ⟨_, _, a, b⟩ := huv k hk
    refine ⟨?_, ?_⟩
    · show (0 : ℝ) ≤ (C.uBv k : ℝ); exact_mod_cast a
    · show (C.uBv k : ℝ) ≤ (C.aB : ℝ) * par.chi
      rw [par_chi]; exact_mod_cast b
  · show 0 ≤ (C.ofQ N).CB
    rw [← QCert.cast_CB]
    exact_mod_cast hCB.trans hCBq
  · show (C.M : ℝ) ≤ 0; exact_mod_cast hM0
  · intro s hs
    have h1 := hgo' s (Nat.zero_le _) (by rw [hlenA]; omega)
    show (C.M : ℝ) ≤ 1 / (N : ℝ) * ∑ j ∈ range (s + 1), (C.ofQ N).W j
    have h2 : (C.M : ℝ) ≤ ((1 / (N : ℚ) * ∑ j ∈ range (s + 1), C.Wq N j : ℚ) : ℝ) := by
      exact_mod_cast h1
    rw [Rat.cast_mul, Rat.cast_sum] at h2
    simp only [QCert.cast_W] at h2
    push_cast at h2
    exact h2
  · show 0 < (C.ofQ N).Const + par.Hmax * (C.M : ℝ)
    rw [← QCert.cast_Const, par_Hmax]
    rw [hConst] at hmar
    exact_mod_cast hmar

theorem noFeas_of_ok2 {C : QCert} {N : ℕ} (h : C.Ok2 N) :
    ¬ ∃ (h' q r : ℕ → ℝ) (B : ℝ), Feas par N h' q r B := by
  rintro ⟨h', q, r, B, hf⟩
  exact infeasible_of_cert (C.ofQ N) (ok2_sound h) hf

end UCFormal
