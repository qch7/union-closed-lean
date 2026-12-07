module

public import Mathlib
public import UCFormal.TailDef
public import UCFormal.TailNum
public import UCFormal.TailA
public import UCFormal.TailB
public import UCFormal.TailC
public import UCFormal.TailG

@[expose] public section

/-!
# The dual certificate `D_N` for all `N ≥ 1300` and `DualCertsTail`   (Blueprint 4.3)

`tailCert N : Cert par N` with the explicit data of `TailDef.lean`; `tailCert_valid : 1300 ≤ N → (tailCert N).Valid`.
Assembly of: `A_lower` (TailA), `B_lower`/`Const_upper` (TailB), `nwf_lower`/`chat_le_cN` (TailC), `G_ge` (TailG).
No `sorry`.
-/

open Finset

namespace UCFormal
namespace Tail

noncomputable section

def Et : ℝ := capB + ∑ r ∈ range 6, nuT r * chatT r

def Mt : ℝ := Mc - Et / 1300

def tailCert (N : ℕ) : Cert par N where
  aA := αA
  aB := αB
  nu0 := 0
  R := 6
  nu := nuT
  m := mT N
  k := kT N
  c := chatT
  uA := uAt N
  uB := fun k => ub (((k : ℝ) + 1) / N)
  M := Mt

lemma par_cs' : par.cs = csR := rfl
lemma par_chi' : par.chi = chiR := rfl
lemma par_L' : par.L = LR := rfl
lemma par_gt' : par.gt = gtR := rfl
lemma par_c42' : par.c42 = c42R := rfl
lemma par_t0' : par.t0 = t0R := rfl
lemma par_δ' : par.δ = δR := rfl
lemma par_Hc' : par.Hc = HcR := rfl
lemma par_Hmax' : par.Hmax = HmaxR := rfl

lemma theta_facts (N : ℕ) (hN : 1300 ≤ N) : 0 ≤ θN N ∧ θN N < 1 := by
  obtain ⟨h1, h2, _⟩ := A_KA_facts N hN
  unfold θN; constructor <;> linarith

lemma uAt_ok (N : ℕ) (hN : 1300 ≤ N) (k : ℕ) : 0 ≤ uAt N k ∧ uAt N k ≤ αA * csR := by
  obtain ⟨h0, h1⟩ := theta_facts N hN
  have hcap : 0 ≤ capA := by unfold capA αA csR; norm_num
  have hc : capA = αA * csR := rfl
  unfold uAt
  split_ifs
  · exact ⟨hcap, hc.le⟩
  · exact ⟨mul_nonneg h0 hcap, by rw [← hc]; nlinarith⟩
  · exact ⟨le_rfl, by unfold αA csR; norm_num⟩

lemma ub_ok (τ : ℝ) : 0 ≤ ub τ ∧ ub τ ≤ αB * chiR := ⟨ub_nonneg τ, ub_le_capB τ⟩

lemma log_tA_lo : (-(27019064383957 : ℝ) / 50000000000000) ≤ Real.log (1 - tA) := by
  have h := lg_tA_lo
  have e : (1 - tA : ℝ) = 5825261 / 10000000 := by unfold tA; norm_num
  rw [e]; norm_num at h ⊢; linarith

lemma CB_ok (N : ℕ) (hN : 1300 ≤ N) :
    0 ≤ (αA + αB) * gtR - (1 - c42R) * ∑ k ∈ range N, uAt N k / ((N : ℝ) - k) := by
  have hN' : 0 < N := by omega
  have h := (A_core N hN (N - 1) (by omega)).2
  have e1 : ((N - 1 : ℕ) : ℝ) + 1 = N := by
    rw [Nat.cast_sub (by omega)]; push_cast; ring
  rw [e1, div_self (by positivity), Nat.sub_add_cancel (by omega)] at h
  have hmin : min (1 : ℝ) tA = tA := min_eq_right (by unfold tA; norm_num)
  rw [hmin] at h
  have e2 : ∑ k ∈ range N, uAt N k / ((N : ℝ) - k) = ∑ k ∈ range N, uAt N k * (1 / ((N : ℝ) - k)) := by
    apply Finset.sum_congr rfl; intro k _; ring
  rw [e2]
  have hc : 0 ≤ 1 - c42R := by unfold c42R; norm_num
  have h2 := mul_le_mul_of_nonneg_left h hc
  have hl := log_tA_lo
  have hcap : capA = αA * csR := rfl
  have h3 : capA * (-Real.log (1 - tA)) ≤ capA * (27019064383957 / 50000000000000) := by
    apply mul_le_mul_of_nonneg_left _ (by unfold capA αA csR; norm_num)
    norm_num at hl ⊢; linarith
  have h4 : (1 - c42R) * (capA * (27019064383957 / 50000000000000)) ≤ (αA + αB) * gtR := by
    unfold capA αA αB csR c42R gtR; norm_num
  nlinarith [mul_le_mul_of_nonneg_left h3 hc]


lemma Et_nonneg : 0 ≤ Et := by
  unfold Et
  have h1 : 0 ≤ capB := by unfold capB αB chiR; norm_num
  have h2 : 0 ≤ ∑ r ∈ range 6, nuT r * chatT r :=
    Finset.sum_nonneg (fun r _ => mul_nonneg (nu_nonneg r) (chat_nonneg r))
  linarith

lemma Mc_neg : Mc < 0 := by unfold Mc; norm_num

lemma Mt_nonpos : Mt ≤ 0 := by
  unfold Mt
  have := Et_nonneg
  have := Mc_neg
  have : 0 ≤ Et / 1300 := by positivity
  linarith

lemma W_sum (N s : ℕ) :
    ∑ j ∈ range (s + 1), (tailCert N).W j
      = ((s : ℝ) + 1) * (-(αA + αB) * LR - ∑ r ∈ range 6, nuT r)
        + ∑ j ∈ range (s + 1), ∑ r ∈ range 6, (if j < mT N r then nuT r * chatT r else 0)
        + (c42R - t0R) * ∑ j ∈ range (s + 1), ∑ k ∈ range (j + 1), uAt N k / ((N : ℝ) - k)
        + ∑ j ∈ range (s + 1), ub (((j : ℝ) + 1) / N) := by
  have hj : ∀ j, (tailCert N).W j
      = (-(αA + αB) * LR - ∑ r ∈ range 6, nuT r)
        + ∑ r ∈ range 6, (if j < mT N r then nuT r * chatT r else 0)
        + (c42R - t0R) * ∑ k ∈ range (j + 1), uAt N k / ((N : ℝ) - k)
        + ub (((j : ℝ) + 1) / N) := by
    intro j
    show -(αA + αB) * par.L - 0 - ∑ r ∈ range 6, nuT r
        + ∑ r ∈ range 6, (if j < mT N r then nuT r * chatT r else 0)
        + (par.c42 - par.t0) * ∑ k ∈ range (j + 1), uAt N k / ((N : ℝ) - k)
        + ub (((j : ℝ) + 1) / N) = _
    rw [par_L', par_c42', par_t0']
    ring
  simp only [hj, Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul, ← Finset.mul_sum]
  push_cast; ring

lemma M_le_aux (N : ℕ) (hN : 1300 ≤ N) (s : ℕ) (hs : s < N) :
    Mt ≤ (1 / (N : ℝ)) * ∑ j ∈ range (s + 1), (tailCert N).W j := by
  have hN' : (1300 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hs' : (s : ℝ) + 1 ≤ N := by exact_mod_cast hs
  have h1 := nwf_lower N hN s hs
  have h2 := A_lower N hN s hs
  have h3 := B_lower N hN s hs
  have ht0 : 0 ≤ ((s : ℝ) + 1) / N := by positivity
  have ht1 : ((s : ℝ) + 1) / N ≤ 1 := by rw [div_le_one hNpos]; exact hs'
  have hG := G_ge _ ht0 ht1
  rw [W_sum]
  set t := ((s : ℝ) + 1) / N with ht
  set X := ∑ j ∈ range (s + 1), ∑ r ∈ range 6, (if j < mT N r then nuT r * chatT r else 0) with hX
  set Y := ∑ j ∈ range (s + 1), ∑ k ∈ range (j + 1), uAt N k / ((N : ℝ) - k) with hY
  set Z := ∑ j ∈ range (s + 1), ub (((j : ℝ) + 1) / N) with hZ
  have hSc : ∑ r ∈ range 6, nuT r * chatT r * (min t (yT r) - 1 / N)
      = ∑ r ∈ range 6, nuT r * chatT r * min t (yT r) - (1 / N) * ∑ r ∈ range 6, nuT r * chatT r := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro r _; ring
  rw [hSc] at h1
  have h2' : kap * aLB t ≤ (1 / (N : ℝ)) * ((c42R - t0R) * Y) := by
    have e : (c42R - t0R) / N * Y = (1 / (N : ℝ)) * ((c42R - t0R) * Y) := by ring
    rw [← e]; exact h2
  have hGe : Gf t = Lin t + kap * aLB t + Bint t := rfl
  have hLin : Lin t = -Lam * t + ∑ r ∈ range 6, nuT r * chatT r * min t (yT r) := rfl
  have hLam : Lam = (αA + αB) * LR + ∑ r ∈ range 6, nuT r := rfl
  have hc0 : (1 / (N : ℝ)) * (((s : ℝ) + 1) * (-(αA + αB) * LR - ∑ r ∈ range 6, nuT r)) = -Lam * t := by
    rw [hLam, ht]; ring
  have hdiv : Et / N ≤ Et / 1300 := div_le_div_of_nonneg_left Et_nonneg (by norm_num) hN'
  have hEt : (1 / (N : ℝ)) * ∑ r ∈ range 6, nuT r * chatT r + capB / N = Et / N := by
    unfold Et; ring
  have e : (1 / (N : ℝ)) * (((s : ℝ) + 1) * (-(αA + αB) * LR - ∑ r ∈ range 6, nuT r) + X + (c42R - t0R) * Y + Z)
      = (1 / (N : ℝ)) * (((s : ℝ) + 1) * (-(αA + αB) * LR - ∑ r ∈ range 6, nuT r))
        + (1 / (N : ℝ)) * X + (1 / (N : ℝ)) * ((c42R - t0R) * Y) + (1 / (N : ℝ)) * Z := by ring
  rw [e, hc0]
  unfold Mt
  rw [hGe, hLin] at hG
  linarith

lemma Const_lower (N : ℕ) (hN : 1300 ≤ N) :
    ∑ r ∈ range 6, nuT r * (1 - cxT r / 600) * δR - HcR * Bint 1
      ≤ (tailCert N).Const := by
  have hN' : (1300 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hc := Const_upper N (by omega)
  have hHc : 0 ≤ HcR := by unfold HcR; norm_num
  show _ ≤ (0 : ℝ) * par.δ + ∑ r ∈ range 6, nuT r * (1 - (kT N r : ℝ) / N) * par.δ
      - par.Hc / N * ∑ k ∈ range N, ub (((k : ℝ) + 1) / N)
  rw [par_δ', par_Hc']
  have hk : ∀ r ∈ range 6, nuT r * (1 - cxT r / 600) * δR ≤ nuT r * (1 - (kT N r : ℝ) / N) * δR := by
    intro r _
    have hkle : (kT N r : ℝ) / N ≤ cxT r / 600 := by
      rw [div_le_div_iff₀ hNpos (by norm_num)]
      have : (kT N r : ℝ) * 600 ≤ cxT r * N := by
        have h := Nat.div_mul_le_self (cxT r * N) 600
        unfold kT; exact_mod_cast h
      linarith
    have hnu := nu_nonneg r
    have hδ : 0 ≤ δR := by unfold δR; norm_num
    apply mul_le_mul_of_nonneg_right _ hδ
    apply mul_le_mul_of_nonneg_left _ hnu
    linarith
  have h1 := Finset.sum_le_sum hk
  have h2 : HcR / N * ∑ k ∈ range N, ub (((k : ℝ) + 1) / N) ≤ HcR * Bint 1 := by
    have e : HcR / N * ∑ k ∈ range N, ub (((k : ℝ) + 1) / N)
        = HcR * ((1 / (N : ℝ)) * ∑ k ∈ range N, ub (((k : ℝ) + 1) / N)) := by ring
    rw [e]; exact mul_le_mul_of_nonneg_left hc hHc
  linarith

lemma Bint_one_le : Bint 1 ≤ (117137652097 : ℝ) / 1000000000000000 + 1 / 10000000000000 := by
  have h3 := Bint_reg3 1 (by unfold tB2; norm_num)
  have h2 := Bint_reg2 tB2 (by unfold tB1 tB2; norm_num) le_rfl
  have hb1l := lg_tB1_hi
  have hb2l := lg_tB2_lo
  have e1 : (1 - tB1 : ℝ) = 72921 / 78125 := by unfold tB1; norm_num
  have e2 : (1 - tB2 : ℝ) = 7094241 / 10000000 := by unfold tB2; norm_num
  rw [h3, h2]
  unfold Fm
  rw [e1, e2]
  unfold capB Cb kap αB αA chiR csR c42R t0R tB1 tB2
  norm_num at hb1l hb2l ⊢
  linarith

lemma margin_ok (N : ℕ) (hN : 1300 ≤ N) : 0 < (tailCert N).Const + par.Hmax * Mt := by
  have h1 := Const_lower N hN
  have h2 := Bint_one_le
  have hHc : 0 ≤ HcR := by unfold HcR; norm_num
  have h3 := mul_le_mul_of_nonneg_left h2 hHc
  rw [par_Hmax']
  unfold Mt Et
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, nuT, chatT, cxT, δR, HcR, HmaxR, capB, αB, chiR, Mc] at h1 h3 ⊢
  norm_num at h1 h3 ⊢
  linarith

theorem tailCert_valid (N : ℕ) (hN : 1300 ≤ N) : (tailCert N).Valid := by
  have hN1 : 1 ≤ N := by omega
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · show (0 : ℝ) ≤ αA; unfold αA; norm_num
  · show (0 : ℝ) ≤ αB; unfold αB; norm_num
  · show (0 : ℝ) ≤ 0; exact le_rfl
  · intro r _; exact nu_nonneg r
  · intro r hr; exact idx_ok N hN r hr
  · intro r _; exact chat_nonneg r
  · intro r hr; exact chat_le_cN N hN r hr
  · intro k _
    have := uAt_ok N hN k
    exact ⟨this.1, by show uAt N k ≤ αA * par.cs; rw [par_cs']; exact this.2⟩
  · intro k _
    have := ub_ok (((k : ℝ) + 1) / N)
    exact ⟨this.1, by show ub (((k : ℝ) + 1) / N) ≤ αB * par.chi; rw [par_chi']; exact this.2⟩
  · show 0 ≤ (αA + αB) * par.gt - (1 - par.c42) * ∑ k ∈ range N, uAt N k / ((N : ℝ) - k)
    rw [par_gt', par_c42']; exact CB_ok N hN
  · exact Mt_nonpos
  · intro s hs; exact M_le_aux N hN s hs
  · exact margin_ok N hN

end

end Tail

/-- the tail `N ≥ 1300` of `DualCerts` (Blueprint 4.3) -/
theorem dualCertsTail_proof : ∀ N : ℕ, 1300 ≤ N → ∃ C : Cert par N, C.Valid :=
  fun N hN => ⟨Tail.tailCert N, Tail.tailCert_valid N hN⟩

end UCFormal
