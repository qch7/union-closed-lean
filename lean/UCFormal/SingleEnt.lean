module

public import Mathlib
public import UCFormal.Statements
public import UCFormal.Entropy
public import UCFormal.Numerics
public import UCFormal.HbBound
public import UCFormal.Chain
public import UCFormal.Thm46
public import UCFormal.EntropySubmod
public import UCFormal.Params
import all Mathlib.Analysis.SpecialFunctions.BinaryEntropy

@[expose] public section

/-!
# Blueprint L3.1(1):  `h_k ≤ h(p_lim) < H_max`

* `jointEnt F {e} = hb (freq F e)` (single-coordinate entropy is the binary entropy of the frequency);
* `condAvg_le_of_single`: for a submodular `f`, `condAvg f T k ≤ sup_e f {e}`;
* `condAvg_le_Hmax` using monotonicity of `h` on `[0,1/2]` (Mathlib) and the numerical fact `HbBound`.
No `sorry`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

lemma inter_single_iff (A B : Finset (Fin n)) (e : Fin n) :
    B ∩ {e} = A ∩ {e} ↔ (e ∈ B ↔ e ∈ A) := by
  constructor
  · intro h
    have := Finset.ext_iff.mp h e
    simpa using this
  · intro h
    ext x
    simp only [Finset.mem_inter, Finset.mem_singleton]
    constructor
    · rintro ⟨hB, rfl⟩; exact ⟨h.mp hB, rfl⟩
    · rintro ⟨hA, rfl⟩; exact ⟨h.mpr hA, rfl⟩

lemma hb_eq (x : ℝ) : hb x = Real.binEntropy x / Real.log 2 := by
  unfold hb Real.binEntropy
  rw [Real.log_inv, Real.log_inv]
  simp only [Real.logb]
  ring

lemma Ent_single {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (e : Fin n) :
    Ent F {e} = Real.binEntropy (freq F e) := by
  have hN : (0 : ℝ) < F.card := by exact_mod_cast hF.card_pos
  have hcard := Finset.card_filter_add_card_filter_not (s := F) (fun A => e ∈ A)
  unfold Ent freq
  set m := (F.filter (fun A => e ∈ A)).card with hm
  set m' := (F.filter (fun A => ¬ e ∈ A)).card with hm'
  have hcls1 : ∀ A ∈ F.filter (fun A => e ∈ A), cls F {e} A = m := by
    intro A hA
    have hAe := (Finset.mem_filter.mp hA).2
    unfold cls
    congr 1
    apply Finset.filter_congr
    intro B _
    rw [inter_single_iff]
    simp [hAe]
  have hcls2 : ∀ A ∈ F.filter (fun A => ¬ e ∈ A), cls F {e} A = m' := by
    intro A hA
    have hAe := (Finset.mem_filter.mp hA).2
    unfold cls
    congr 1
    apply Finset.filter_congr
    intro B _
    rw [inter_single_iff]
    simp [hAe]
  have s1 : ∑ A ∈ F.filter (fun A => e ∈ A), Real.log ((F.card : ℝ) / cls F {e} A)
      = m * Real.log ((F.card : ℝ) / m) := by
    calc _ = ∑ A ∈ F.filter (fun A => e ∈ A), Real.log ((F.card : ℝ) / m) :=
          Finset.sum_congr rfl (fun A hA => by rw [hcls1 A hA])
      _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]
  have s2 : ∑ A ∈ F.filter (fun A => ¬ e ∈ A), Real.log ((F.card : ℝ) / cls F {e} A)
      = m' * Real.log ((F.card : ℝ) / m') := by
    calc _ = ∑ A ∈ F.filter (fun A => ¬ e ∈ A), Real.log ((F.card : ℝ) / m') :=
          Finset.sum_congr rfl (fun A hA => by rw [hcls2 A hA])
      _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]
  rw [← Finset.sum_filter_add_sum_filter_not F (fun A => e ∈ A), s1, s2]
  have hsum : (m : ℝ) + m' = F.card := by exact_mod_cast hcard
  have e1 : (1 : ℝ) - m / F.card = m' / F.card := by
    field_simp
    linarith
  unfold Real.binEntropy
  rw [e1, inv_div, inv_div]
  field_simp

lemma jointEnt_single {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (e : Fin n) :
    jointEnt F {e} = hb (freq F e) := by
  unfold jointEnt
  rw [Ent_single hF, hb_eq]

lemma condAvg_le_of_single {ι : Type*} [DecidableEq ι] {f : Finset ι → ℝ} (hf : Submod f) (T : Finset ι)
    {k : ℕ} (hk : k < T.card) {c : ℝ} (hc : ∀ e, f {e} ≤ c) : condAvg f T k ≤ c := by
  unfold condAvg
  have hN0 : (0 : ℝ) < (T.card : ℝ) - k := by
    have : (k : ℝ) < T.card := by exact_mod_cast hk
    linarith
  have hC : (0 : ℝ) < (T.card.choose k : ℝ) := by exact_mod_cast Nat.choose_pos hk.le
  rw [div_le_iff₀ (mul_pos hC hN0)]
  have hS : ∀ S ∈ T.powersetCard k, ∑ e ∈ T \ S, (f (insert e S) - f S) ≤ ((T.card : ℝ) - k) * c := by
    intro S hS
    have hST := Finset.mem_powersetCard.mp hS
    have hk' : k ≤ T.card := hST.2 ▸ Finset.card_le_card hST.1
    calc ∑ e ∈ T \ S, (f (insert e S) - f S) ≤ ∑ _e ∈ T \ S, c := by
          apply Finset.sum_le_sum; intro e _
          have h := hf.submod e (Finset.empty_subset S)
          rw [Finset.insert_empty, hf.empty] at h
          have := hc e
          linarith
      _ = ((T.card : ℝ) - k) * c := by
          rw [Finset.sum_const, Finset.card_sdiff_of_subset hST.1, hST.2, nsmul_eq_mul, Nat.cast_sub hk']
  calc ∑ S ∈ T.powersetCard k, ∑ e ∈ T \ S, (f (insert e S) - f S)
      ≤ ∑ _S ∈ T.powersetCard k, ((T.card : ℝ) - k) * c := Finset.sum_le_sum hS
    _ = c * ((T.card.choose k : ℝ) * ((T.card : ℝ) - k)) := by
      rw [Finset.sum_const, Finset.card_powersetCard, nsmul_eq_mul]; ring

lemma jointEnt_single_le {F : Finset (Finset (Fin n))} (hF : F.Nonempty)
    (hlim : ∀ i, freq F i ≤ 19159 / 50000) (e : Fin n) : jointEnt F {e} ≤ par.Hmax := by
  have hH : par.Hmax = 480129 / 500000 := rfl
  rw [jointEnt_single hF, hb_eq, hH]
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  rw [div_le_iff₀ hl2]
  have h0 : 0 ≤ freq F e := by unfold freq; positivity
  have hmono : Real.binEntropy (freq F e) ≤ Real.binEntropy (19159 / 50000) := by
    apply Real.binEntropy_strictMonoOn.monotoneOn
    · exact ⟨h0, by have := hlim e; norm_num at this ⊢; linarith⟩
    · exact ⟨by norm_num, by norm_num⟩
    · exact hlim e
  exact (hmono.trans binEntropy_lim_lt.le)

/-- **Blueprint L3.1(1).** -/
theorem condAvg_le_Hmax {F : Finset (Finset (Fin n))} (hF : F.Nonempty)
    (hlim : ∀ i, freq F i ≤ 19159 / 50000) (T : Finset (Fin n)) {k : ℕ} (hk : k < T.card) :
    condAvg (jointEnt F) T k ≤ par.Hmax :=
  condAvg_le_of_single (submod_jointEnt hF) T hk (jointEnt_single_le hF hlim)

end UCFormal
