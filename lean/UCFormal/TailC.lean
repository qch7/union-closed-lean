module

public import UCFormal.TailDef

@[expose] public section

open Finset

namespace UCFormal
namespace Tail

theorem chat_nonneg (r : ℕ) : 0 ≤ chatT r := by
  unfold chatT; split <;> norm_num

theorem chat_le_one (r : ℕ) : chatT r ≤ 1 := by
  unfold chatT; split <;> norm_num

theorem nu_nonneg (r : ℕ) : 0 ≤ nuT r := by
  unfold nuT; split <;> norm_num

theorem idx_ok (N : ℕ) (hN : 1300 ≤ N) (r : ℕ) (hr : r < 6) :
    1 ≤ mT N r ∧ mT N r < N ∧ 1 ≤ kT N r ∧ kT N r < N := by
  interval_cases r <;> simp [mT, kT, cxT, cyT] <;> omega

lemma pow_core (N cy m : ℕ) (a b β : ℝ) (ha0 : 0 ≤ a) (hab : a ≤ b) (hβ0 : 0 < β) (hβ1 : β ≤ 1)
    (hm2r : (m : ℝ) ≤ (cy : ℝ) * ((N : ℝ) / 600)) (hb : b ^ 600 ≤ β ^ cy) :
    a ^ N ≤ β ^ m := by
  have hb0 : 0 ≤ b := ha0.trans hab
  have hexp : (0 : ℝ) ≤ (N : ℝ) / 600 := by positivity
  have step1 : a ^ N ≤ b ^ N := pow_le_pow_left₀ ha0 hab N
  have step2 : b ^ N = (b ^ 600) ^ ((N : ℝ) / 600) := by
    have e : (N : ℝ) = 600 * ((N : ℝ) / 600) := by ring
    rw [← Real.rpow_natCast b N, ← Real.rpow_natCast b 600, ← Real.rpow_mul hb0,
      Nat.cast_ofNat, ← e]
  have step3 : (b ^ 600) ^ ((N : ℝ) / 600) ≤ (β ^ cy) ^ ((N : ℝ) / 600) :=
    Real.rpow_le_rpow (pow_nonneg hb0 _) hb hexp
  have step4 : (β ^ cy) ^ ((N : ℝ) / 600) = β ^ ((cy : ℝ) * ((N : ℝ) / 600)) := by
    rw [← Real.rpow_natCast β cy, ← Real.rpow_mul hβ0.le]
  have step5 : β ^ ((cy : ℝ) * ((N : ℝ) / 600)) ≤ β ^ (m : ℝ) :=
    Real.rpow_le_rpow_of_exponent_ge hβ0 hβ1 hm2r
  rw [Real.rpow_natCast] at step5
  calc a ^ N ≤ b ^ N := step1
    _ = _ := step2
    _ ≤ _ := step3
    _ = _ := step4
    _ ≤ β ^ m := step5

lemma pow_facts (N cx cy k m : ℕ) (hN : 1300 ≤ N) (hcx : cx ≤ 600)
    (hk1 : cx * N < 600 * (k + 1)) (hk2 : k ≤ N) (hm2 : m * 600 ≤ cy * N) :
    0 ≤ 1 - (k : ℝ) / N ∧ 1 - (k : ℝ) / N ≤ 1 - (cx : ℝ) / 600 + 1 / 1300 ∧
      (m : ℝ) ≤ (cy : ℝ) * ((N : ℝ) / 600) := by
  have hNr : (1300 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hk1r : (cx : ℝ) * N < 600 * ((k : ℝ) + 1) := by exact_mod_cast hk1
  have hk2r : (k : ℝ) ≤ N := by exact_mod_cast hk2
  have hm2r : (m : ℝ) * 600 ≤ (cy : ℝ) * N := by exact_mod_cast hm2
  refine ⟨?_, ?_, ?_⟩
  · rw [sub_nonneg, div_le_one hNpos]; exact hk2r
  · have h2 : (cx : ℝ) / 600 - 1 / N ≤ (k : ℝ) / N := by
      rw [div_sub_div _ _ (by norm_num) hNpos.ne', div_le_div_iff₀ (by positivity) hNpos]
      nlinarith
    have h3 : 1 / (N : ℝ) ≤ 1 / 1300 := one_div_le_one_div_of_le (by norm_num) hNr
    linarith
  · linarith

/-- generic power comparison -/
lemma pow_gen (N cx cy : ℕ) (c : ℝ) (hN : 1300 ≤ N) (hcx : cx ≤ 600) (hc0 : 0 ≤ c)
    (hc1 : c < 1)
    (hb : (1 - (cx : ℝ) / 600 + 1 / 1300) ^ 600 ≤ (1 - c) ^ cy) :
    (1 - ((cx * N / 600 : ℕ) : ℝ) / N) ^ N ≤ (1 - c) ^ (cy * N / 600 : ℕ) := by
  obtain ⟨f1, f2, f3⟩ := pow_facts N cx cy (cx * N / 600) (cy * N / 600) hN hcx
    (by omega) (by have := Nat.mul_le_mul_right N hcx; omega) (by omega)
  exact pow_core N cy _ _ _ _ f1 f2 (sub_pos.mpr hc1) (sub_le_self 1 hc0) f3 hb
set_option exponentiation.threshold 1000 in
theorem chat_le_cN (N : ℕ) (hN : 1300 ≤ N) (r : ℕ) (hr : r < 6) :
    chatT r ≤ UCFormal.cN N (mT N r) (kT N r) := by
  obtain ⟨h1, h2, h3, h4⟩ := idx_ok N hN r hr
  refine c_le_cN (by omega) h1 h4.le (chat_le_one r) ?_
  unfold mT kT
  interval_cases r
  · exact pow_gen N 221 184 _ hN (by norm_num) (by norm_num [chatT]) (by norm_num [chatT])
      (by norm_num [chatT])
  · exact pow_gen N 233 196 _ hN (by norm_num) (by norm_num [chatT]) (by norm_num [chatT])
      (by norm_num [chatT])
  · exact pow_gen N 245 208 _ hN (by norm_num) (by norm_num [chatT]) (by norm_num [chatT])
      (by norm_num [chatT])
  · exact pow_gen N 245 221 _ hN (by norm_num) (by norm_num [chatT]) (by norm_num [chatT])
      (by norm_num [chatT])
  · exact pow_gen N 257 233 _ hN (by norm_num) (by norm_num [chatT]) (by norm_num [chatT])
      (by norm_num [chatT])
  · exact pow_gen N 269 245 _ hN (by norm_num) (by norm_num [chatT]) (by norm_num [chatT])
      (by norm_num [chatT])

lemma sum_ite_lt (s m : ℕ) (c : ℝ) :
    ∑ j ∈ range (s + 1), (if j < m then c else 0) = (min (s + 1) m : ℕ) * c := by
  have : (range (s + 1)).filter (fun j => j < m) = range (min (s + 1) m) := by
    ext j; simp only [mem_filter, mem_range, lt_min_iff]
  rw [← Finset.sum_filter, this]
  simp

lemma nwf_term (N : ℕ) (hN : 1300 ≤ N) (s r : ℕ) (hr : r < 6) :
    nuT r * chatT r * (min (((s : ℝ) + 1) / N) (yT r) - 1 / N)
      ≤ (1 / (N : ℝ)) * ∑ j ∈ range (s + 1), (if j < mT N r then nuT r * chatT r else 0) := by
  have hNr : (1300 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hc : 0 ≤ nuT r * chatT r := mul_nonneg (nu_nonneg r) (chat_nonneg r)
  rw [sum_ite_lt, ← mul_assoc]
  have hm : (cyT r : ℝ) * N < 600 * ((mT N r : ℝ) + 1) := by
    have : cyT r * N < 600 * (mT N r + 1) := by unfold mT; omega
    exact_mod_cast this
  have key : min (((s : ℝ) + 1) / N) (yT r) - 1 / N ≤ (1 / (N : ℝ)) * (min (s + 1) (mT N r) : ℕ) := by
    rw [Nat.cast_min]
    push_cast
    rw [mul_min_of_nonneg _ _ (by positivity)]
    apply le_min
    · have : min (((s : ℝ) + 1) / N) (yT r) ≤ ((s : ℝ) + 1) / N := min_le_left _ _
      have : 0 ≤ 1 / (N : ℝ) := by positivity
      calc _ ≤ ((s : ℝ) + 1) / N := by linarith
        _ = _ := by ring
    · have h1 : min (((s : ℝ) + 1) / N) (yT r) ≤ yT r := min_le_right _ _
      have h2 : yT r - 1 / N ≤ 1 / (N : ℝ) * (mT N r : ℝ) := by
        unfold yT
        rw [div_sub_div _ _ (by norm_num) hNpos.ne']
        have : (1 / (N : ℝ)) * (mT N r : ℝ) = (mT N r : ℝ) / N := by ring
        rw [this, div_le_div_iff₀ (by positivity) hNpos]
        nlinarith
      linarith
  calc nuT r * chatT r * (min (((s : ℝ) + 1) / N) (yT r) - 1 / N)
      ≤ nuT r * chatT r * ((1 / (N : ℝ)) * (min (s + 1) (mT N r) : ℕ)) :=
        mul_le_mul_of_nonneg_left key hc
    _ = _ := by ring

theorem nwf_lower (N : ℕ) (hN : 1300 ≤ N) (s : ℕ) (hs : s < N) :
    ∑ r ∈ range 6, nuT r * chatT r * (min (((s : ℝ) + 1) / N) (yT r) - 1 / N)
      ≤ (1 / (N : ℝ)) * ∑ j ∈ range (s + 1), ∑ r ∈ range 6,
          (if j < mT N r then nuT r * chatT r else 0) := by
  rw [Finset.sum_comm, Finset.mul_sum]
  exact Finset.sum_le_sum (fun r hr => nwf_term N hN s r (mem_range.mp hr))

end Tail
end UCFormal
