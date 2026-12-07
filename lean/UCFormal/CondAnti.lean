module

public import Mathlib
public import UCFormal.Thm46
public import UCFormal.Chain

@[expose] public section

/-!
# `h_k` is nonincreasing in `k` (Blueprint L3.1(2))

For a submodular `f`, the average marginal gain `condAvg f T k` is antitone in `k`.
Proof: reindex `Σ_{S∈C(T,k)} Σ_{e∈T\S} g(S,e) = Σ_{e∈T} Σ_{S∈C(T\e,k)} g(S,e)`; for fixed `e` the function
`S ↦ g(S,e)` is antitone, so `(k+1) Σ_{C(T\e,k+1)} ≤ (|T|-1-k) Σ_{C(T\e,k)}` (via `sum_pairs`).  No `sorry`.
-/

open Finset

namespace UCFormal

variable {ι : Type*} [DecidableEq ι]

/-- reindex `(S, e ∉ S)` as `(e, S ⊆ T.erase e)` -/
lemma sum_sum_erase (φ : Finset ι → ι → ℝ) (T : Finset ι) (k : ℕ) :
    ∑ S ∈ T.powersetCard k, ∑ e ∈ T \ S, φ S e
      = ∑ e ∈ T, ∑ S ∈ (T.erase e).powersetCard k, φ S e := by
  apply Finset.sum_comm' (s := T.powersetCard k) (t := fun S => T \ S) (t' := T)
    (s' := fun e => (T.erase e).powersetCard k) (f := φ)
  intro S e
  simp only [Finset.mem_sdiff, Finset.mem_powersetCard]
  constructor
  · rintro ⟨⟨hST, hc⟩, heT, heS⟩
    refine ⟨⟨fun x hx => Finset.mem_erase.mpr ⟨fun h => heS (h ▸ hx), hST hx⟩, hc⟩, heT⟩
  · rintro ⟨⟨hsub, hc⟩, heT⟩
    refine ⟨⟨fun x hx => Finset.mem_of_mem_erase (hsub hx), hc⟩, heT, fun heS => ?_⟩
    have := hsub heS
    simp at this

/-- `φ` decreases when an element is inserted: `(k+1) Σ_{C(k+1)} φ ≤ (|T'|-k) Σ_{C(k)} φ`. -/
lemma sum_anti_step (φ : Finset ι → ℝ) (T' : Finset ι) (k : ℕ)
    (hφ : ∀ S ⊆ T', ∀ x ∈ T', x ∉ S → φ (insert x S) ≤ φ S) :
    ((k : ℝ) + 1) * ∑ R ∈ T'.powersetCard (k + 1), φ R
      ≤ ((T'.card : ℝ) - k) * ∑ S ∈ T'.powersetCard k, φ S := by
  rw [← sum_pairs φ T' k, Finset.mul_sum]
  calc ∑ S ∈ T'.powersetCard k, ∑ e ∈ T' \ S, φ (insert e S)
      ≤ ∑ S ∈ T'.powersetCard k, ∑ e ∈ T' \ S, φ S := by
        apply Finset.sum_le_sum; intro S hS
        have hST := Finset.mem_powersetCard.mp hS
        apply Finset.sum_le_sum; intro e he
        rw [Finset.mem_sdiff] at he
        exact hφ S hST.1 e he.1 he.2
    _ = ∑ S ∈ T'.powersetCard k, ((T'.card : ℝ) - k) * φ S := by
        apply Finset.sum_congr rfl; intro S hS
        have hST := Finset.mem_powersetCard.mp hS
        have hk : k ≤ T'.card := hST.2 ▸ Finset.card_le_card hST.1
        rw [Finset.sum_const, Finset.card_sdiff_of_subset hST.1, hST.2, nsmul_eq_mul, Nat.cast_sub hk]

variable {f : Finset ι → ℝ}

/-- **Blueprint L3.1(2).** -/
theorem condAvg_antitone (hf : Submod f) (T : Finset ι) {k : ℕ} (hk : k + 1 < T.card) :
    condAvg f T (k + 1) ≤ condAvg f T k := by
  have hper : ∀ e ∈ T, ((k : ℝ) + 1) * ∑ S ∈ (T.erase e).powersetCard (k + 1), (f (insert e S) - f S)
      ≤ ((T.card : ℝ) - 1 - k) * ∑ S ∈ (T.erase e).powersetCard k, (f (insert e S) - f S) := by
    intro e he
    have h := sum_anti_step (fun S => f (insert e S) - f S) (T.erase e) k (by
      intro S _ x _ _
      have h2 := hf.submod x (S := S) (U := insert e S) (Finset.subset_insert e S)
      rw [Finset.insert_comm e x S]
      linarith)
    rw [Finset.card_erase_of_mem he, Nat.cast_sub (Finset.card_pos.mpr ⟨e, he⟩), Nat.cast_one] at h
    linarith
  have hsum : ((k : ℝ) + 1) * ∑ S ∈ T.powersetCard (k + 1), ∑ e ∈ T \ S, (f (insert e S) - f S)
      ≤ ((T.card : ℝ) - 1 - k) * ∑ S ∈ T.powersetCard k, ∑ e ∈ T \ S, (f (insert e S) - f S) := by
    rw [sum_sum_erase (fun S e => f (insert e S) - f S) T (k + 1),
      sum_sum_erase (fun S e => f (insert e S) - f S) T k, Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_le_sum hper
  have hN : (0 : ℝ) < (T.card : ℝ) - ((k + 1 : ℕ) : ℝ) := by
    have : ((k + 1 : ℕ) : ℝ) < T.card := by exact_mod_cast hk
    linarith
  have hN0 : (0 : ℝ) < (T.card : ℝ) - k := by
    have : (k : ℝ) < T.card := by exact_mod_cast (by omega : k < T.card)
    linarith
  have hc1 : (0 : ℝ) < (T.card.choose (k + 1) : ℝ) := by exact_mod_cast Nat.choose_pos hk.le
  have hc0 : (0 : ℝ) < (T.card.choose k : ℝ) := by exact_mod_cast Nat.choose_pos (by omega : k ≤ T.card)
  have hrel : (T.card.choose (k + 1) : ℝ) * ((k : ℝ) + 1)
      = (T.card.choose k : ℝ) * ((T.card : ℝ) - k) := by
    have := Nat.choose_succ_right_eq T.card k
    have e : ((T.card - k : ℕ) : ℝ) = (T.card : ℝ) - k := Nat.cast_sub (by omega)
    rw [← e]; exact_mod_cast this
  unfold condAvg
  rw [div_le_div_iff₀ (mul_pos hc1 hN) (mul_pos hc0 hN0), ← hrel]
  push_cast at hN ⊢
  have := mul_le_mul_of_nonneg_left hsum hc1.le
  nlinarith [this]

end UCFormal
