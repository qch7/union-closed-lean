module

public import Mathlib
public import UCFormal.Fibre
public import UCFormal.OrdAvg
public import UCFormal.Thm46Ent

@[expose] public section

/-!
# Theorem 47 for the real entropy   (Theorems_46_47 §2)

`prefix_ineq`: for every `S ⊆ T'`,
   `(c42 − t0)(H(T') − H(S)) − (1 − c42)(H(univ) − H(T')) ≤ Σ_{e ∈ T'\S} qTerm t0 S e`,
obtained by applying `thm42_core` to every fibre `{B ∈ F | B ∩ S = a}` along an ordering with prefixes `S ⊆ T'`.
Averaging over `S ∈ C(T',k)` gives `thm47_entropy`.   No `sorry`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

lemma tele_Ico (φ : ℕ → ℝ) {a b : ℕ} (h : a ≤ b) :
    ∑ m ∈ Finset.Ico a b, (φ (m + 1) - φ m) = φ b - φ a := by
  have t1 : ∑ m ∈ Finset.range a, (φ (m + 1) - φ m) + ∑ m ∈ Finset.Ico a b, (φ (m + 1) - φ m)
      = ∑ m ∈ Finset.range b, (φ (m + 1) - φ m) :=
    Finset.sum_range_add_sum_Ico (fun m => φ (m + 1) - φ m) h
  have t2 : ∑ m ∈ Finset.range a, (φ (m + 1) - φ m) = φ a - φ 0 := Finset.sum_range_sub φ a
  have t3 : ∑ m ∈ Finset.range b, (φ (m + 1) - φ m) = φ b - φ 0 := Finset.sum_range_sub φ b
  linarith

lemma ordering_diff {j : ℕ → Fin n} (hj : Set.InjOn j (Finset.range n : Set ℕ)) {k0 N : ℕ}
    (hN : N ≤ n) : (Finset.Ico k0 N).image j = T j N \ T j k0 := by
  ext x
  simp only [Finset.mem_image, Finset.mem_Ico, Finset.mem_sdiff, T, Finset.mem_range]
  constructor
  · rintro ⟨m, ⟨h1, h2⟩, rfl⟩
    refine ⟨⟨m, h2, rfl⟩, ?_⟩
    rintro ⟨i, hi, hij⟩
    have := hj (by simp; omega : i ∈ (Finset.range n : Set ℕ)) (by simp; omega : m ∈ (Finset.range n : Set ℕ)) hij
    omega
  · rintro ⟨⟨m, hm, rfl⟩, hnot⟩
    refine ⟨m, ⟨?_, hm⟩, rfl⟩
    by_contra h
    exact hnot ⟨m, by omega, rfl⟩

theorem prefix_ineq [Nonempty (Fin n)] (hF42 : F42Nonneg) {F : Finset (Finset (Fin n))} (hF : F.Nonempty)
    (hU : UnionClosed F) {S T' : Finset (Fin n)} (hST : S ⊆ T') :
    (par.c42 - par.t0) * (jointEnt F T' - jointEnt F S)
        - (1 - par.c42) * (jointEnt F Finset.univ - jointEnt F T')
      ≤ ∑ e ∈ T' \ S, qTerm F par.t0 S e := by
  obtain ⟨j, hj0, hS, hT, hu⟩ := exists_order_chain S T' hST
  have hj : Set.InjOn j (Finset.range n : Set ℕ) := by simpa using hj0
  have hu' : T j n = Finset.univ := by simpa using hu
  have hk0N : S.card ≤ T'.card := Finset.card_le_card hST
  have hNn : T'.card ≤ n := by
    have := Finset.card_le_univ T'; simpa using this
  have hk0n : S.card ≤ n := le_trans hk0N hNn
  -- the per-fibre inequality
  have hclaim : ∀ a : Finset (Fin n),
      pr F S a * ((par.c42 - par.t0) * jointEnt (fib F S a) T'
          - (1 - par.c42) * (jointEnt (fib F S a) Finset.univ - jointEnt (fib F S a) T'))
        ≤ pr F S a * ∑ m ∈ Finset.Ico S.card T'.card,
            (max (xr F S (j m) a - par.t0) 0 * hb (xr F S (j m) a)) := by
    intro a
    by_cases hc : cnt F S a = 0
    · have : pr F S a = 0 := by simp [pr, hc]
      rw [this]; simp
    · apply mul_le_mul_of_nonneg_left _ (pr_nonneg _ _ _)
      have hGne : (fib F S a).Nonempty :=
        Finset.card_pos.mp (by rw [card_fib]; exact Nat.pos_of_ne_zero hc)
      have h42 := thm42_core hF42 hGne (fib_union hU S a) hj
      have hsub := submod_jointEnt hGne
      obtain ⟨p, hp⟩ : ∃ p : ℕ → ℝ, ∀ m, p m = freq (fib F S a) (j m) := ⟨_, fun _ => rfl⟩
      obtain ⟨D, hD⟩ : ∃ D : ℕ → ℝ, ∀ m,
          D m = jointEnt (fib F S a) (T j (m + 1)) - jointEnt (fib F S a) (T j m) := ⟨_, fun _ => rfl⟩
      have h42' : par.c42 * jointEnt (fib F S a) Finset.univ ≤ ∑ m ∈ Finset.range n, p m * D m := by
        have : ∑ m ∈ Finset.range n, p m * D m
            = ∑ m ∈ Finset.range n, freq (fib F S a) (j m)
              * (jointEnt (fib F S a) (T j (m + 1)) - jointEnt (fib F S a) (T j m)) :=
          Finset.sum_congr rfl (fun m _ => by rw [hp, hD])
        rw [this]; exact h42
      have hfe0 : ∀ m ≤ S.card, jointEnt (fib F S a) (T j m) = 0 := by
        intro m hm
        apply jointEnt_fib_sub
        rw [← hS]; exact T_mono j hm
      have hD0 : ∀ m < S.card, D m = 0 := by
        intro m hm
        rw [hD, hfe0 m hm.le, hfe0 (m + 1) hm]; ring
      have hDnn : ∀ m, 0 ≤ D m := by
        intro m
        rw [hD]
        have := hsub.mono (T_mono j (Nat.le_succ m))
        linarith
      have hDle : ∀ m, D m ≤ hb (p m) := by
        intro m
        rw [hD, hp]
        have h1 := hsub.submod (j m) (Finset.empty_subset (T j m))
        rw [Finset.insert_empty, hsub.empty, sub_zero] at h1
        rw [T_succ, ← jointEnt_single hGne (j m)]
        exact h1
      have hp1 : ∀ m, p m ≤ 1 := fun m => by rw [hp]; exact freq_le_one _
      -- split the sum
      have hsplit1 : ∑ m ∈ Finset.range S.card, p m * D m + ∑ m ∈ Finset.Ico S.card n, p m * D m
          = ∑ m ∈ Finset.range n, p m * D m :=
        Finset.sum_range_add_sum_Ico (fun m => p m * D m) hk0n
      have hz : ∑ m ∈ Finset.range S.card, p m * D m = 0 :=
        Finset.sum_eq_zero (fun m hm => by rw [hD0 m (Finset.mem_range.mp hm)]; ring)
      have hsplit2 : ∑ m ∈ Finset.Ico S.card T'.card, p m * D m
          + ∑ m ∈ Finset.Ico T'.card n, p m * D m = ∑ m ∈ Finset.Ico S.card n, p m * D m :=
        Finset.sum_Ico_consecutive (fun m => p m * D m) hk0N hNn
      have htail : ∑ m ∈ Finset.Ico T'.card n, p m * D m ≤ ∑ m ∈ Finset.Ico T'.card n, D m := by
        apply Finset.sum_le_sum; intro m _
        have := mul_le_mul_of_nonneg_right (hp1 m) (hDnn m)
        linarith
      have tD1 : ∑ m ∈ Finset.Ico S.card T'.card, D m
          = jointEnt (fib F S a) T' - 0 := by
        have := tele_Ico (fun m => jointEnt (fib F S a) (T j m)) hk0N
        have e : ∑ m ∈ Finset.Ico S.card T'.card, D m
            = ∑ m ∈ Finset.Ico S.card T'.card,
              (jointEnt (fib F S a) (T j (m + 1)) - jointEnt (fib F S a) (T j m)) :=
          Finset.sum_congr rfl (fun m _ => hD m)
        rw [e, this, hT, hfe0 _ le_rfl]
      have tD2 : ∑ m ∈ Finset.Ico T'.card n, D m
          = jointEnt (fib F S a) Finset.univ - jointEnt (fib F S a) T' := by
        have := tele_Ico (fun m => jointEnt (fib F S a) (T j m)) hNn
        have e : ∑ m ∈ Finset.Ico T'.card n, D m
            = ∑ m ∈ Finset.Ico T'.card n,
              (jointEnt (fib F S a) (T j (m + 1)) - jointEnt (fib F S a) (T j m)) :=
          Finset.sum_congr rfl (fun m _ => hD m)
        rw [e, this, hT, hu']
      -- the pointwise hinge bound
      have hterm : ∀ m, (p m - par.t0) * D m ≤ max (p m - par.t0) 0 * hb (p m) := by
        intro m
        calc (p m - par.t0) * D m ≤ max (p m - par.t0) 0 * D m :=
              mul_le_mul_of_nonneg_right (le_max_left _ _) (hDnn m)
          _ ≤ max (p m - par.t0) 0 * hb (p m) :=
              mul_le_mul_of_nonneg_left (hDle m) (le_max_right _ _)
      have hsumh : ∑ m ∈ Finset.Ico S.card T'.card, (p m - par.t0) * D m
          ≤ ∑ m ∈ Finset.Ico S.card T'.card, max (p m - par.t0) 0 * hb (p m) :=
        Finset.sum_le_sum (fun m _ => hterm m)
      have hsumh2 : ∑ m ∈ Finset.Ico S.card T'.card, (p m - par.t0) * D m
          = ∑ m ∈ Finset.Ico S.card T'.card, p m * D m
            - par.t0 * ∑ m ∈ Finset.Ico S.card T'.card, D m := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        apply Finset.sum_congr rfl; intro m _; ring
      have hconv : ∑ m ∈ Finset.Ico S.card T'.card,
            (max (xr F S (j m) a - par.t0) 0 * hb (xr F S (j m) a))
          = ∑ m ∈ Finset.Ico S.card T'.card, max (p m - par.t0) 0 * hb (p m) :=
        Finset.sum_congr rfl (fun m _ => by rw [hp, freq_fib])
      rw [hconv]
      have hc42 : par.c42 = 382885259 / 1000000000 := rfl
      have ht0 : par.t0 = 83 / 250 := rfl
      nlinarith [hsumh, hsumh2, hsplit1, hz, hsplit2, htail, tD1, tD2, h42']
  -- sum over the fibres
  have hsum := Finset.sum_le_sum (fun a (_ : a ∈ (Finset.univ : Finset (Finset (Fin n)))) => hclaim a)
  have hpr1 : ∑ a : Finset (Fin n), pr F S a = 1 := pr_sum hF S
  have hcT := chain_bits (F := F) hF hST
  have hcU := chain_bits (F := F) hF (Finset.subset_univ S)
  have hL : ∑ a : Finset (Fin n), pr F S a * ((par.c42 - par.t0) * jointEnt (fib F S a) T'
          - (1 - par.c42) * (jointEnt (fib F S a) Finset.univ - jointEnt (fib F S a) T'))
      = (par.c42 - par.t0) * (jointEnt F T' - jointEnt F S)
        - (1 - par.c42) * ((jointEnt F Finset.univ - jointEnt F S) - (jointEnt F T' - jointEnt F S)) := by
    rw [← hcT, ← hcU]
    have e : ∀ a : Finset (Fin n), pr F S a * ((par.c42 - par.t0) * jointEnt (fib F S a) T'
          - (1 - par.c42) * (jointEnt (fib F S a) Finset.univ - jointEnt (fib F S a) T'))
        = (par.c42 - par.t0) * (pr F S a * jointEnt (fib F S a) T')
          - (1 - par.c42) * (pr F S a * jointEnt (fib F S a) Finset.univ)
          + (1 - par.c42) * (pr F S a * jointEnt (fib F S a) T') := by intro a; ring
    simp only [e, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    ring
  have hR : ∑ a : Finset (Fin n), pr F S a * ∑ m ∈ Finset.Ico S.card T'.card,
        (max (xr F S (j m) a - par.t0) 0 * hb (xr F S (j m) a))
      = ∑ m ∈ Finset.Ico S.card T'.card, qTerm F par.t0 S (j m) := by
    simp only [qTerm_eq hF, Finset.mul_sum]
    exact Finset.sum_comm
  have hre : ∑ m ∈ Finset.Ico S.card T'.card, qTerm F par.t0 S (j m)
      = ∑ e ∈ T' \ S, qTerm F par.t0 S e := by
    have h := ordering_diff hj (k0 := S.card) hNn
    rw [hT, hS] at h
    rw [← h, Finset.sum_image]
    intro x hx y hy hxy
    exact hj (by simp at hx ⊢; omega) (by simp at hy ⊢; omega) hxy
  rw [hL, hR, hre] at hsum
  linarith

/-- **Theorem 47** (entropy form). -/
theorem thm47_entropy (hF42 : F42Nonneg) {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (hU : UnionClosed F)
    (T' : Finset (Fin n)) {k : ℕ} (hk : k < T'.card) :
    (par.c42 - par.t0) / ((T'.card : ℝ) - k) * ∑ i ∈ Ico k T'.card, condAvg (jointEnt F) T' i
      - (1 - par.c42) * T'.card / ((T'.card : ℝ) - k) * ((jointEnt F univ - jointEnt F T') / T'.card)
      ≤ qAvg F par.t0 T' k := by
  have : Nonempty (Fin n) := by
    obtain ⟨x, _⟩ := Finset.card_pos.mp (by omega : 0 < T'.card)
    exact ⟨x⟩
  have hsub := submod_jointEnt hF
  set N := T'.card with hNdef
  have hNk : (0 : ℝ) < (N : ℝ) - k := by
    have : (k : ℝ) < N := by exact_mod_cast hk
    linarith
  have hC : (0 : ℝ) < (N.choose k : ℝ) := by exact_mod_cast Nat.choose_pos hk.le
  have hNpos : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  -- sum over S ∈ C(T',k) of the prefix inequality
  have hS : ∑ S ∈ T'.powersetCard k, ((par.c42 - par.t0) * (jointEnt F T' - jointEnt F S)
        - (1 - par.c42) * (jointEnt F Finset.univ - jointEnt F T'))
      ≤ ∑ S ∈ T'.powersetCard k, ∑ e ∈ T' \ S, qTerm F par.t0 S e := by
    apply Finset.sum_le_sum; intro S hS
    exact prefix_ineq hF42 hF hU (Finset.mem_powersetCard.mp hS).1
  have hcardC : (T'.powersetCard k).card = N.choose k := Finset.card_powersetCard k T'
  have hL : ∑ S ∈ T'.powersetCard k, ((par.c42 - par.t0) * (jointEnt F T' - jointEnt F S)
        - (1 - par.c42) * (jointEnt F Finset.univ - jointEnt F T'))
      = (par.c42 - par.t0) * ((N.choose k : ℝ) * jointEnt F T' - ∑ S ∈ T'.powersetCard k, jointEnt F S)
        - (1 - par.c42) * ((N.choose k : ℝ) * (jointEnt F Finset.univ - jointEnt F T')) := by
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const, hcardC,
      Finset.sum_const, hcardC]
    simp only [nsmul_eq_mul]
    ring
  rw [hL] at hS
  -- the averages
  have hAvg : avgSub (jointEnt F) T' k = (∑ S ∈ T'.powersetCard k, jointEnt F S) / (N.choose k : ℝ) := rfl
  have hAvg2 : avgSub (jointEnt F) T' k = ∑ i ∈ range k, condAvg (jointEnt F) T' i :=
    avgSub_eq_sum (jointEnt F) hsub.empty T' k hk.le
  have hTot : ∑ i ∈ range N, condAvg (jointEnt F) T' i = jointEnt F T' := sum_condAvg hF T'
  have hIco : ∑ i ∈ Ico k N, condAvg (jointEnt F) T' i
      = jointEnt F T' - (∑ S ∈ T'.powersetCard k, jointEnt F S) / (N.choose k : ℝ) := by
    have := Finset.sum_range_add_sum_Ico (fun i => condAvg (jointEnt F) T' i) hk.le
    rw [← hAvg, hAvg2]
    linarith
  rw [hIco]
  unfold qAvg
  set X := ∑ S ∈ T'.powersetCard k, jointEnt F S
  set Q := ∑ S ∈ T'.powersetCard k, ∑ e ∈ T' \ S, qTerm F par.t0 S e
  have key : (par.c42 - par.t0) / ((N : ℝ) - k) * (jointEnt F T' - X / (N.choose k : ℝ))
        - (1 - par.c42) * N / ((N : ℝ) - k) * ((jointEnt F Finset.univ - jointEnt F T') / N)
      = ((par.c42 - par.t0) * ((N.choose k : ℝ) * jointEnt F T' - X)
          - (1 - par.c42) * ((N.choose k : ℝ) * (jointEnt F Finset.univ - jointEnt F T')))
        / ((N.choose k : ℝ) * ((N : ℝ) - k)) := by
    field_simp
  rw [key]
  exact div_le_div_of_nonneg_right hS (mul_pos hC hNk).le

end UCFormal
