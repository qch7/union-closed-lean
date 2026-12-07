module

public import Mathlib

@[expose] public section

/-!
# Theorem 46 (random-subset Bernoulli–NWF greedy theorem), abstract form

We prove it for an arbitrary normalised, monotone, submodular set function `f`
(for the application, `f S = H(A_S)`; the Shannon facts are NOT assumed here beyond
these three properties).

Informal statement.  Let `T = {j_0, …, j_{N-1}}` be produced by a greedy rule:
at step `s` the element `j_s` maximises the marginal gain `f(insert x T_s) - f T_s`
among the elements of `T \ T_s`, and that gain exceeds `δ`.  Let `F_m` be the average
of `f R` over all `m`-subsets `R ⊆ T`.  Then for `1 ≤ m ≤ N`, `0 ≤ k ≤ N`:

  (1 - (1 - k/N)^(N/m)) * F_m + (N - k) * δ  ≤  f T.
-/

open Finset

namespace UCFormal

variable {ι : Type*} [DecidableEq ι]

/-- Normalised, monotone, submodular set function. -/
structure Submod (f : Finset ι → ℝ) : Prop where
  empty : f ∅ = 0
  mono : ∀ ⦃S U : Finset ι⦄, S ⊆ U → f S ≤ f U
  submod : ∀ ⦃S U : Finset ι⦄ (j : ι), S ⊆ U → f (insert j U) - f U ≤ f (insert j S) - f S

variable {f : Finset ι → ℝ}

lemma Submod.nonneg (hf : Submod f) (S : Finset ι) : 0 ≤ f S := by
  have := hf.mono (Finset.empty_subset S)
  rw [hf.empty] at this
  exact this

/-- `f(S ∪ A) - f S ≤ Σ_{x ∈ A} (f(S ∪ {x}) - f S)`. -/
lemma Submod.union_sub_le (hf : Submod f) (S A : Finset ι) :
    f (S ∪ A) - f S ≤ ∑ x ∈ A, (f (insert x S) - f S) := by
  induction A using Finset.induction_on with
  | empty => simp
  | insert a A ha ih =>
    rw [Finset.sum_insert ha]
    have h1 : S ∪ insert a A = insert a (S ∪ A) := by
      ext y; simp only [mem_union, mem_insert]; tauto
    have h2 := hf.submod a (Finset.subset_union_left : S ⊆ S ∪ A)
    rw [h1]
    linarith

/-! ### The greedy chain -/

/-- `T j s = {j 0, …, j (s-1)}`. -/
def T (j : ℕ → ι) (s : ℕ) : Finset ι := (Finset.range s).image j

lemma T_zero (j : ℕ → ι) : T j 0 = ∅ := by simp [T]

lemma T_succ (j : ℕ → ι) (s : ℕ) : T j (s + 1) = insert (j s) (T j s) := by
  simp [T, Finset.range_add_one, Finset.image_insert]

lemma T_mono (j : ℕ → ι) {s t : ℕ} (h : s ≤ t) : T j s ⊆ T j t := by
  apply Finset.image_subset_image
  exact Finset.range_subset_range.mpr h

lemma card_T {j : ℕ → ι} {N : ℕ} (hinj : Set.InjOn j (Finset.range N : Set ℕ))
    {s : ℕ} (hs : s ≤ N) : (T j s).card = s := by
  unfold T
  rw [Finset.card_image_of_injOn, Finset.card_range]
  intro a ha b hb hab
  apply hinj _ _ hab
  · simp only [Finset.coe_range, Set.mem_Iio] at ha ⊢
    have : a < s := by simpa using ha
    omega
  · simp only [Finset.coe_range, Set.mem_Iio] at hb ⊢
    have : b < s := by simpa using hb
    omega

lemma j_not_mem_T {j : ℕ → ι} {N : ℕ} (hinj : Set.InjOn j (Finset.range N : Set ℕ))
    {s : ℕ} (hs : s < N) : j s ∉ T j s := by
  intro h
  simp only [T, Finset.mem_image, Finset.mem_range] at h
  obtain ⟨i, hi, hij⟩ := h
  have := hinj (by simp; omega : i ∈ (Finset.range N : Set ℕ))
    (by simp; omega : s ∈ (Finset.range N : Set ℕ)) hij
  omega

/-! ### Double counting -/

lemma card_filter_mem_powersetCard {T : Finset ι} {x : ι} (hx : x ∈ T) {m : ℕ} (hm : 1 ≤ m) :
    ((T.powersetCard m).filter (fun R => x ∈ R)).card = (T.card - 1).choose (m - 1) := by
  have : (T.powersetCard m).filter (fun R => x ∈ R)
      = ((T.erase x).powersetCard (m - 1)).image (insert x) := by
    ext R
    simp only [mem_filter, mem_powersetCard, mem_image]
    constructor
    · rintro ⟨⟨hRT, hRc⟩, hxR⟩
      refine ⟨R.erase x, ⟨Finset.erase_subset_erase _ hRT, ?_⟩, Finset.insert_erase hxR⟩
      rw [Finset.card_erase_of_mem hxR, hRc]
    · rintro ⟨R', ⟨hR'T, hR'c⟩, rfl⟩
      have hxR' : x ∉ R' := fun h => by simpa using hR'T h
      refine ⟨⟨?_, ?_⟩, Finset.mem_insert_self _ _⟩
      · intro y hy
        rw [Finset.mem_insert] at hy
        rcases hy with rfl | hy
        · exact hx
        · exact Finset.mem_of_mem_erase (hR'T hy)
      · rw [Finset.card_insert_of_notMem hxR', hR'c]; omega
  rw [this, Finset.card_image_of_injOn, Finset.card_powersetCard, Finset.card_erase_of_mem hx]
  intro A hA B hB hAB
  have hxA : x ∉ A := fun h => by
    have := (Finset.mem_powersetCard.mp hA).1 h
    simp at this
  have hxB : x ∉ B := fun h => by
    have := (Finset.mem_powersetCard.mp hB).1 h
    simp at this
  have := congrArg (fun S => S.erase x) hAB
  simpa [Finset.erase_insert hxA, Finset.erase_insert hxB] using this

/-- `Σ_{R ∈ C(T,m)} |R \ S| · |T| = |T \ S| · m · C(|T|, m)`. -/
lemma sum_card_sdiff (T S : Finset ι) {m : ℕ} (hm : 1 ≤ m) :
    (∑ R ∈ T.powersetCard m, ((R \ S).card : ℝ)) * T.card
      = (T \ S).card * m * (T.card.choose m) := by
  have h1 : ∀ R ∈ T.powersetCard m, ((R \ S).card : ℝ)
      = ∑ x ∈ T \ S, (if x ∈ R then (1 : ℝ) else 0) := by
    intro R hR
    have hRT : R ⊆ T := (Finset.mem_powersetCard.mp hR).1
    have : R \ S = (T \ S).filter (fun x => x ∈ R) := by
      ext y; simp only [mem_sdiff, mem_filter]
      constructor
      · rintro ⟨hy, hyS⟩; exact ⟨⟨hRT hy, hyS⟩, hy⟩
      · rintro ⟨⟨_, hyS⟩, hy⟩; exact ⟨hy, hyS⟩
    rw [this, Finset.sum_boole]
  rw [Finset.sum_congr rfl h1, Finset.sum_comm]
  have h2 : ∀ x ∈ T \ S, (∑ R ∈ T.powersetCard m, (if x ∈ R then (1 : ℝ) else 0))
      = ((T.card - 1).choose (m - 1) : ℝ) := by
    intro x hx
    have hxT : x ∈ T := (Finset.mem_sdiff.mp hx).1
    rw [Finset.sum_boole, card_filter_mem_powersetCard hxT hm]
  rw [Finset.sum_congr rfl h2, Finset.sum_const, nsmul_eq_mul]
  -- C(N-1, m-1) * N = m * C(N, m)
  have key : ((T.card - 1).choose (m - 1) : ℝ) * T.card = m * (T.card.choose m) := by
    rcases Nat.eq_zero_or_pos T.card with h0 | hpos
    · rw [h0]
      have : (0 : ℕ).choose m = 0 := Nat.choose_eq_zero_of_lt (by omega)
      simp [this]
    · obtain ⟨n, hn⟩ : ∃ n, T.card = n + 1 := ⟨T.card - 1, by omega⟩
      obtain ⟨k, hk⟩ : ∃ k, m = k + 1 := ⟨m - 1, by omega⟩
      have h := Nat.add_one_mul_choose_eq n k
      have h2 : n.choose k * (n + 1) = (k + 1) * (n + 1).choose (k + 1) := by
        rw [mul_comm, h, mul_comm]
      rw [hn, hk]
      simp only [Nat.add_sub_cancel]
      exact_mod_cast h2
  rw [mul_assoc, key]
  ring

/-! ### Averages over `m`-subsets and the greedy hypotheses -/

/-- Average of `f` over the `m`-element subsets of `S`. -/
noncomputable def avgSub (f : Finset ι → ℝ) (S : Finset ι) (m : ℕ) : ℝ :=
  (∑ R ∈ S.powersetCard m, f R) / ((S.card.choose m : ℕ) : ℝ)

/-- `j 0, …, j (N-1)` is a threshold-greedy ordering of `T j N` for the set function `f`. -/
structure Greedy (f : Finset ι → ℝ) (j : ℕ → ι) (N : ℕ) (δ : ℝ) : Prop where
  inj : Set.InjOn j (Finset.range N : Set ℕ)
  maximal : ∀ s < N, ∀ x ∈ T j N, x ∉ T j s →
    f (insert x (T j s)) - f (T j s) ≤ f (insert (j s) (T j s)) - f (T j s)
  gain : ∀ s < N, δ < f (insert (j s) (T j s)) - f (T j s)

lemma avgSub_nonneg (hf : Submod f) (S : Finset ι) (m : ℕ) : 0 ≤ avgSub f S m :=
  div_nonneg (Finset.sum_nonneg (fun R _ => hf.nonneg R)) (Nat.cast_nonneg _)

lemma avgSub_sub (S : Finset ι) (m : ℕ) (hm : m ≤ S.card) (c : ℝ) :
    avgSub f S m - c = (∑ R ∈ S.powersetCard m, (f R - c)) / ((S.card.choose m : ℕ) : ℝ) := by
  have hC : ((S.card.choose m : ℕ) : ℝ) ≠ 0 := by exact_mod_cast (Nat.choose_pos hm).ne'
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_powersetCard, nsmul_eq_mul, avgSub]
  field_simp

section chain

variable {j : ℕ → ι} {N : ℕ} {δ : ℝ}

/-- One greedy step against a fixed `R ⊆ T`. -/
lemma step_pointwise (hf : Submod f) (hg : Greedy f j N δ) {s : ℕ} (hs : s < N)
    {R : Finset ι} (hR : R ⊆ T j N) :
    f R - f (T j s) ≤ ((R \ T j s).card : ℝ) * (f (T j (s + 1)) - f (T j s)) := by
  have h1 : f R ≤ f (T j s ∪ R) := hf.mono Finset.subset_union_right
  have h2 := hf.union_sub_le (T j s) (R \ T j s)
  rw [Finset.union_sdiff_self_eq_union] at h2
  have h3 : ∑ x ∈ R \ T j s, (f (insert x (T j s)) - f (T j s))
      ≤ ((R \ T j s).card : ℝ) * (f (T j (s + 1)) - f (T j s)) := by
    rw [T_succ]
    calc ∑ x ∈ R \ T j s, (f (insert x (T j s)) - f (T j s))
        ≤ ∑ _x ∈ R \ T j s, (f (insert (j s) (T j s)) - f (T j s)) := by
          apply Finset.sum_le_sum
          intro x hx
          rw [Finset.mem_sdiff] at hx
          exact hg.maximal s hs x (hR hx.1) hx.2
      _ = ((R \ T j s).card : ℝ) * (f (insert (j s) (T j s)) - f (T j s)) := by
          rw [Finset.sum_const, nsmul_eq_mul]
  linarith

/-- Averaged step: `F_m - f(T_s) ≤ (m (N-s)/N) · (f(T_{s+1}) - f(T_s))`. -/
lemma step_avg (hf : Submod f) (hg : Greedy f j N δ) {m s : ℕ} (hm : 1 ≤ m) (hmN : m ≤ N)
    (hs : s < N) :
    avgSub f (T j N) m - f (T j s) ≤
      ((m : ℝ) * ((N : ℝ) - s) / N) * (f (T j (s + 1)) - f (T j s)) := by
  have hcard : (T j N).card = N := card_T hg.inj le_rfl
  have hcardS : (T j s).card = s := card_T hg.inj hs.le
  have hsub : T j s ⊆ T j N := T_mono j hs.le
  have hmN' : m ≤ (T j N).card := by omega
  have hCpos : (0 : ℝ) < ((N.choose m : ℕ) : ℝ) := by exact_mod_cast Nat.choose_pos hmN
  have hNpos : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have hsum : ∑ R ∈ (T j N).powersetCard m, (f R - f (T j s))
      ≤ ∑ R ∈ (T j N).powersetCard m, ((R \ T j s).card : ℝ) * (f (T j (s + 1)) - f (T j s)) := by
    apply Finset.sum_le_sum
    intro R hR
    exact step_pointwise hf hg hs (Finset.mem_powersetCard.mp hR).1
  rw [← Finset.sum_mul] at hsum
  have hcnt := sum_card_sdiff (T j N) (T j s) hm
  have hsd : (((T j N) \ (T j s)).card : ℝ) = (N : ℝ) - s := by
    rw [Finset.card_sdiff_of_subset hsub, hcard, hcardS, Nat.cast_sub hs.le]
  rw [hsd, hcard] at hcnt
  have hS : ∑ R ∈ (T j N).powersetCard m, ((R \ T j s).card : ℝ)
      = ((N : ℝ) - s) * m * ((N.choose m : ℕ) : ℝ) / N := by
    rw [eq_div_iff hNpos.ne']; exact hcnt
  have e : avgSub f (T j N) m - f (T j s)
      = (∑ R ∈ (T j N).powersetCard m, (f R - f (T j s))) / ((N.choose m : ℕ) : ℝ) := by
    rw [avgSub_sub _ _ hmN']; rw [hcard]
  rw [e, div_le_iff₀ hCpos]
  calc ∑ R ∈ (T j N).powersetCard m, (f R - f (T j s))
      ≤ (∑ R ∈ (T j N).powersetCard m, ((R \ T j s).card : ℝ)) * (f (T j (s + 1)) - f (T j s)) :=
        hsum
    _ = ((m : ℝ) * ((N : ℝ) - s) / N * (f (T j (s + 1)) - f (T j s))) * ((N.choose m : ℕ) : ℝ) := by
        rw [hS]; ring

/-- Inequality (1): `a_{s+1} ≤ (1 - N/(m(N-s))) a_s`, with `a_s = F - f(T_s)`. -/
lemma rec_step (hf : Submod f) (hg : Greedy f j N δ) {m s : ℕ} (hm : 1 ≤ m) (hmN : m ≤ N)
    (hs : s < N) {F : ℝ} (hF : F = avgSub f (T j N) m) :
    F - f (T j (s + 1)) ≤ (1 - (N : ℝ) / (m * ((N : ℝ) - s))) * (F - f (T j s)) := by
  have h := step_avg hf hg hm hmN hs
  rw [← hF] at h
  have hNs : (0 : ℝ) < (N : ℝ) - s := by
    have : (s : ℝ) < N := by exact_mod_cast hs
    linarith
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hNpos : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have hK : 0 < (N : ℝ) / (m * ((N : ℝ) - s)) := by positivity
  have h2 := mul_le_mul_of_nonneg_left h hK.le
  have e : (N : ℝ) / (m * ((N : ℝ) - s)) * ((m : ℝ) * ((N : ℝ) - s) / N
      * (f (T j (s + 1)) - f (T j s))) = f (T j (s + 1)) - f (T j s) := by
    field_simp
  rw [e] at h2
  nlinarith

/-- Bernoulli: `1 - N/(m(N-s)) ≤ ((N-s-1)/(N-s))^(N/m)`. -/
lemma bern {m s : ℕ} (hm : 1 ≤ m) (hmN : m ≤ N) (hs : s < N) :
    1 - (N : ℝ) / (m * ((N : ℝ) - s)) ≤ (((N : ℝ) - s - 1) / ((N : ℝ) - s)) ^ ((N : ℝ) / m) := by
  have hNs1 : (1 : ℝ) ≤ (N : ℝ) - s := by
    have : (s : ℝ) + 1 ≤ N := by exact_mod_cast hs
    linarith
  have hNs : (0 : ℝ) < (N : ℝ) - s := by linarith
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hu : (-1 : ℝ) ≤ -1 / ((N : ℝ) - s) := by
    rw [le_div_iff₀ hNs]; linarith
  have hp : (1 : ℝ) ≤ (N : ℝ) / m := by
    rw [le_div_iff₀ hmpos]
    have : (m : ℝ) ≤ N := by exact_mod_cast hmN
    linarith
  have h := one_add_mul_self_le_rpow_one_add hu hp
  have e1 : 1 + (N : ℝ) / m * (-1 / ((N : ℝ) - s)) = 1 - (N : ℝ) / (m * ((N : ℝ) - s)) := by
    field_simp
    ring
  have e2 : 1 + -1 / ((N : ℝ) - s) = ((N : ℝ) - s - 1) / ((N : ℝ) - s) := by
    field_simp
    ring
  rw [e1, e2] at h
  exact h

/-- Geometric decay of `a_s = F - f(T_s)` as long as `a_k ≥ 0`. -/
lemma geom (hf : Submod f) (hg : Greedy f j N δ) {m k : ℕ} (hm : 1 ≤ m) (hmN : m ≤ N)
    (hk : k ≤ N) {F : ℝ} (hF : F = avgSub f (T j N) m) (hak : 0 ≤ F - f (T j k)) :
    ∀ s, s ≤ k → F - f (T j s) ≤ ((((N : ℝ) - s) / N) ^ ((N : ℝ) / m)) * F := by
  intro s
  induction s with
  | zero =>
    intro _
    have hNpos : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
    simp [T_zero, hf.empty, div_self hNpos.ne']
  | succ s ih =>
    intro hsk
    have hs : s < N := by omega
    have ih' := ih (by omega)
    have has : 0 ≤ F - f (T j s) := by
      have := hf.mono (T_mono j (by omega : s ≤ k))
      linarith
    have hNs : (0 : ℝ) < (N : ℝ) - s := by
      have : (s : ℝ) < N := by exact_mod_cast hs
      linarith
    have hNs1 : (0 : ℝ) ≤ (N : ℝ) - s - 1 := by
      have : (s : ℝ) + 1 ≤ N := by exact_mod_cast hs
      linarith
    have hNpos : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
    have hr := rec_step hf hg hm hmN hs hF
    have hb := bern (N := N) hm hmN hs
    have hw : 0 ≤ (((N : ℝ) - s - 1) / ((N : ℝ) - s)) ^ ((N : ℝ) / m) :=
      Real.rpow_nonneg (div_nonneg hNs1 hNs.le) _
    have h1 := mul_le_mul_of_nonneg_right hb has
    have h2 := mul_le_mul_of_nonneg_left ih' hw
    have e : (((N : ℝ) - s - 1) / ((N : ℝ) - s)) ^ ((N : ℝ) / m)
        * ((((N : ℝ) - s) / N) ^ ((N : ℝ) / m)) = ((((N : ℝ) - ((s + 1 : ℕ) : ℝ)) / N)) ^ ((N : ℝ) / m) := by
      rw [← Real.mul_rpow (div_nonneg hNs1 hNs.le) (div_nonneg hNs.le hNpos.le)]
      congr 1
      push_cast
      field_simp
      ring
    calc F - f (T j (s + 1)) ≤ (1 - (N : ℝ) / (m * ((N : ℝ) - s))) * (F - f (T j s)) := hr
      _ ≤ (((N : ℝ) - s - 1) / ((N : ℝ) - s)) ^ ((N : ℝ) / m) * (F - f (T j s)) := h1
      _ ≤ (((N : ℝ) - s - 1) / ((N : ℝ) - s)) ^ ((N : ℝ) / m)
            * ((((N : ℝ) - s) / N) ^ ((N : ℝ) / m) * F) := h2
      _ = ((((N : ℝ) - ((s + 1 : ℕ) : ℝ)) / N) ^ ((N : ℝ) / m)) * F := by
          rw [← mul_assoc, e]

/-- After step `k`, every further greedy step gains more than `δ`. -/
lemma gain_sum (hg : Greedy f j N δ) {k : ℕ} :
    ∀ d, k + d ≤ N → (d : ℝ) * δ ≤ f (T j (k + d)) - f (T j k) := by
  intro d
  induction d with
  | zero => intro _; simp
  | succ d ih =>
    intro h
    have ih' := ih (by omega)
    have hgain := hg.gain (k + d) (by omega)
    have e : T j (k + (d + 1)) = insert (j (k + d)) (T j (k + d)) := by
      rw [← Nat.add_assoc, T_succ]
    rw [e]
    push_cast
    linarith

/-- **Theorem 46** (abstract form). -/
theorem thm46 (hf : Submod f) (hg : Greedy f j N δ) {m k : ℕ} (hm : 1 ≤ m) (hmN : m ≤ N)
    (hk : k ≤ N) :
    (1 - (1 - (k : ℝ) / N) ^ ((N : ℝ) / m)) * avgSub f (T j N) m + ((N : ℝ) - k) * δ
      ≤ f (T j N) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have hgs := gain_sum hg (k := k) (N - k) (by omega)
  rw [show k + (N - k) = N by omega, Nat.cast_sub hk] at hgs
  set F := avgSub f (T j N) m with hF
  have hF0 : 0 ≤ F := avgSub_nonneg hf _ _
  have hbase : (0 : ℝ) ≤ 1 - (k : ℝ) / N := by
    have : (k : ℝ) ≤ N := by exact_mod_cast hk
    rw [sub_nonneg, div_le_one hNpos]; exact this
  have hP : 0 ≤ (1 - (k : ℝ) / N) ^ ((N : ℝ) / m) := Real.rpow_nonneg hbase _
  by_cases hak : 0 ≤ F - f (T j k)
  · have hg' := geom hf hg hm hmN hk hF.symm hak k le_rfl
    have e : ((N : ℝ) - k) / N = 1 - (k : ℝ) / N := by field_simp
    rw [e] at hg'
    nlinarith
  · have hak' : F - f (T j k) < 0 := not_le.mp hak
    nlinarith [mul_nonneg hP hF0]

end chain

end UCFormal
