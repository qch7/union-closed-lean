module

public import Mathlib
public import UCFormal.Thm46
public import UCFormal.Chain
public import UCFormal.CondAnti
public import UCFormal.GreedyExist

@[expose] public section

/-!
# Averages over random orderings, without permutations

`avgPair T g k` is the average of `g S e` over `S ∈ C(T,k)`, `e ∈ T \ S` (this is the shape of `condAvg`, `qAvg`).
`avg_le_of_orderings`: if `Σ_{k<N} g (T j k) (j k) ≤ c` holds for every ordering `j` of `T` (`|T| = N`), then
`Σ_{k<N} avgPair T g k ≤ c`.  Proof by induction on `N`, peeling off the first element of the ordering.
Also: extension of partial orderings (`extend_to`).   No `sorry`.
-/

open Finset

namespace UCFormal

variable {ι : Type*} [DecidableEq ι]

noncomputable def avgPair (T : Finset ι) (g : Finset ι → ι → ℝ) (k : ℕ) : ℝ :=
  (∑ S ∈ T.powersetCard k, ∑ e ∈ T \ S, g S e) / ((T.card.choose k : ℝ) * ((T.card : ℝ) - k))

lemma condAvg_eq_avgPair (f : Finset ι → ℝ) (T : Finset ι) (k : ℕ) :
    condAvg f T k = avgPair T (fun S e => f (insert e S) - f S) k := rfl

def shiftG (x : ι) (g : Finset ι → ι → ℝ) : Finset ι → ι → ℝ := fun S e => g (insert x S) e

/-! ### the numerator identity -/

lemma num_identity (T : Finset ι) (g : Finset ι → ι → ℝ) (k : ℕ) :
    ∑ x ∈ T, ∑ S' ∈ (T.erase x).powersetCard k, ∑ e ∈ (T.erase x) \ S', g (insert x S') e
      = ((k : ℝ) + 1) * ∑ R ∈ T.powersetCard (k + 1), ∑ e ∈ T \ R, g R e := by
  set h : Finset ι → ℝ := fun R => ∑ e ∈ T \ R, g R e with hh
  have step : ∀ x : ι, ∀ S' : Finset ι,
      ∑ e ∈ (T.erase x) \ S', g (insert x S') e = h (insert x S') := by
    intro x S'
    simp only [hh]
    apply Finset.sum_congr _ (fun _ _ => rfl)
    ext e
    simp only [Finset.mem_sdiff, Finset.mem_erase, Finset.mem_insert]
    tauto
  simp only [step]
  have h1 := sum_sum_erase (fun S x => h (insert x S)) T k
  have h2 := sum_pairs h T k
  rw [← h1]
  exact h2

lemma avgPair_succ (T : Finset ι) (g : Finset ι → ι → ℝ) {N k : ℕ} (hT : T.card = N + 1) (hk : k < N) :
    avgPair T g (k + 1) = (1 / ((N : ℝ) + 1)) * ∑ x ∈ T, avgPair (T.erase x) (shiftG x g) k := by
  have hcard : ∀ x ∈ T, (T.erase x).card = N := by
    intro x hx; rw [Finset.card_erase_of_mem hx, hT]; rfl
  have e1 : ∑ x ∈ T, avgPair (T.erase x) (shiftG x g) k
      = (∑ x ∈ T, ∑ S' ∈ (T.erase x).powersetCard k, ∑ e ∈ (T.erase x) \ S', g (insert x S') e)
          / ((N.choose k : ℝ) * ((N : ℝ) - k)) := by
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl; intro x hx
    unfold avgPair shiftG
    rw [hcard x hx]
  rw [e1, num_identity]
  unfold avgPair
  rw [hT]
  have hNk : (0 : ℝ) < (N : ℝ) - k := by
    have : (k : ℝ) < N := by exact_mod_cast hk
    linarith
  have hC : (0 : ℝ) < (N.choose k : ℝ) := by exact_mod_cast Nat.choose_pos hk.le
  have hk1 : (0 : ℝ) < (k : ℝ) + 1 := by positivity
  have hN1 : (0 : ℝ) < (N : ℝ) + 1 := by positivity
  have hrel : ((N : ℝ) + 1) * (N.choose k : ℝ) = ((N + 1).choose (k + 1) : ℝ) * ((k : ℝ) + 1) := by
    have := Nat.add_one_mul_choose_eq N k
    exact_mod_cast this
  have hC1 : (0 : ℝ) < ((N + 1).choose (k + 1) : ℝ) := by
    exact_mod_cast Nat.choose_pos (by omega : k + 1 ≤ N + 1)
  have hd : (((N + 1 : ℕ) : ℝ) - ((k + 1 : ℕ) : ℝ)) = (N : ℝ) - k := by push_cast; ring
  rw [hd]
  set s := ∑ R ∈ T.powersetCard (k + 1), ∑ e ∈ T \ R, g R e
  have hCe : ((N + 1).choose (k + 1) : ℝ) = ((N : ℝ) + 1) * (N.choose k : ℝ) / ((k : ℝ) + 1) := by
    rw [eq_div_iff hk1.ne']; linarith
  rw [hCe]
  field_simp

lemma avgPair_zero (T : Finset ι) (g : Finset ι → ι → ℝ) (hT : 0 < T.card) :
    avgPair T g 0 = (1 / (T.card : ℝ)) * ∑ x ∈ T, g ∅ x := by
  unfold avgPair
  have : (0 : ℝ) < T.card := by exact_mod_cast hT
  simp [Finset.powersetCard_zero]
  field_simp

/-! ### shifting an ordering -/

lemma T_shift (j : ℕ → ι) (k : ℕ) : T j (k + 1) = insert (j 0) (T (fun i => j (i + 1)) k) := by
  ext y
  simp only [T, Finset.mem_image, Finset.mem_range, Finset.mem_insert]
  constructor
  · rintro ⟨i, hi, rfl⟩
    rcases i with _ | i
    · left; rfl
    · right; exact ⟨i, by omega, rfl⟩
  · rintro (h | ⟨i, hi, rfl⟩)
    · exact ⟨0, by omega, h.symm⟩
    · exact ⟨i + 1, by omega, rfl⟩

def consSeq (x : ι) (j'' : ℕ → ι) : ℕ → ι := fun k => match k with | 0 => x | k + 1 => j'' k

lemma ordering_cons {N : ℕ} {T' : Finset ι} {x : ι} (hx : x ∉ T') {j'' : ℕ → ι}
    (hinj : Set.InjOn j'' (Finset.range N : Set ℕ)) (hT : T j'' N = T') :
    Set.InjOn (consSeq x j'') (Finset.range (N + 1) : Set ℕ) ∧ T (consSeq x j'') (N + 1) = insert x T' := by
  have hmem : ∀ b, b < N → j'' b ∈ T' := by
    intro b hb; rw [← hT]; exact Finset.mem_image_of_mem j'' (Finset.mem_range.mpr hb)
  constructor
  · intro a ha b hb hab
    simp only [Finset.coe_range, Set.mem_Iio] at ha hb
    rcases a with _ | a <;> rcases b with _ | b
    · rfl
    · exfalso; simp only [consSeq] at hab
      exact hx (hab ▸ hmem b (by omega))
    · exfalso; simp only [consSeq] at hab
      exact hx (hab.symm ▸ hmem a (by omega))
    · simp only [consSeq] at hab
      have := hinj (by simp; omega : a ∈ (Finset.range N : Set ℕ)) (by simp; omega : b ∈ (Finset.range N : Set ℕ)) hab
      omega
  · rw [T_shift]
    show insert x (T j'' N) = insert x T'
    rw [hT]

/-! ### the ordering-average lemma -/

theorem avg_le_of_orderings [Nonempty ι] :
    ∀ (N : ℕ) (V : Finset ι) (g : Finset ι → ι → ℝ) (c : ℝ), V.card = N →
      (∀ j : ℕ → ι, Set.InjOn j (Finset.range N : Set ℕ) → T j N = V →
        ∑ k ∈ Finset.range N, g (T j k) (j k) ≤ c) →
      ∑ k ∈ Finset.range N, avgPair V g k ≤ c := by
  intro N
  induction N with
  | zero =>
    intro V g c hT h
    have hT0 : V = ∅ := Finset.card_eq_zero.mp hT
    obtain ⟨x⟩ := ‹Nonempty ι›
    have := h (fun _ => x) (by simp) (by simp [hT0, T_zero])
    simpa using this
  | succ N ih =>
    intro V g c hT h
    have hpos : 0 < V.card := by omega
    have hN1 : (0 : ℝ) < (N : ℝ) + 1 := by positivity
    -- per first element
    have hx : ∀ x ∈ V, ∑ k ∈ Finset.range N, avgPair (V.erase x) (shiftG x g) k ≤ c - g ∅ x := by
      intro x hxT
      apply ih (V.erase x) (shiftG x g) (c - g ∅ x)
      · rw [Finset.card_erase_of_mem hxT, hT]; omega
      · intro j'' hinj hTj
        obtain ⟨hi, hTc⟩ := ordering_cons (Finset.notMem_erase x V) hinj hTj
        have := h (consSeq x j'') hi (by rw [hTc, Finset.insert_erase hxT])
        rw [Finset.sum_range_succ'] at this
        have e0 : T (consSeq x j'') 0 = ∅ := T_zero _
        have e1 : ∀ k, T (consSeq x j'') (k + 1) = insert x (T j'' k) := by
          intro k; rw [T_shift]; rfl
        simp only [e0, e1] at this
        have e2 : ∀ k, consSeq x j'' (k + 1) = j'' k := fun k => rfl
        have e3 : consSeq x j'' 0 = x := rfl
        simp only [e2, e3] at this
        unfold shiftG
        linarith
    have hsplit : ∑ k ∈ Finset.range (N + 1), avgPair V g k
        = avgPair V g 0 + ∑ k ∈ Finset.range N, avgPair V g (k + 1) := by
      rw [Finset.sum_range_succ']; ring
    rw [hsplit, avgPair_zero V g hpos]
    have hs : ∑ k ∈ Finset.range N, avgPair V g (k + 1)
        = (1 / ((N : ℝ) + 1)) * ∑ x ∈ V, ∑ k ∈ Finset.range N, avgPair (V.erase x) (shiftG x g) k := by
      rw [Finset.sum_comm, Finset.mul_sum]
      apply Finset.sum_congr rfl; intro k hk
      rw [avgPair_succ V g hT (Finset.mem_range.mp hk)]
    rw [hs]
    have hcardR : (V.card : ℝ) = (N : ℝ) + 1 := by rw [hT]; push_cast; ring
    rw [hcardR]
    have hb : ∑ x ∈ V, (g ∅ x + ∑ k ∈ Finset.range N, avgPair (V.erase x) (shiftG x g) k)
        ≤ ∑ x ∈ V, c := by
      apply Finset.sum_le_sum; intro x hxT; linarith [hx x hxT]
    rw [Finset.sum_add_distrib, Finset.sum_const, hT, nsmul_eq_mul] at hb
    push_cast at hb
    rw [← mul_add]
    have : (1 / ((N : ℝ) + 1)) * (∑ x ∈ V, g ∅ x
        + ∑ x ∈ V, ∑ k ∈ Finset.range N, avgPair (V.erase x) (shiftG x g) k) ≤ c := by
      rw [div_mul_eq_mul_div, one_mul, div_le_iff₀ hN1]; linarith
    linarith

/-! ### linearity / monotonicity of `avgPair` -/

lemma avgPair_mono (T : Finset ι) {g g' : Finset ι → ι → ℝ} (h : ∀ S e, g S e ≤ g' S e) {k : ℕ}
    (hk : k < T.card) : avgPair T g k ≤ avgPair T g' k := by
  unfold avgPair
  have hNk : (0 : ℝ) < (T.card : ℝ) - k := by
    have : (k : ℝ) < T.card := by exact_mod_cast hk
    linarith
  have hC : (0 : ℝ) < (T.card.choose k : ℝ) := by exact_mod_cast Nat.choose_pos hk.le
  apply div_le_div_of_nonneg_right _ (mul_pos hC hNk).le
  apply Finset.sum_le_sum; intro S _
  apply Finset.sum_le_sum; intro e _
  exact h S e

lemma avgPair_const (T : Finset ι) (c : ℝ) {k : ℕ} (hk : k < T.card) :
    avgPair T (fun _ _ => c) k = c := by
  unfold avgPair
  have hNk : (0 : ℝ) < (T.card : ℝ) - k := by
    have : (k : ℝ) < T.card := by exact_mod_cast hk
    linarith
  have hC : (0 : ℝ) < (T.card.choose k : ℝ) := by exact_mod_cast Nat.choose_pos hk.le
  have : ∑ S ∈ T.powersetCard k, ∑ e ∈ T \ S, c = (T.card.choose k : ℝ) * ((T.card : ℝ) - k) * c := by
    have h2 : ∀ S ∈ T.powersetCard k, ∑ e ∈ T \ S, c = ((T.card : ℝ) - k) * c := by
      intro S hS
      have hST := Finset.mem_powersetCard.mp hS
      rw [Finset.sum_const, Finset.card_sdiff_of_subset hST.1, hST.2, nsmul_eq_mul,
        Nat.cast_sub hk.le]
    rw [Finset.sum_congr rfl h2, Finset.sum_const, Finset.card_powersetCard, nsmul_eq_mul]; ring
  rw [this]; field_simp

lemma avgPair_add (T : Finset ι) (g g' : Finset ι → ι → ℝ) (k : ℕ) :
    avgPair T (fun S e => g S e + g' S e) k = avgPair T g k + avgPair T g' k := by
  unfold avgPair
  rw [← add_div]
  congr 1
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl; intro S _
  rw [← Finset.sum_add_distrib]

lemma avgPair_smul (T : Finset ι) (c : ℝ) (g : Finset ι → ι → ℝ) (k : ℕ) :
    avgPair T (fun S e => c * g S e) k = c * avgPair T g k := by
  unfold avgPair
  rw [mul_div_assoc']
  congr 1
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl; intro S _
  rw [Finset.mul_sum]

lemma avgPair_sub_const (T : Finset ι) (g : Finset ι → ι → ℝ) (c : ℝ) {k : ℕ} (hk : k < T.card) :
    avgPair T (fun S e => g S e - c) k = avgPair T g k - c := by
  have h : avgPair T (fun S e => g S e + -c) k = avgPair T g k + avgPair T (fun _ _ => -c) k :=
    avgPair_add T g (fun _ _ => -c) k
  have h2 := avgPair_const T (-c) hk
  have e : (fun S e => g S e - c) = (fun S e => g S e + -c) := by funext S e; ring
  rw [e, h, h2]; ring

/-! ### extending partial orderings -/

lemma injOn_update {j : ℕ → ι} {m : ℕ} (hinj : Set.InjOn j (Finset.range m : Set ℕ)) {x : ι}
    (hx : x ∉ T j m) : Set.InjOn (Function.update j m x) (Finset.range (m + 1) : Set ℕ) := by
  have hj : ∀ t < m, Function.update j m x t = j t := fun t ht => by
    rw [Function.update_of_ne (by omega)]
  intro a ha b hb hab
  simp only [Finset.coe_range, Set.mem_Iio] at ha hb
  by_cases h1 : a = m <;> by_cases h2 : b = m
  · omega
  · rw [h1, Function.update_self, hj b (by omega)] at hab
    exfalso; apply hx
    rw [hab]; exact Finset.mem_image_of_mem j (Finset.mem_range.mpr (by omega))
  · rw [h2, Function.update_self, hj a (by omega)] at hab
    exfalso; apply hx
    rw [← hab]; exact Finset.mem_image_of_mem j (Finset.mem_range.mpr (by omega))
  · rw [hj a (by omega), hj b (by omega)] at hab
    exact hinj (by simpa using (by omega : a < m)) (by simpa using (by omega : b < m)) hab

theorem extend_to (U : Finset ι) : ∀ (d m : ℕ) (j : ℕ → ι), Set.InjOn j (Finset.range m : Set ℕ) →
    T j m ⊆ U → U.card = m + d →
      ∃ j' : ℕ → ι, (∀ k < m, j' k = j k) ∧ Set.InjOn j' (Finset.range U.card : Set ℕ) ∧ T j' U.card = U := by
  intro d
  induction d with
  | zero =>
    intro m j hinj hsub hcard
    have hc : (T j m).card = m := card_T hinj le_rfl
    have heq : T j m = U := Finset.eq_of_subset_of_card_le hsub (by omega)
    refine ⟨j, fun _ _ => rfl, ?_, ?_⟩
    · rw [hcard]; simpa using hinj
    · rw [hcard]; simpa using heq
  | succ d ih =>
    intro m j hinj hsub hcard
    have hc : (T j m).card = m := card_T hinj le_rfl
    have hne : (U \ T j m).Nonempty := by
      rw [← Finset.card_pos, Finset.card_sdiff_of_subset hsub]; omega
    obtain ⟨x, hx⟩ := hne
    rw [Finset.mem_sdiff] at hx
    have hinj2 := injOn_update hinj hx.2
    have hT2 : T (Function.update j m x) m = T j m :=
      T_congr (fun i hi => by rw [Function.update_of_ne (by omega)])
    have hsub2 : T (Function.update j m x) (m + 1) ⊆ U := by
      rw [T_succ, Function.update_self, hT2]
      exact Finset.insert_subset hx.1 hsub
    obtain ⟨j', hag, h1, h2⟩ := ih (m + 1) _ hinj2 hsub2 (by omega)
    refine ⟨j', fun k hk => ?_, h1, h2⟩
    rw [hag k (by omega), Function.update_of_ne (by omega)]

variable [Fintype ι]

/-- an ordering of `univ` whose prefixes at `|S|` and `|T|` are `S` and `T` -/
theorem exists_order_chain [Nonempty ι] (S T' : Finset ι) (hST : S ⊆ T') :
    ∃ j : ℕ → ι, Set.InjOn j (Finset.range (Fintype.card ι) : Set ℕ) ∧ T j S.card = S ∧
      T j T'.card = T' ∧ T j (Fintype.card ι) = Finset.univ := by
  obtain ⟨x⟩ := ‹Nonempty ι›
  obtain ⟨j1, -, hi1, hT1⟩ := extend_to S S.card 0 (fun _ => x) (by simp) (by simp [T_zero]) (by simp)
  have hle : S.card ≤ T'.card := Finset.card_le_card hST
  obtain ⟨j2, hag2, hi2, hT2⟩ := extend_to T' (T'.card - S.card) S.card j1 hi1 (by rw [hT1]; exact hST)
    (by omega)
  have hS2 : T j2 S.card = S :=
    (T_congr (fun i hi => hag2 i hi)).trans hT1
  have hsub3 : T j2 T'.card ⊆ Finset.univ := Finset.subset_univ _
  obtain ⟨j3, hag3, hi3, hT3⟩ := extend_to Finset.univ (Fintype.card ι - T'.card) T'.card j2 hi2
    (Finset.subset_univ _) (by rw [Finset.card_univ]; have := Finset.card_le_univ T'; omega)
  refine ⟨j3, ?_, ?_, ?_, ?_⟩
  · simpa using hi3
  · exact (T_congr (fun i hi => hag3 i (by omega))).trans hS2
  · exact (T_congr (fun i hi => hag3 i hi)).trans hT2
  · simpa using hT3

end UCFormal
