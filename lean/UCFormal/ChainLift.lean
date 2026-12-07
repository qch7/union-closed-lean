module

public import Mathlib
public import UCFormal.Lift
public import UCFormal.Thm42Ent
public import UCFormal.Assembly

@[expose] public section

/-!
# Lemma L2.1 applied to the mixing coupling along an ordering `j`   (Blueprint 3.2, steps 1–2)

* `W_marg`  : both marginals of `W^θ_k` are the prefix law `π_k`.
* `chainLift`: the `LiftData` at level `k` (needs `p_{j k} ≤ p_lim`).
* `EE`      : the single-step surplus `λ ΣππR_0 + (1-λ) ΣW R_θ − H_k`.
* `sum_EE_nonpos`: `Σ_{k<n} EE_k ≤ 0` (the root inequality (3.1)).
* `qTerm_eq`: `qTerm = Σ_a π(a) ψ_{t0}(x_a)`  (links the abstract `Ps` to the `q_k` of the constraint system).
No `sorry`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

lemma pr_succ (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) {k : ℕ} (hek : j k ∉ T j k)
    (c : Finset (Fin n)) :
    pr F (T j (k + 1)) c
      = pr F (T j k) (c.erase (j k)) * Px (xr F (T j k) (j k) (c.erase (j k))) (decide (j k ∈ c)) := by
  conv_lhs => rw [show c = ext (j k) (decide (j k ∈ c)) (c.erase (j k)) from (ext_erase _ _).symm]
  rw [T_succ]
  exact pr_ext F hek (Finset.notMem_erase _ _) _

/-- first marginal of `W` -/
theorem W_marg {F : Finset (Finset (Fin n))} (hF : F.Nonempty) {j : ℕ → Fin n} {θ : ℝ}
    (hj : Set.InjOn j (Finset.range n : Set ℕ)) :
    ∀ k, k ≤ n → ∀ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j θ k a b = pr F (T j k) a := by
  intro k
  induction k with
  | zero =>
    intro _ a
    rw [T_zero, pr_zero_level F hF]
    by_cases ha : a = ∅
    · subst ha; simp [W]
    · simp [W, ha]
  | succ k ih =>
    intro hk a
    have hek : j k ∉ T j k := j_not_mem_T hj (by omega)
    rw [pr_succ F j hek a]
    have hsplit : ∑ b : Finset (Fin n), W F j θ (k + 1) a b
        = ∑ b ∈ (Finset.univ.filter fun b : Finset (Fin n) => j k ∉ b),
            (W F j θ (k + 1) a b + W F j θ (k + 1) a (insert (j k) b)) :=
      sum_split (j k) (fun b => W F j θ (k + 1) a b)
    rw [hsplit]
    have hterm : ∀ b ∈ Finset.univ.filter (fun b : Finset (Fin n) => j k ∉ b),
        W F j θ (k + 1) a b + W F j θ (k + 1) a (insert (j k) b)
          = W F j θ k (a.erase (j k)) b *
              Px (xr F (T j k) (j k) (a.erase (j k))) (decide (j k ∈ a)) := by
      intro b hb
      have hb' : j k ∉ b := (Finset.mem_filter.mp hb).2
      have h := Tk_sum_beta θ (xr F (T j k) (j k) (a.erase (j k))) (xr F (T j k) (j k) b)
        (decide (j k ∈ a))
      simp only [Fintype.sum_bool] at h
      simp only [W, Finset.erase_insert hb', Finset.erase_eq_of_notMem hb', hb', Finset.mem_insert_self,
        decide_true, decide_false]
      linear_combination (W F j θ k (a.erase (j k)) b) * h
    rw [Finset.sum_congr rfl hterm, ← Finset.sum_mul]
    have hz : ∑ b ∈ (Finset.univ.filter fun b : Finset (Fin n) => j k ∉ b),
          W F j θ k (a.erase (j k)) b = ∑ b, W F j θ k (a.erase (j k)) b := by
      apply Finset.sum_subset (Finset.filter_subset _ _)
      intro b _ hb
      have hb' : j k ∈ b := by
        by_contra h; exact hb (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩)
      by_contra hW
      exact hek ((W_support F j θ k _ _ hW).2 hb')
    rw [hz, ih (by omega)]

lemma thC_nonneg : 0 ≤ thC := by unfold thC; norm_num
lemma thC_le_one : thC ≤ 1 := by unfold thC; norm_num

section chain

variable {F : Finset (Finset (Fin n))} {j : ℕ → Fin n}

/-- the lifting data at level `k` -/
noncomputable def chainLift (hF : F.Nonempty) (hj : Set.InjOn j (Finset.range n : Set ℕ)) {k : ℕ}
    (hk : k ≤ n) (hlim : freq F (j k) ≤ 19159 / 50000) : LiftData (Finset (Fin n)) where
  xv := XX F j k
  pw := pr F (T j k)
  Wt := W F j thC k
  hx := fun a => ⟨xr_nonneg _ _ _ _, xr_le_one _ _ _ _⟩
  hπ0 := fun a => pr_nonneg _ _ _
  hπ1 := pr_sum hF _
  hW0 := W_nonneg thC_nonneg thC_le_one k
  hWs := W_symm F j thC k
  hm := W_marg hF hj k hk
  hD := by
    intro c
    have h := (loewner (F := F) thC_nonneg thC_le_one hj k hk c).2
    unfold QQ at h
    have e0 : ∀ a b, W F j 0 k a b = pr F (T j k) a * pr F (T j k) b := W_zero_eq hF hj k hk
    have e : ∑ a, ∑ b, c a * (W F j thC k a b - pr F (T j k) a * pr F (T j k) b) * c b
        = ∑ a, ∑ b, W F j thC k a b * (c a * c b) - ∑ a, ∑ b, W F j 0 k a b * (c a * c b) := by
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro a _
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro b _
      rw [e0 a b]; ring
    rw [e]; linarith
  hmean := by
    show ∑ a, pr F (T j k) a * xr F (T j k) (j k) a ≤ plimC
    rw [pr_xr_sum hF]
    unfold plimC; exact hlim

/-- single-step surplus at level `k` -/
noncomputable def EE (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (k : ℕ) : ℝ :=
  lamC * ∑ a : Finset (Fin n), ∑ b : Finset (Fin n),
      pr F (T j k) a * pr F (T j k) b * Rth 0 (XX F j k a) (XX F j k b)
    + (1 - lamC) * ∑ a : Finset (Fin n), ∑ b : Finset (Fin n),
      W F j thC k a b * Rth thC (XX F j k a) (XX F j k b)
    - ∑ a : Finset (Fin n), pr F (T j k) a * hb (XX F j k a)

/-- `H_k := Σ π hb x` -/
noncomputable def HH (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (k : ℕ) : ℝ :=
  ∑ a : Finset (Fin n), pr F (T j k) a * hb (XX F j k a)

/-- `Ψ_k := Σ π ψ_{t0} x` -/
noncomputable def PP (F : Finset (Finset (Fin n))) (j : ℕ → Fin n) (k : ℕ) : ℝ :=
  ∑ a : Finset (Fin n), pr F (T j k) a * psiC (XX F j k a)

theorem chainLift_Es (hF : F.Nonempty) (hj : Set.InjOn j (Finset.range n : Set ℕ)) {k : ℕ} (hk : k ≤ n)
    (hlim : freq F (j k) ≤ 19159 / 50000) : (chainLift hF hj hk hlim).Es = EE F j k := rfl

theorem chainLift_Hs (hF : F.Nonempty) (hj : Set.InjOn j (Finset.range n : Set ℕ)) {k : ℕ} (hk : k ≤ n)
    (hlim : freq F (j k) ≤ 19159 / 50000) : (chainLift hF hj hk hlim).Hs = HH F j k := rfl

theorem chainLift_Ps (hF : F.Nonempty) (hj : Set.InjOn j (Finset.range n : Set ℕ)) {k : ℕ} (hk : k ≤ n)
    (hlim : freq F (j k) ≤ 19159 / 50000) : (chainLift hF hj hk hlim).Ps = PP F j k := rfl

section perlevel

variable (hF : F.Nonempty) (hj : Set.InjOn j (Finset.range n : Set ℕ)) {k : ℕ} (hk : k ≤ n)
  (hlim : freq F (j k) ≤ 19159 / 50000)
include hF hj hk hlim

theorem EE_B1 (h : CertLfl) : -(33083 / 50000000) * HH F j k ≤ EE F j k :=
  (chainLift hF hj hk hlim).B1 h

theorem EE_B2 (h : CertCs) :
    -(33083 / 50000000) * HH F j k + (94691 / 2000000) * PP F j k ≤ EE F j k :=
  (chainLift hF hj hk hlim).B2 h

theorem EE_B3 (h : CertGt) (hH : HH F j k ≤ 3 / 10) : (152303 / 10000000) * HH F j k ≤ EE F j k :=
  (chainLift hF hj hk hlim).B3 h hH

theorem EE_B14 (h1 : CertLfl) (h4 : CertChi) :
    -(33083 / 50000000) * HH F j k + (36061 / 2000000) * max (HH F j k - 21 / 25) 0 ≤ EE F j k :=
  (chainLift hF hj hk hlim).B14 h1 h4

end perlevel

/-- `HH` is the entropy increment of level `k` -/
theorem HH_eq (hF : F.Nonempty) (hj : Set.InjOn j (Finset.range n : Set ℕ)) {k : ℕ} (hk : k < n) :
    HH F j k = jointEnt F (T j (k + 1)) - jointEnt F (T j k) :=
  (jointEnt_step hF hj hk).symm

/-- **Root inequality (3.1).** -/
theorem sum_EE_nonpos (hF : F.Nonempty) (hU : UnionClosed F)
    (hj : Set.InjOn j (Finset.range n : Set ℕ)) : ∑ k ∈ Finset.range n, EE F j k ≤ 0 := by
  have hs0 := coupling_bits (F := F) (j := j) hF hU le_rfl zero_le_one hj
  have hsθ := coupling_bits (F := F) (j := j) hF hU thC_nonneg thC_le_one hj
  have hsΔ : ∑ k ∈ Finset.range n, (jointEnt F (T j (k + 1)) - jointEnt F (T j k))
      = jointEnt F Finset.univ := jointEnt_telescope hF hj
  have hE : ∀ k ∈ Finset.range n, EE F j k
      = lamC * (∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j 0 k a b *
            hb (rr 0 (XX F j k a) (XX F j k b)))
        + (1 - lamC) * (∑ a : Finset (Fin n), ∑ b : Finset (Fin n), W F j thC k a b *
            hb (rr thC (XX F j k a) (XX F j k b)))
        - (jointEnt F (T j (k + 1)) - jointEnt F (T j k)) := by
    intro k hk
    have hk' : k < n := Finset.mem_range.mp hk
    rw [← HH_eq hF hj hk']
    unfold EE HH
    have e0 : ∀ a b, W F j 0 k a b = pr F (T j k) a * pr F (T j k) b := W_zero_eq hF hj k hk'.le
    simp only [e0]
    rfl
  rw [Finset.sum_congr rfl hE, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    ← Finset.mul_sum, hsΔ]
  have hl : lamC ≤ 1 := by unfold lamC; norm_num
  have hl0 : 0 ≤ lamC := by unfold lamC; norm_num
  have a1 := mul_le_mul_of_nonneg_left hs0 hl0
  have a2 := mul_le_mul_of_nonneg_left hsθ (sub_nonneg.mpr hl)
  nlinarith [a1, a2]

end chain

/-! ### `qTerm` as a prefix-class sum -/

lemma condMarg_eq_xr (F : Finset (Finset (Fin n))) (S : Finset (Fin n)) (e : Fin n) (A : Finset (Fin n)) :
    condMarg F S e A = xr F S e (A ∩ S) := by
  unfold condMarg xr cnt1 cnt cls
  rfl

theorem qTerm_eq {F : Finset (Finset (Fin n))} (hF : F.Nonempty) (t0 : ℝ) (S : Finset (Fin n)) (e : Fin n) :
    qTerm F t0 S e = ∑ a : Finset (Fin n), pr F S a * (max (xr F S e a - t0) 0 * hb (xr F S e a)) := by
  have hN : (F.card : ℝ) ≠ 0 := by exact_mod_cast hF.card_pos.ne'
  unfold qTerm
  have h1 : ∑ A ∈ F, max (condMarg F S e A - t0) 0 * hb (condMarg F S e A)
      = ∑ a : Finset (Fin n), (cnt F S a : ℝ) * (max (xr F S e a - t0) 0 * hb (xr F S e a)) := by
    rw [← Finset.sum_fiberwise_of_maps_to (s := F) (t := Finset.univ) (g := fun A => A ∩ S)
      (fun _ _ => Finset.mem_univ _)]
    apply Finset.sum_congr rfl
    intro a _
    have : ∀ A ∈ F.filter (fun A => A ∩ S = a),
        max (condMarg F S e A - t0) 0 * hb (condMarg F S e A)
          = max (xr F S e a - t0) 0 * hb (xr F S e a) := by
      intro A hA
      rw [condMarg_eq_xr, (Finset.mem_filter.mp hA).2]
    rw [Finset.sum_congr rfl this, Finset.sum_const, nsmul_eq_mul]
    rfl
  rw [h1, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro a _
  unfold pr
  ring

end UCFormal
