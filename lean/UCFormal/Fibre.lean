module

public import Mathlib
public import UCFormal.ChainLift
public import UCFormal.SingleEnt
public import UCFormal.Thm42Ent

@[expose] public section

/-!
# Fibres of a union-closed family over a coordinate set `S`, and the conditional-entropy chain rule

`fib F S a = {B ∈ F | B ∩ S = a}` is again union-closed, `freq (fib F S a) e = xr F S e a`, coordinates in `S` are
constant on it (entropy 0), and for `S ⊆ P`
    `Σ_a π_S(a) · H(fib a; P) = H(F; P) − H(F; S)`.   No `sorry`.
-/

open Finset

namespace UCFormal

variable {n : ℕ}

def fib (F : Finset (Finset (Fin n))) (S a : Finset (Fin n)) : Finset (Finset (Fin n)) :=
  F.filter fun B => B ∩ S = a

lemma card_fib (F : Finset (Finset (Fin n))) (S a : Finset (Fin n)) : (fib F S a).card = cnt F S a := rfl

lemma fib_union {F : Finset (Finset (Fin n))} (hU : UnionClosed F) (S a : Finset (Fin n)) :
    UnionClosed (fib F S a) := by
  intro A hA B hB
  simp only [fib, Finset.mem_filter] at hA hB ⊢
  refine ⟨hU A hA.1 B hB.1, ?_⟩
  rw [Finset.union_inter_distrib_right, hA.2, hB.2, Finset.union_self]

lemma freq_fib (F : Finset (Finset (Fin n))) (S a : Finset (Fin n)) (e : Fin n) :
    freq (fib F S a) e = xr F S e a := by
  unfold freq xr cnt1 cnt fib
  rw [Finset.filter_filter]

lemma freq_le_one {G : Finset (Finset (Fin n))} (e : Fin n) : freq G e ≤ 1 := by
  unfold freq
  exact div_le_one_of_le₀ (by exact_mod_cast Finset.card_filter_le _ _) (Nat.cast_nonneg _)

lemma Ent_fib_sub (F : Finset (Finset (Fin n))) (S a : Finset (Fin n)) {P : Finset (Fin n)} (hP : P ⊆ S) :
    Ent (fib F S a) P = 0 := by
  unfold Ent
  have : ∀ A ∈ fib F S a, Real.log (((fib F S a).card : ℝ) / cls (fib F S a) P A) = 0 := by
    intro A hA
    have hA' := (Finset.mem_filter.mp hA).2
    have hfilt : (fib F S a).filter (fun B => B ∩ P = A ∩ P) = fib F S a := by
      apply Finset.filter_true_of_mem
      intro B hB
      have hB' := (Finset.mem_filter.mp hB).2
      rw [inter_sub_eq hP (X := B), inter_sub_eq hP (X := A), hB', hA']
    have hc : cls (fib F S a) P A = (fib F S a).card := by
      unfold cls; rw [hfilt]
    have hpos : (0 : ℝ) < (fib F S a).card := by
      exact_mod_cast Finset.card_pos.mpr ⟨A, hA⟩
    rw [hc, div_self hpos.ne']; simp
  rw [Finset.sum_eq_zero this]; simp

lemma jointEnt_fib_sub (F : Finset (Finset (Fin n))) (S a : Finset (Fin n)) {P : Finset (Fin n)}
    (hP : P ⊆ S) : jointEnt (fib F S a) P = 0 := by
  unfold jointEnt; rw [Ent_fib_sub F S a hP]; simp

lemma log_ratio_sub (N p s : ℝ) (hN : 0 < N) (hp : 0 < p) (hs : 0 < s) :
    Real.log (N / p) - Real.log (N / s) = Real.log (s / p) := by
  rw [← Real.log_div (by positivity) (by positivity)]
  congr 1
  field_simp

theorem chain_nat {F : Finset (Finset (Fin n))} (hF : F.Nonempty) {S P : Finset (Fin n)} (hSP : S ⊆ P) :
    ∑ a : Finset (Fin n), pr F S a * Ent (fib F S a) P = Ent F P - Ent F S := by
  have hN : (0 : ℝ) < F.card := by exact_mod_cast hF.card_pos
  have hper : ∀ a : Finset (Fin n), pr F S a * Ent (fib F S a) P
      = (∑ A ∈ fib F S a, Real.log ((cls F S A : ℝ) / cls F P A)) / F.card := by
    intro a
    by_cases hc : cnt F S a = 0
    · have hf : fib F S a = ∅ := Finset.card_eq_zero.mp hc
      simp [pr, hc, hf]
    · have hcpos : (0 : ℝ) < cnt F S a := by exact_mod_cast Nat.pos_of_ne_zero hc
      have hcs : ∀ A ∈ fib F S a, (cnt F S a) = cls F S A := by
        intro A hA
        have := (Finset.mem_filter.mp hA).2
        unfold cls cnt; rw [this]
      have hcl : ∀ A ∈ fib F S a, cls (fib F S a) P A = cls F P A := by
        intro A hA
        have hA' := (Finset.mem_filter.mp hA).2
        unfold cls fib
        rw [Finset.filter_filter]
        congr 1
        apply Finset.filter_congr
        intro B _
        constructor
        · exact fun h => h.2
        · intro h
          refine ⟨?_, h⟩
          rw [inter_sub_eq hSP (X := B), h, ← inter_sub_eq hSP, hA']
      have hEnt : Ent (fib F S a) P
          = (∑ A ∈ fib F S a, Real.log ((cls F S A : ℝ) / cls F P A)) / cnt F S a := by
        unfold Ent
        rw [card_fib]
        congr 1
        apply Finset.sum_congr rfl
        intro A hA
        rw [hcl A hA, ← hcs A hA]
      rw [hEnt]
      unfold pr
      field_simp
  rw [Finset.sum_congr rfl (fun a _ => hper a), ← Finset.sum_div]
  have hfib : ∑ a : Finset (Fin n), ∑ A ∈ fib F S a, Real.log ((cls F S A : ℝ) / cls F P A)
      = ∑ A ∈ F, Real.log ((cls F S A : ℝ) / cls F P A) := by
    rw [← Finset.sum_fiberwise_of_maps_to (s := F) (t := Finset.univ) (g := fun A => A ∩ S)
      (fun _ _ => Finset.mem_univ _)]
    rfl
  rw [hfib]
  unfold Ent
  rw [← sub_div]
  congr 1
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro A hA
  have h1 : (0 : ℝ) < cls F P A := by exact_mod_cast cls_pos hA P
  have h2 : (0 : ℝ) < cls F S A := by exact_mod_cast cls_pos hA S
  rw [log_ratio_sub _ _ _ hN h1 h2]

theorem chain_bits {F : Finset (Finset (Fin n))} (hF : F.Nonempty) {S P : Finset (Fin n)} (hSP : S ⊆ P) :
    ∑ a : Finset (Fin n), pr F S a * jointEnt (fib F S a) P = jointEnt F P - jointEnt F S := by
  unfold jointEnt
  rw [← sub_div, ← chain_nat hF hSP, Finset.sum_div]
  apply Finset.sum_congr rfl; intro a _; ring

end UCFormal
