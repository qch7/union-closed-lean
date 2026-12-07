module

public import Mathlib

@[expose] public section

open MeasureTheory

namespace UCFormal

/-- Lebesgue measure restricted to `(0,1]`. -/
noncomputable def mu01 : Measure ℝ := volume.restrict (Set.Ioc (0:ℝ) 1)

instance : IsFiniteMeasure mu01 := by
  unfold mu01
  infer_instance

/-- Indicator of `(-∞, a)`. -/
noncomputable def ind (a : ℝ) : ℝ → ℝ := (Set.Iio a).indicator (fun _ => (1:ℝ))

lemma ind_mul (a b t : ℝ) : ind a t * ind b t = ind (min a b) t := by
  unfold ind
  by_cases ha : t < a <;> by_cases hb : t < b <;>
    simp [ha, hb, lt_min_iff]

lemma ind_integrable (a : ℝ) : Integrable (ind a) mu01 :=
  (integrable_const (1:ℝ)).indicator measurableSet_Iio

lemma ind_meas (a : ℝ) : Measurable (ind a) :=
  measurable_const.indicator measurableSet_Iio

lemma int_ind (a : ℝ) (h0 : 0 ≤ a) (h1 : a ≤ 1) : ∫ t, ind a t ∂mu01 = a := by
  unfold ind mu01
  rw [integral_indicator_const _ measurableSet_Iio]
  have : Set.Iio a ∩ Set.Ioc (0:ℝ) 1 = Set.Ioo 0 a := by
    ext t
    simp only [Set.mem_inter_iff, Set.mem_Iio, Set.mem_Ioc, Set.mem_Ioo]
    constructor
    · rintro ⟨h, h2, _⟩; exact ⟨h2, h⟩
    · rintro ⟨h2, h⟩; exact ⟨h, h2, by linarith⟩
  simp [Measure.real, Measure.restrict_apply measurableSet_Iio, this, h0]

theorem minKer_form {ι : Type*} [Fintype ι] (x : ι → ℝ) (hx0 : ∀ i, 0 ≤ x i) (hx1 : ∀ i, x i ≤ 1)
    (c : ι → ℝ) : 0 ≤ ∑ i, ∑ j, c i * (min (x i) (x j) - x i * x j) * c j := by
  set G : ℝ → ℝ := fun t => ∑ i, c i * ind (x i) t with hG
  have hGint : Integrable G mu01 :=
    integrable_finsetSum _ (fun i _ => (ind_integrable (x i)).const_mul (c i))
  have hG2 : ∀ t, G t ^ 2 = ∑ i, ∑ j, (c i * c j) * ind (min (x i) (x j)) t := by
    intro t
    simp only [hG, sq, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
    rw [← ind_mul]; ring
  have hG2int : Integrable (fun t => G t ^ 2) mu01 := by
    simp_rw [hG2]
    exact integrable_finsetSum _ (fun i _ => integrable_finsetSum _
      (fun j _ => (ind_integrable _).const_mul _))
  have hI2 : ∫ t, G t ^ 2 ∂mu01 = ∑ i, ∑ j, (c i * c j) * min (x i) (x j) := by
    simp_rw [hG2]
    rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _
      (fun j _ => (ind_integrable _).const_mul _))]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [integral_finsetSum _ (fun j _ => (ind_integrable _).const_mul _)]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    rw [integral_const_mul, int_ind _ (le_min (hx0 i) (hx0 j)) ((min_le_left _ _).trans (hx1 i))]
  have hI1 : ∫ t, G t ∂mu01 = ∑ i, c i * x i := by
    rw [hG]
    rw [integral_finsetSum _ (fun i _ => (ind_integrable (x i)).const_mul (c i))]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [integral_const_mul, int_ind _ (hx0 i) (hx1 i)]
  set m := ∫ t, G t ∂mu01 with hm
  have hnn : 0 ≤ ∫ t, (G t - m) ^ 2 ∂mu01 := integral_nonneg (fun t => sq_nonneg _)
  have hexp : ∫ t, (G t - m) ^ 2 ∂mu01 = ∫ t, G t ^ 2 ∂mu01 - m ^ 2 := by
    have : (fun t => (G t - m) ^ 2) = fun t => (G t ^ 2 + (-2 * m) * G t) + m ^ 2 := by
      funext t; ring
    rw [this, integral_add (f := fun t => G t ^ 2 + (-2 * m) * G t) (g := fun _ => m ^ 2)
      (hG2int.add (hGint.const_mul _)) (integrable_const _),
      integral_add (f := fun t => G t ^ 2) (g := fun t => (-2 * m) * G t)
      hG2int (hGint.const_mul _), integral_const_mul]
    simp [Measure.real]
    have h1 : mu01 Set.univ = 1 := by
      simp [mu01, Measure.restrict_apply_univ]
    rw [h1]
    simp only [ENNReal.toReal_one, one_smul, smul_eq_mul]
    rw [← hm]; ring
  have key : ∑ i, ∑ j, c i * (min (x i) (x j) - x i * x j) * c j
      = ∫ t, G t ^ 2 ∂mu01 - m ^ 2 := by
    rw [hI2, hI1, sq, Finset.sum_mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    ring
  rw [key, ← hexp]
  exact hnn

end UCFormal
