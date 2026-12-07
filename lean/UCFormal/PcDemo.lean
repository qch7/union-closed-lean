module

public import UCFormal.PcSound7
public import UCFormal.PcBench3

@[expose] public section

/-! End-to-end check of the pipeline on one task (cs, G2, cells 24 × 25): kernel check ⇒ `G ≥ 0`. -/

namespace UCFormal.PCC

theorem demo_cs_2_24_25 (RT : RTask) (hT : TMem T_cs_2_24_25 RT) {x y : ℝ}
    (hx0 : (T_cs_2_24_25.pi : ℝ) / 1000000 ≤ x) (hx1 : x ≤ (T_cs_2_24_25.pi1 : ℝ) / 1000000)
    (hy0 : (T_cs_2_24_25.pj : ℝ) / 1000000 ≤ y) (hy1 : y ≤ (T_cs_2_24_25.pj1 : ℝ) / 1000000) :
    0 ≤ Gr RT x y :=
  cellO_sound hT rfl (by decide) (by decide) chk_cs_2_24_25 hx0 hx1 hy0 hy1

end UCFormal.PCC

#print axioms UCFormal.PCC.demo_cs_2_24_25
#print axioms UCFormal.PCC.cellD_sound
