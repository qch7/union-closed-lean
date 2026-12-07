module

public import UCFormal.PcReduce3

@[expose] public section

/-! End-to-end on one cell pair, with no trusted data: certificate `cs`, second inequality, cells 24 × 25.
The kernel computes the task from `PcData`, checks it, and the reduction lemma gives the real inequality. -/

namespace UCFormal.PCC

open UCFormal.PC

theorem chk_mk_cs_2_24_25 : chk (mkTask hgComp 1 2 24 25) 0 0 0 40 = true := by decide +kernel

theorem demo2_cs_2_24_25 {x y : ℝ} (hx0 : g 24 ≤ x) (hx1 : x ≤ g 25) (hy0 : g 25 ≤ y) (hy1 : y ≤ g 26)
    (hxy : x ≤ y) : 0 ≤ Ge 1 2 x y :=
  task_sound (by norm_num) (by norm_num) (by norm_num) chk_mk_cs_2_24_25 hx0 hx1 hy0 hy1 hxy

end UCFormal.PCC

#print axioms UCFormal.PCC.demo2_cs_2_24_25
#print axioms UCFormal.PCC.task_sound
