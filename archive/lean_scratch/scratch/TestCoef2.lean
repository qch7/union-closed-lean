import UCFormal.PcCoef
import UCFormal.PcBench3
open UCFormal.PCC
set_option maxRecDepth 100000
#eval IO.println s!"def hgLit : List I := {hgComp}"
theorem t1 : T_cs_2_24_25 = mkTask hgComp 1 2 24 25 := by decide +kernel
