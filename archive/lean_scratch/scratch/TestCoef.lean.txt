import UCFormal.PcCoef
import UCFormal.PcBench3
open UCFormal.PCC
#eval hgComp.length
#eval decide (mkTask hgComp 1 2 24 25 = T_cs_2_24_25)
#eval (mkTask hgComp 1 2 24 25).C.c
#eval (mkTask hgComp 1 2 24 25).sx.iw
#eval hgComp
