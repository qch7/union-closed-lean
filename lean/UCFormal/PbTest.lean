module

public import UCFormal.PbComp

@[expose] public section
namespace UCFormal.PCC
open UCFormal.FC
def tst (nm w i j : Nat) : List Int × I × I :=
  let C := coefB nm w i j
  let x0 : QN := (gn i, 1000000); let x1 : QN := (gn (i+1), 1000000)
  let y0 : QN := (gn j, 1000000); let y1 : QN := (gn (j+1), 1000000)
  let Z := atoms4 x0 x1 y0 y1
  ((candBox C w i j (linOk C (relK w)) x0 x1 y0 y1).map (fun G => slopeLow G Z), get Z 2, get Z 4)
/- Debugging evaluations. They ran with the interpreter before the files were ported to the module
system; in module form `#eval` cannot find the compiled code of imported definitions, so they are
commented out. Nothing depends on this file.
#eval tst 3 2 22 43
#eval tst 0 1 0 5
#eval tst 1 2 0 42
#eval tst 2 1 43 43
#eval tst 0 2 32 43
#eval slopeLow (scaleC (relax00 (coefB 0 1 0 0) 1 (omHi (1, 2))) (segI (1, 2, 4))) (zbox (segI (1, 2, 4)))
-/
end UCFormal.PCC
