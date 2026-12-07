import UCFormal.PcCoef
open UCFormal.PCC UCFormal.FC
def showI (x : UCFormal.FC.I) : String := s!"[{x.1},{x.2}]"
def showT (T : Task) : String :=
  let C := T.C
  let a := ",".intercalate (C.a.map showI)
  let q := ",".intercalate (C.q.map fun r => "[" ++ ",".intercalate (r.map showI) ++ "]")
  s!"\{\"c\":{showI C.c},\"a\":[{a}],\"q\":[{q}],\"sx\":[{T.sx.spec},{showI T.sx.hg},{showI T.sx.iw}],\"sy\":[{T.sy.spec},{showI T.sy.hg},{showI T.sy.iw}]}"
def tasks : List (Nat × Nat × Nat × Nat) :=
  [(1,2,24,25),(0,1,3,7),(0,2,32,33),(1,2,18,19),(1,2,19,40),(2,2,31,32),(3,2,33,33),(3,1,1,42),(2,2,5,5),(1,2,42,42),(3,2,10,34)]
#eval IO.println ("[" ++ ",".intercalate (tasks.map fun (n,w,i,j) => showT (mkTask hgComp n w i j)) ++ "]")
