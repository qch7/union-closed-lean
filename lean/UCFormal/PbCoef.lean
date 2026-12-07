module

public import UCFormal.PcCoef

@[expose] public section

/-!
# Boundary cells: the coefficients in eight atoms (computation only)

On a cell pair `(i, j)` with `0 ≤ i ≤ j ≤ 43` every pointwise inequality is a quadratic polynomial in
`z = (x, y, p_x, p_y, h(s), h(r), h(x), h(y))`, where `p = t_psd` on cell 0 (`= √(h/h(g_1))`).
The interpolation coordinate of a side is `t_lin = (c − a0)/(a1 − a0)` with `c = x` (cells 32, 33) or
`c = h(x)` (all other cells, including 0 and 43 where `h(g_0) = h(g_44) = 0`); `t_psd = p` on cell 0 and
`t_psd = t_lin` elsewhere.  Same algebra as `coeffsG`, over the same carriers `Ops α`.
-/

namespace UCFormal.PCC

open UCFormal.FC UCFormal.PC

structure SideB (α : Type) where
  tl : Lin α
  om : Lin α
  tp : Lin α
  omp : Lin α
  h : Lin α
  phi : Lin α
  w : Lin α
  v : Lin α

section
variable {α : Type} (O : Ops α)

/-- side in eight atoms: coordinate atom `vc`, psd atom `vp`, entropy atom `vh`; on the last cell (`top`)
`1 − t_lin = (a1 − c)/(a1 − a0)` is formed first, so that the constant terms at `x = 1` are exact -/
def mkSideB (s : SideIn α) (psd top : Bool) (vc vp vh : Nat) : SideB α :=
  let W := O.sub s.a1 s.a0
  let base := if s.spec then Lin.var O vc else Lin.var O vh
  let tl := if top then Lin.sub O (Lin.cst O O.one) (Lin.scale O (O.inv W) (Lin.sub O (Lin.cst O s.a1) base))
    else Lin.scale O (O.inv W) (Lin.sub O base (Lin.cst O s.a0))
  let tp := if psd then Lin.var O vp else tl
  let om := if top then Lin.scale O (O.inv W) (Lin.sub O (Lin.cst O s.a1) base) else Lin.sub O (Lin.cst O O.one) tl
  let omp := Lin.sub O (Lin.cst O O.one) tp
  let ip := fun c0 c1 => Lin.add O (Lin.scale O c0 om) (Lin.scale O c1 tl)
  ⟨tl, om, tp, omp, Lin.var O vh, ip s.phi0 s.phi1, ip s.w0 s.w1, ip s.v0 s.v1⟩

/-- `F` for `G_which` of certificate `nm` on the cell pair `(i, j)`, eight atoms -/
def coeffsB (K : Cst α) (nm which i j : Nat) (D : PairIn α) : Quad α :=
  let sx := mkSideB O D.sx (i == 0) (i == 43) 0 2 6
  let sy := mkSideB O D.sy (j == 0) (j == 43) 1 3 7
  let Pq := Quad.add O (Quad.add O (Quad.add O (Quad.scale O D.P00 (Quad.prod O sx.omp sy.omp))
    (Quad.scale O D.P01 (Quad.prod O sx.omp sy.tp))) (Quad.scale O D.P10 (Quad.prod O sx.tp sy.omp)))
    (Quad.scale O D.P11 (Quad.prod O sx.tp sy.tp))
  let Sq := Quad.add O (Quad.add O (Quad.add O (Quad.scale O D.S00 (Quad.prod O sx.omp sy.omp))
    (Quad.scale O D.S01 (Quad.prod O sx.omp sy.tp))) (Quad.scale O D.S10 (Quad.prod O sx.tp sy.omp)))
    (Quad.scale O D.S11 (Quad.prod O sx.tp sy.tp))
  let X := Lin.var O 0
  let Y := Lin.var O 1
  let hs := Lin.var O 4
  let hr := Lin.var O 5
  let hsum := Lin.scale O K.half (Lin.add O sx.h sy.h)
  let Qv := Quad.sub O (Quad.sub O (Quad.sub O (Quad.sub O
      (Quad.add O (Quad.of O (Lin.scale O K.lam hs))
        (Quad.scale O K.oml (Quad.add O (Quad.add O Pq (Quad.of O sx.phi)) (Quad.of O sy.phi))))
      (Quad.of O hsum)) Sq)
      (Quad.prod O (Lin.sub O (Lin.cst O K.pl) X) sy.w)) (Quad.prod O (Lin.sub O (Lin.cst O K.pl) Y) sx.w)
  if which = 1 then
    Quad.sub O (Quad.sub O (Quad.sub O (Quad.of O hr) Pq) (Quad.of O sx.phi)) (Quad.of O sy.phi)
  else if nm = 0 then
    Quad.add O Qv (Quad.of O (Lin.scale O K.Lf hsum))
  else if nm = 1 then
    let g2 := Quad.add O Qv (Quad.of O (Lin.scale O K.Lf hsum))
    let ch := O.mul K.cs K.half
    let g3 := if 19 ≤ i then Quad.sub O g2 (Quad.scale O ch (Quad.prod O (Lin.sub O X (Lin.cst O K.t0)) sx.h))
      else g2
    if 19 ≤ j then Quad.sub O g3 (Quad.scale O ch (Quad.prod O (Lin.sub O Y (Lin.cst O K.t0)) sy.h)) else g3
  else if nm = 2 then
    Quad.sub O (Quad.sub O (Quad.sub O Qv (Quad.of O (Lin.scale O K.gt hsum)))
      (Quad.prod O (Lin.sub O (Lin.cst O K.dl) sx.h) sy.v)) (Quad.prod O (Lin.sub O (Lin.cst O K.dl) sy.h) sx.v)
  else
    Quad.sub O (Quad.sub O (Quad.sub O (Quad.add O Qv (Quad.of O (Lin.scale O K.Lf hsum)))
      (Quad.of O (Lin.scale O K.chi (Lin.sub O hsum (Lin.cst O K.Hc)))))
      (Quad.prod O (Lin.sub O sx.h (Lin.cst O K.Hc)) sy.v)) (Quad.prod O (Lin.sub O sy.h (Lin.cst O K.Hc)) sx.v)

end

def toCoef8 (Q : Quad I) : Coef :=
  ⟨Q.c, (List.range 8).map Q.a, (List.range 8).map fun k => (List.range 8).map (Q.q k)⟩

/-- the boundary coefficients from the data (any `0 ≤ i, j ≤ 43`) -/
def coefB (nm which i j : Nat) : Coef := toCoef8 (coeffsB iops KI nm which i j (pairI hgComp nm i j))

end UCFormal.PCC
