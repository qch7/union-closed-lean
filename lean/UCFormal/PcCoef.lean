module

public import UCFormal.PcComp
public import UCFormal.PcData

@[expose] public section

/-!
# The coefficients of the interior tasks, computed from the certificate data (computation only)

Everything is written once over an abstract carrier `α` with operations `Ops α`; it is instantiated with
intervals `I` (kernel-computable, used to build the `Task`s) and with `ℝ` (exact, used in `PcReduce`
to identify `F(z)` with the pointwise inequalities).  Mirrors `coeffs` / `side` of `pc_proto/int2_proto.py`.

Affine forms `Lin` and quadratic forms `Quad` in the six variables `z = (x, y, k_x, k_y, h(s), h(r))`.
-/

namespace UCFormal.PCC

open UCFormal.FC UCFormal.PC

structure Ops (α : Type) where
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  inv : α → α
  zero : α
  one : α

def iops : Ops I := ⟨FC.add, FC.sub, FC.mul, invI, zero, oneI⟩

/-- `c + Σ a_k z_k` -/
structure Lin (α : Type) where
  c : α
  a : Nat → α

/-- `c + Σ a_k z_k + Σ_{k ≤ l} q_kl z_k z_l` -/
structure Quad (α : Type) where
  c : α
  a : Nat → α
  q : Nat → Nat → α

section
variable {α : Type} (O : Ops α)

def Lin.var (k : Nat) : Lin α := ⟨O.zero, fun j => if j = k then O.one else O.zero⟩
def Lin.cst (c : α) : Lin α := ⟨c, fun _ => O.zero⟩
def Lin.add (A B : Lin α) : Lin α := ⟨O.add A.c B.c, fun k => O.add (A.a k) (B.a k)⟩
def Lin.sub (A B : Lin α) : Lin α := ⟨O.sub A.c B.c, fun k => O.sub (A.a k) (B.a k)⟩
def Lin.scale (s : α) (A : Lin α) : Lin α := ⟨O.mul s A.c, fun k => O.mul s (A.a k)⟩

def Quad.of (A : Lin α) : Quad α := ⟨A.c, A.a, fun _ _ => O.zero⟩
def Quad.add (A B : Quad α) : Quad α :=
  ⟨O.add A.c B.c, fun k => O.add (A.a k) (B.a k), fun k l => O.add (A.q k l) (B.q k l)⟩
def Quad.sub (A B : Quad α) : Quad α :=
  ⟨O.sub A.c B.c, fun k => O.sub (A.a k) (B.a k), fun k l => O.sub (A.q k l) (B.q k l)⟩
def Quad.scale (s : α) (A : Quad α) : Quad α :=
  ⟨O.mul s A.c, fun k => O.mul s (A.a k), fun k l => O.mul s (A.q k l)⟩
/-- product of two affine forms -/
def Quad.prod (A B : Lin α) : Quad α :=
  ⟨O.mul A.c B.c, fun k => O.add (O.mul A.c (B.a k)) (O.mul B.c (A.a k)),
   fun k l => if k = l then O.mul (A.a k) (B.a k)
     else if k < l then O.add (O.mul (A.a k) (B.a l)) (O.mul (A.a l) (B.a k)) else O.zero⟩

/-- per-coordinate input: `a0, a1 = h(g_i), h(g_{i+1})` (ordinary cell) or `g_i, g_{i+1}` (cells 32, 33),
and the certificate coefficients at the two nodes -/
structure SideIn (α : Type) where
  spec : Bool
  a0 : α
  a1 : α
  phi0 : α
  phi1 : α
  w0 : α
  w1 : α
  v0 : α
  v1 : α

structure SideL (α : Type) where
  tl : Lin α
  om : Lin α
  h : Lin α
  phi : Lin α
  w : Lin α
  v : Lin α

/-- `tl`, `1 − tl`, `h`, `φ`, `w`, `v` as affine forms; `vt` = index of the coordinate, `vh` = of its `k` -/
def mkSide (s : SideIn α) (vt vh : Nat) : SideL α :=
  let W := O.sub s.a1 s.a0
  let tl := if s.spec then Lin.scale O (O.inv W) (Lin.sub O (Lin.var O vt) (Lin.cst O s.a0)) else Lin.var O vh
  let h := if s.spec then Lin.var O vh else Lin.add O (Lin.cst O s.a0) (Lin.scale O W tl)
  let om := Lin.sub O (Lin.cst O O.one) tl
  let ip := fun c0 c1 => Lin.add O (Lin.scale O c0 om) (Lin.scale O c1 tl)
  ⟨tl, om, h, ip s.phi0 s.phi1, ip s.w0 s.w1, ip s.v0 s.v1⟩

/-- global constants -/
structure Cst (α : Type) where
  lam : α
  oml : α
  pl : α
  t0 : α
  dl : α
  Hc : α
  Lf : α
  cs : α
  gt : α
  chi : α
  half : α

/-- input of one cell pair -/
structure PairIn (α : Type) where
  sx : SideIn α
  sy : SideIn α
  P00 : α
  P01 : α
  P10 : α
  P11 : α
  S00 : α
  S01 : α
  S10 : α
  S11 : α

/-- `F` for `G_which` of certificate `nm` (0 Lfl, 1 cs, 2 gt, 3 chi) on cell pair `(i, j)` -/
def coeffsG (K : Cst α) (nm which i j : Nat) (D : PairIn α) : Quad α :=
  let sx := mkSide O D.sx 0 2
  let sy := mkSide O D.sy 1 3
  let Pq := Quad.add O (Quad.add O (Quad.add O (Quad.scale O D.P00 (Quad.prod O sx.om sy.om))
    (Quad.scale O D.P01 (Quad.prod O sx.om sy.tl))) (Quad.scale O D.P10 (Quad.prod O sx.tl sy.om)))
    (Quad.scale O D.P11 (Quad.prod O sx.tl sy.tl))
  let Sq := Quad.add O (Quad.add O (Quad.add O (Quad.scale O D.S00 (Quad.prod O sx.om sy.om))
    (Quad.scale O D.S01 (Quad.prod O sx.om sy.tl))) (Quad.scale O D.S10 (Quad.prod O sx.tl sy.om)))
    (Quad.scale O D.S11 (Quad.prod O sx.tl sy.tl))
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

/-! ## the interval instance -/

/-- grid numerators over `10^6` -/
def gN : List Nat := [0, 2000, 10000, 30000, 60000, 90000, 115000, 145000, 180000, 215000, 245000, 270000,
  286000, 293500, 301000, 308500, 316000, 323500, 331000, 332000, 338500, 346000, 353500, 361000, 368500,
  376000, 383500, 391000, 398500, 406000, 416000, 435000, 460000, 500000, 540000, 600000, 680000, 760000,
  840000, 900000, 950000, 980000, 995000, 999000, 1000000]

def gn (k : Nat) : Nat := gN.getD k 1000000
def qI (n d : Nat) : I := (flq n d, ceq n d)
def gI (k : Nat) : I := qI (gn k) 1000000
/-- `m / 2^96` at scale `2^80` -/
def dI (m : Int) : I := (m / 65536, cdiv m 65536)

def isSpec (i : Nat) : Bool := i == 32 || i == 33

def cP : Nat → List (List Int)
  | 0 => Lfl_P | 1 => cs_P | 2 => gt_P | _ => chi_P
def cS : Nat → List (List Int)
  | 0 => Lfl_S | 1 => cs_S | 2 => gt_S | _ => chi_S
def cphi : Nat → List Int
  | 0 => Lfl_phi | 1 => cs_phi | 2 => gt_phi | _ => chi_phi
def cw : Nat → List Int
  | 0 => Lfl_w | 1 => cs_w | 2 => gt_w | _ => chi_w
def cv : Nat → List Int
  | 0 => Lfl_v | 1 => cs_v | 2 => gt_v | _ => chi_v

def KI : Cst I := ⟨qI 209 250, qI 41 250, qI 19159 50000, qI 83 250, qI 3 10, qI 21 25, qI 33083 50000000,
  qI 94691 2000000, qI 152303 10000000, qI 36061 2000000, qI 1 2⟩

/-- the per-cell input, given the table `hg` of enclosures of `h(g_k)` -/
def sideI (hg : List I) (nm i : Nat) : SideIn I :=
  let sp := isSpec i
  ⟨sp, if sp then gI i else hg.getD i zero, if sp then gI (i + 1) else hg.getD (i + 1) zero,
    dI ((cphi nm).getD i 0), dI ((cphi nm).getD (i + 1) 0), dI ((cw nm).getD i 0), dI ((cw nm).getD (i + 1) 0),
    dI ((cv nm).getD i 0), dI ((cv nm).getD (i + 1) 0)⟩

def entI (M : List (List Int)) (a b : Nat) : I := dI ((M.getD a []).getD b 0)

def pairI (hg : List I) (nm i j : Nat) : PairIn I :=
  ⟨sideI hg nm i, sideI hg nm j, entI (cP nm) i j, entI (cP nm) i (j + 1), entI (cP nm) (i + 1) j,
    entI (cP nm) (i + 1) (j + 1), entI (cS nm) i j, entI (cS nm) i (j + 1), entI (cS nm) (i + 1) j,
    entI (cS nm) (i + 1) (j + 1)⟩

def toCoef (Q : Quad I) : Coef :=
  ⟨Q.c, (List.range 6).map Q.a, (List.range 6).map fun k => (List.range 6).map (Q.q k)⟩

def toSide (s : SideIn I) : Side :=
  if s.spec then ⟨true, zero, zero⟩ else ⟨false, s.a0, invI (sub s.a1 s.a0)⟩

def mkTask (hg : List I) (nm which i j : Nat) : Task :=
  let D := pairI hg nm i j
  ⟨toCoef (coeffsG iops KI nm which i j D), toSide D.sx, toSide D.sy, i == j, gn i, gn (i + 1), gn j, gn (j + 1)⟩

/-- the enclosures of `h(g_k)`, `1 ≤ k ≤ 43`, as computed by `hJ` -/
def hgComp : List I := (List.range 45).map fun k => if 1 ≤ k ∧ k ≤ 43 then (hJ (gI k)).1 else zero

deriving instance DecidableEq for Side
deriving instance DecidableEq for Coef
deriving instance DecidableEq for Task

end UCFormal.PCC
