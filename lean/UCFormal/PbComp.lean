module

public import UCFormal.PbCoef

@[expose] public section

/-!
# Boundary cells: kernel-computable box checks (computation only)

* `slopeLow C Z`: lower end of an enclosure of `F(z)` over the atom box `Z` (eight atoms) by the
  telescoping slope form `F(z) = F(a) + Σ_k (z_k − a_k) ∂_k F(z_0..z_{k−1}, (z_k+a_k)/2, a_{k+1}..)`
  (exact for quadratic `F`; the anchor `a` is a point chosen from the sign of the gradient over `Z`).
* atom boxes from rational endpoints (monotonicity of `s`, `r`, unimodality of `h`, integer square roots).
* relaxations of `h(s)` / `h(r)` (cell 43: concavity; cell 0: tangent bound), the blow-up of the corner
  `(0,0)` (`τ_x = t·s`, `τ_y = s`, divide by `s²`), and split trees.
Mirrors `bdry_proto/pb_proto.py`.
-/

namespace UCFormal.PCC

open UCFormal.FC

/-! ## slope-form box test in eight atoms -/

def sum8 (f : Nat → I) : I := (List.range 8).foldr (fun k acc => add (f k) acc) zero

def Fval8 (C : Coef) (z : List I) : I :=
  add C.c (add (sum8 fun k => mul (get C.a k) (get z k))
    (sum8 fun k => sum8 fun l => if k ≤ l then mul (get2 C.q k l) (mul (get z k) (get z l)) else zero))

/-- `∂F/∂z_k` -/
def gradK (C : Coef) (z : List I) (k : Nat) : I := add (get C.a k) (sum8 fun l => mul (Mq C.q k l) (get z l))

def anchor (D Z : I) : I :=
  if 0 ≤ D.1 then (Z.1, Z.1) else if D.2 ≤ 0 then (Z.2, Z.2) else ((Z.1 + Z.2) / 2, (Z.1 + Z.2) / 2)

/-- encloses `(a + z)/2` -/
def halfHull (A Z : I) : I := ((A.1 + Z.1) / 2, cdiv (A.2 + Z.2) 2)

def wvec (Z A : List I) (k : Nat) : List I :=
  (List.range 8).map fun l => if l < k then get Z l else if l = k then halfHull (get A k) (get Z k) else get A l

def slopeLow (C : Coef) (Z : List I) : Int :=
  let A := (List.range 8).map fun k => anchor (gradK C Z k) (get Z k)
  (add (Fval8 C A) (sum8 fun k => mul (gradK C (wvec Z A k) k) (sub (get Z k) (get A k)))).1

/-! ## rationals, entropy at rational points, atom boxes -/

/-- a rational `n / d` -/
abbrev QN := Nat × Nat

def qiv (q : QN) : I := qI q.1 q.2

/-- `2^60` -/
def p60 : Nat := 1152921504606846976

def hTiny : Int := (hJ (qI 1 p60)).1.2

/-- enclosure of `h(n/d)`, `n ≤ d` -/
def hPt (q : QN) : I :=
  if q.1 = 0 ∨ q.2 ≤ q.1 then zero
  else if Nat.min q.1 (q.2 - q.1) * p60 < q.2 then (0, hTiny)
  else if posT (qiv q) then (hJ (qiv q)).1 else (0, one)

/-- enclosure of `h` over `[q0, q1] ⊂ [0, 1]` -/
def hRange (q0 q1 : QN) : I :=
  if 2 * q1.1 ≤ q1.2 then ((hPt q0).1, (hPt q1).2)
  else if q0.2 ≤ 2 * q0.1 then ((hPt q1).1, (hPt q0).2)
  else (imin (hPt q0).1 (hPt q1).1, one)

/-- `s = 1 − (1−x)(1−y)` and `r = θ y + (1−θ) s` at rational points -/
def sOf (x y : QN) : QN := (x.1 * y.2 + y.1 * x.2 - x.1 * y.1, x.2 * y.2)
def rOf (x y : QN) : QN := (4 * (y.1 * x.2) + 21 * (sOf x y).1, 25 * (x.2 * y.2))

def qadd (a b : QN) : QN := (a.1 * b.2 + b.1 * a.2, a.2 * b.2)
def qlt (a b : QN) : Bool := decide (a.1 * b.2 < b.1 * a.2)
def qmin (a b : QN) : QN := if qlt b a then b else a

def isqrtAux : Nat → Nat → Nat → Nat
  | 0, r, n => if (r + 1) * (r + 1) ≤ n then r + 1 else r
  | b + 1, r, n =>
    let c := r + Nat.pow 2 (b + 1)
    isqrtAux b (if c * c ≤ n then c else r) n

def isqrt (n : Nat) : Nat := isqrtAux (Nat.log2 n / 2 + 1) 0 n

/-- `(lo, hi)` with `lo² ≤ n ≤ hi²` -/
def sqrtB (n : Nat) : Nat × Nat :=
  let r := isqrt n
  (if r * r ≤ n then r else 0, if n ≤ (r + 1) * (r + 1) then r + 1 else n + 1)

/-- encloses `√(h/g)` for `h ∈ H`, `g ∈ G`, `0 < G` -/
def sqrtI (H G : I) : I :=
  let T := divI H G
  (Int.ofNat (sqrtB (T.1.toNat * oneN)).1, Int.ofNat (sqrtB (T.2.toNat * oneN)).2)

def hg1I : I := hgComp.getD 1 zero

/-- the atom box over `[x0, x1] × [y0, y1]` -/
def atoms4 (x0 x1 y0 y1 : QN) : List I :=
  let HX := hRange x0 x1
  let HY := hRange y0 y1
  [((qiv x0).1, (qiv x1).2), ((qiv y0).1, (qiv y1).2), sqrtI HX hg1I, sqrtI HY hg1I,
   hRange (sOf x0 y0) (sOf x1 y1), hRange (rOf x0 y0) (rOf x1 y1), HX, HY]

/-! ## relaxations -/

def setA (C : Coef) (k : Nat) (v : I) : Coef :=
  ⟨C.c, (List.range 8).map (fun l => if l = k then v else get C.a l), C.q⟩
def addA (C : Coef) (k : Nat) (v : I) : Coef := setA C k (add (get C.a k) v)
def addQ (C : Coef) (k l : Nat) (v : I) : Coef :=
  ⟨C.c, C.a, (List.range 8).map fun i => (List.range 8).map fun j =>
    if i = k ∧ j = l then add (get2 C.q i j) v else get2 C.q i j⟩

/-- the `h`-atom of the relaxed `h(s)` (`G_2`) or `h(r)` (`G_1`) -/
def relK (which : Nat) : Nat := if which = 1 then 5 else 4

/-- the coefficient of atom `k` is `≥ 0` and atom `k` enters linearly -/
def linOk (C : Coef) (k : Nat) : Bool :=
  decide (0 ≤ (get C.a k).1) && (List.range 8).all fun l => get2 C.q k l == zero && get2 C.q l k == zero

/-- atom `k` does not occur -/
def absOk (C : Coef) (k : Nat) : Bool :=
  get C.a k == zero && (List.range 8).all fun l => get2 C.q k l == zero && get2 C.q l k == zero

/-- `k₀ = 1` (`s = y + x(1−y)`) or `1 − θ` (`r = y + (1−θ) x (1−y)`) -/
def k0I (which : Nat) : I := if which = 2 then oneI else omtP

def setC (C : Coef) (v : I) : Coef := ⟨v, C.a, C.q⟩

/-- tangent at `s` (KL ≥ 0) and `h'` decreasing: `h(y + b) ≥ h(y) + b D`, `b = k₀ x (1−y)`, `D ≤ h'(s₁)` -/
def relaxTan (C : Coef) (which : Nat) (D : I) : Coef :=
  let k := relK which
  let lam := get C.a k
  let c := mul (mul lam (k0I which)) D
  addQ (addA (addA (setA C k zero) 7 lam) 0 c) 0 1 (neg c)

/-- `1 − y + b = c v` with `c = 1 − k₀ x`, `v = 1 − y`: `h(c v) ≥ c h(v) + c v log₂(1/c)`, `Λ ≤ log₂(1/c)` -/
def relaxChord (C : Coef) (which : Nat) (Lam : I) : Coef :=
  let k := relK which
  let lam := get C.a k
  let lk := mul lam (k0I which)
  let ll := mul lam Lam
  let llk := mul ll (k0I which)
  addQ (addA (addA (addQ (addA (setC (setA C k zero) (add C.c ll)) 7 lam) 0 7 (neg lk)) 1 (neg ll)) 0 (neg llk))
    0 1 llk

/-- `1/ln 2`, `1/((1 − 2 g_1) ln 2)` -/
def il2 : I := invI ln2I
def c3I : I := invI (mul (qI 249 250) ln2I)

/-- lower bound (a point) of `log₂(1/c)`, `0 < c ≤ 1` -/
def lamLo (c : QN) : I :=
  if c.1 = c.2 then zero
  else if decide (0 < (qiv c).1) then let v := mul (neg (lnI (qiv c))) il2; (v.1, v.1) else zero

/-- `1 − k₀ x₀` -/
def cOf (which : Nat) (x0 : QN) : QN :=
  if which = 2 then (x0.2 - x0.1, x0.2) else (25 * x0.2 - 21 * x0.1, 25 * x0.2)

/-- the candidate polynomials on a box: `C` itself, the tangent relaxation (cell 0 in `x`) and the chord
relaxation (cell 43 in `y`), the latter two only when `rel` (atom `relK which` enters linearly, coefficient ≥ 0) -/
def candBox (C : Coef) (which i j : Nat) (rel : Bool) (x0 x1 y0 y1 : QN) : List Coef :=
  let q1 := if which = 2 then sOf x1 y1 else rOf x1 y1
  let tan := if rel && i == 0 && qlt q1 (1, 1) && posT (qiv q1) then
      [relaxTan C which ((hJ (qiv q1)).2.1.1, (hJ (qiv q1)).2.1.1)] else []
  let ch := if rel && j == 43 then [relaxChord C which (lamLo (cOf which x0))] else []
  C :: (tan ++ ch)

/-- cell pair `(0,0)`: `h(y+b) ≥ h(y) + k₀(1−y)(h(x) − x/ln 2) − c₃ x(x+y) − ω y`,
`b = k₀ x (1−y)`, `k₀ = 1` (`s`) or `1−θ` (`r`), `ω ≥ (x/y) log₂(1 + y/x)` -/
def relax00 (C : Coef) (which : Nat) (om : I) : Coef :=
  let k := relK which
  let lam := get C.a k
  let lk := mul lam (k0I which)
  let lc := mul lam c3I
  let C1 := addA (addA (addA (addA (setA C k zero) 7 lam) 6 lk) 0 (neg (mul lk il2))) 1 (neg (mul lam om))
  addQ (addQ (addQ (addQ C1 1 6 (neg lk)) 0 1 (mul lk il2)) 0 0 (neg lc)) 0 1 (neg lc)

/-- upper bound of `ω(t₁²) = t₁² log₂(1 + 1/t₁²)` (as a point) -/
def omHi (t1 : QN) : I :=
  let u : QN := (t1.1 * t1.1, t1.2 * t1.2)
  if decide (0 < (qiv u).1) then
    let v := mul (qiv u) (mul (sub (lnI (qiv (u.1 + u.2, u.2))) (lnI (qiv u))) il2)
    (v.2, v.2)
  else oneI

/-! ## the blow-up of the corner `(0,0)` -/

/-- degree in `s` of the atoms: `p_x, p_y` scale like `s`, all others like `s²` -/
def degS (k : Nat) : Nat := if k = 2 ∨ k = 3 then 1 else 2

def powI (S : I) : Nat → I
  | 0 => oneI
  | n + 1 => mul (powI S n) S

/-- coefficients of `F(D(s) z')/s²` (constant and `p`-linear parts dropped; they are checked `≥ 0`) -/
def scaleC (C : Coef) (S : I) : Coef :=
  ⟨zero, (List.range 8).map (fun k => if degS k = 2 then get C.a k else zero),
   (List.range 8).map fun k => (List.range 8).map fun l => mul (get2 C.q k l) (powI S (degS k + degS l - 2))⟩

def g1I : I := gI 1

/-- `z' = (x/s², y/s², t, 1, 0, 0, h(g_1) t², h(g_1))` over `t ∈ T` -/
def zbox (T : I) : List I :=
  let T2 := mul T T
  [(0, (mul g1I T2).2), (0, g1I.2), T, oneI, zero, zero, mul hg1I T2, hg1I]

/-! ## split trees -/

inductive Tr where
  | leaf : Tr
  | sx : Tr → Tr → Tr
  | sy : Tr → Tr → Tr

/-- a segment `[n0/D, n1/D]` -/
abbrev Seg := Nat × Nat × Nat

def lo (X : Seg) : QN := (X.1, X.2.2)
def hi (X : Seg) : QN := (X.2.1, X.2.2)
def lhalf (X : Seg) : Seg := (2 * X.1, X.1 + X.2.1, 2 * X.2.2)
def rhalf (X : Seg) : Seg := (X.1 + X.2.1, 2 * X.2.1, 2 * X.2.2)
def segI (X : Seg) : I := ((qiv (lo X)).1, (qiv (hi X)).2)

def passAny (Cs : List Coef) (Z : List I) : Bool := Cs.any fun C => decide (0 ≤ slopeLow C Z)

/-- rectangle `X × Y` -/
def chkR (C : Coef) (which i j : Nat) (rel : Bool) : Tr → Seg → Seg → Bool
  | .leaf, X, Y => passAny (candBox C which i j rel (lo X) (hi X) (lo Y) (hi Y)) (atoms4 (lo X) (hi X) (lo Y) (hi Y))
  | .sx a b, X, Y => chkR C which i j rel a (lhalf X) Y && chkR C which i j rel b (rhalf X) Y
  | .sy a b, X, Y => chkR C which i j rel a X (lhalf Y) && chkR C which i j rel b X (rhalf Y)

/-- the `y`-range of a diagonal box -/
def dy0 (X D : Seg) : QN := qadd (lo X) (lo D)
def dy1 (cap : QN) (X D : Seg) : QN := qmin (qadd (hi X) (hi D)) cap

/-- diagonal triangle of cell `i` in `(x, d = y − x)`, `y ≤ cap`: boxes with `x0 + d0 > cap` are empty -/
def chkD (C : Coef) (which i : Nat) (rel : Bool) (cap : QN) : Tr → Seg → Seg → Bool
  | .leaf, X, D => qlt cap (dy0 X D) ||
      passAny (candBox C which i i rel (lo X) (hi X) (dy0 X D) (dy1 cap X D))
        (atoms4 (lo X) (hi X) (dy0 X D) (dy1 cap X D))
  | .sx a b, X, D => chkD C which i rel cap a (lhalf X) D && chkD C which i rel cap b (rhalf X) D
  | .sy a b, X, D => chkD C which i rel cap a X (lhalf D) && chkD C which i rel cap b X (rhalf D)

/-- corner `(0,0)` in the blow-up coordinates `t ∈ T`, `s ∈ S` -/
def chkB (C : Coef) (which : Nat) : Tr → Seg → Seg → Bool
  | .leaf, T, S => decide (0 ≤ slopeLow (scaleC (relax00 C which (omHi (hi T))) (segI S)) (zbox (segI T)))
  | .sx a b, T, S => chkB C which a (lhalf T) S && chkB C which b (rhalf T) S
  | .sy a b, T, S => chkB C which a T (lhalf S) && chkB C which b T (rhalf S)

/-! ## the boundary tasks -/

/-- grid segment of cell `i` -/
def cellSeg (i : Nat) : Seg := (gn i, gn (i + 1), 1000000)

/-- rectangle task `i < j` -/
def taskR (nm which i j : Nat) (t : Tr) : Bool :=
  let C := coefB nm which i j
  chkR C which i j (linOk C (relK which)) t (cellSeg i) (cellSeg j)

/-- triangle task `i = j` (cells 0 or 43), coordinates `(x, d)` -/
def taskD (nm which i : Nat) (t : Tr) : Bool :=
  let C := coefB nm which i i
  chkD C which i (linOk C (relK which)) (gn (i + 1), 1000000) t (cellSeg i) (0, gn (i + 1) - gn i, 1000000)

/-- blow-up task of the corner `(0,0)`: preconditions and the tree over `(t, s) ∈ [0,1]²` -/
def taskB (nm which : Nat) (t : Tr) : Bool :=
  let C := coefB nm which 0 0
  let k := relK which
  decide (0 ≤ C.c.1) && decide (0 ≤ (get C.a 2).1) && decide (0 ≤ (get C.a 3).1) &&
    linOk C k && absOk C (9 - k) && chkB C which t (0, 1, 1) (0, 1, 1)

end UCFormal.PCC
