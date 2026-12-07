module

public import UCFormal.F42Comp

@[expose] public section

/-!
# Kernel-computable second-order checker for the interior pointwise inequalities (computation only)

Mirrors `pc_proto/int2_proto.py`.  Fixed point `2^-80`, intervals and logs from `F42Comp`.

On a cell pair `(i, j)`, `1 ≤ i ≤ j ≤ 42`, every `G` is a quadratic polynomial `F(z)` in
`z = (x, y, k_x, k_y, h(s), h(r))`, `k = tl` (ordinary cells) or `k = h` (cells 32, 33).
The coefficients (`Coef`) and the per-cell constants (`Side`) are data; the box test is the
second-order Taylor bound in directions `u, v`.
-/

namespace UCFormal.PCC

open UCFormal.FC

def zero : I := (0, 0)
def ln2I : I := (l2lo, l2hi)
def lnI (T : I) : I := ((logPt T.1).1, (logPt T.2).2)
def invPos (Y : I) : I := (one * one / Y.2, cdiv (one * one) Y.1)
/-- `1/Y` for `0 < Y` or `Y < 0` -/
def invI (Y : I) : I := if 0 < Y.1 then invPos Y else neg (invPos (neg Y))
def divI (X Y : I) : I := mul X (invI Y)
def ivec (k : Int) : I := (k * one, k * one)

/-- `θ = 4/25`, `1 − θ = 21/25` (the pointwise inequalities' `θ`, not the one of `F42`) -/
def thP : I := (193428131138340667952988, 193428131138340667952989)
def omtP : I := (1015497688476288506753187, 1015497688476288506753188)

/-- `(h, h', h'')` (binary entropy) over `T ⊂ (0,1)` -/
def hJ (T : I) : I × I × I :=
  let Om := sub oneI T
  let Lt := lnI T
  let Lo := lnI Om
  (divI (sub (neg (mul T Lt)) (mul Om Lo)) ln2I, divI (sub Lo Lt) ln2I, neg (invI (mul ln2I (mul T Om))))

/-- per-coordinate constants: `spec` (cells 32, 33: `k = h`), else `k = (h − hg) · iw` -/
structure Side where
  spec : Bool
  hg : I
  iw : I

/-- `F(z) = c + Σ a_k z_k + Σ_{k ≤ l} q_kl z_k z_l` -/
structure Coef where
  c : I
  a : List I
  q : List (List I)

def get (l : List I) (k : Nat) : I := l.getD k zero
def get2 (m : List (List I)) (k l : Nat) : I := (m.getD k []).getD l zero
def sum6 (f : Nat → I) : I := (List.range 6).foldr (fun k acc => add (f k) acc) zero

/-- `∂²F/∂z_k∂z_l` -/
def Mq (q : List (List I)) (k l : Nat) : I :=
  if k = l then add (get2 q k k) (get2 q k k) else if k < l then get2 q k l else get2 q l k

def Fval (C : Coef) (z : List I) : I :=
  add C.c (add (sum6 fun k => mul (get C.a k) (get z k))
    (sum6 fun k => sum6 fun l => if k ≤ l then mul (get2 C.q k l) (mul (get z k) (get z l)) else zero))

def Fgrad (C : Coef) (z : List I) : List I :=
  (List.range 6).map fun k => add (get C.a k) (sum6 fun l => mul (Mq C.q k l) (get z l))

def der1 (Fk zu : List I) : I := sum6 fun k => mul (get Fk k) (get zu k)

def der2 (C : Coef) (Fk za zb zab : List I) : I :=
  add (sum6 fun k => mul (get Fk k) (get zab k))
    (sum6 fun k => sum6 fun l => mul (Mq C.q k l) (mul (get za k) (get zb l)))

def kvar (sd : Side) (H : I × I × I) : I × I × I :=
  if sd.spec then H
  else (mul (sub H.1 sd.hg) sd.iw, mul H.2.1 sd.iw, mul H.2.2 sd.iw)

/-- jets of `z` over `X × Y`: values, first derivatives along `u`, `v`, second along `uu, uv, vv` -/
def zjet (sx sy : Side) (X Y : I) (u v : Int × Int) :
    List I × List I × List I × List I × List I × List I :=
  let U := sub oneI X
  let V := sub oneI Y
  let S := sub oneI (mul U V)
  let R := add (mul thP Y) (mul omtP S)
  let hs := hJ S
  let hr := hJ R
  let kx := kvar sx (hJ X)
  let ky := kvar sy (hJ Y)
  let su := add (mul V (ivec u.1)) (mul U (ivec u.2))
  let sv := add (mul V (ivec v.1)) (mul U (ivec v.2))
  let ru := add (mul thP (ivec u.2)) (mul omtP su)
  let rv := add (mul thP (ivec v.2)) (mul omtP sv)
  let first := fun (w : Int × Int) (sw rw : I) =>
    [ivec w.1, ivec w.2, mul kx.2.1 (ivec w.1), mul ky.2.1 (ivec w.2), mul hs.2.1 sw, mul hr.2.1 rw]
  let second := fun (a b : Int × Int) (sa sb ra rb : I) =>
    let sab := ivec (-(a.1 * b.2 + a.2 * b.1))
    [zero, zero, mul kx.2.2 (ivec (a.1 * b.1)), mul ky.2.2 (ivec (a.2 * b.2)),
     add (mul hs.2.2 (mul sa sb)) (mul hs.2.1 sab),
     add (mul hr.2.2 (mul ra rb)) (mul hr.2.1 (mul omtP sab))]
  ([X, Y, kx.1, ky.1, hs.1, hr.1], first u su ru, first v sv rv,
   second u u su su ru ru, second u v su sv ru rv, second v v sv sv rv rv)

/-- `T ⊂ (0,1)` and the denominator of `h''` has a positive lower end -/
def posT (T : I) : Bool := inUnit T && decide (0 < (mul ln2I (mul T (sub oneI T))).1)

def validB (X Y : I) : Bool :=
  let S := sub oneI (mul (sub oneI X) (sub oneI Y))
  posT X && posT Y && posT S && posT (add (mul thP Y) (mul omtP S))

/-- a task: certificate polynomial on the cell pair, cell geometry (grid numerators over `10^6`) -/
structure Task where
  C : Coef
  sx : Side
  sy : Side
  diag : Bool
  pi : Nat
  pi1 : Nat
  pj : Nat
  pj1 : Nat

def flq (n d : Nat) : Int := Int.ofNat (Nat.div (Nat.mul n oneN) d)
def ceq (n d : Nat) : Int := Int.ofNat (cdivN (Nat.mul n oneN) d)

def amx (X : I) : I := let m := imax (iabs X.1) (iabs X.2); (m, m)

/-- the final inequality `2 (|G_u| r_u + |G_v| r_v) + |H_uu| r_u² + 2 |H_uv| r_u r_v + |H_vv| r_v² ≤ 2 G(m)` -/
def finalOk (Gm Gu Gv Huu Huv Hvv : I) (RU RV : Int) : Bool :=
  let RUi : I := (RU, RU)
  let RVi : I := (RV, RV)
  let pen1 := add (mul (amx Gu) RUi) (mul (amx Gv) RVi)
  let pen2 := add (add (mul (amx Huu) (mul RUi RUi)) (mul (amx Hvv) (mul RVi RVi)))
    (add (mul (amx Huv) (mul RUi RVi)) (mul (amx Huv) (mul RUi RVi)))
  decide (2 * pen1.2 + pen2.2 ≤ 2 * Gm.1)

/-- second-order test: centre enclosures `Xm, Ym`, box enclosures `Xb, Yb`, directions `u, v`,
radii (upper bounds) `RU, RV` -/
def boxTest (T : Task) (Xm Ym Xb Yb : I) (u v : Int × Int) (RU RV : Int) : Bool :=
  validB Xm Ym && validB Xb Yb &&
  (let jm := zjet T.sx T.sy Xm Ym u v
   let Fk := Fgrad T.C jm.1
   let jb := zjet T.sx T.sy Xb Yb u v
   let Fb := Fgrad T.C jb.1
   finalOk (Fval T.C jm.1) (der1 Fk jm.2.1) (der1 Fk jm.2.2.1)
     (der2 T.C Fb jb.2.1 jb.2.1 jb.2.2.2.1) (der2 T.C Fb jb.2.1 jb.2.2.1 jb.2.2.2.2.1)
     (der2 T.C Fb jb.2.2.1 jb.2.2.1 jb.2.2.2.2.2) RU RV)

/-- off-diagonal box `(L, a, b)`: `x ∈ g_i + W [a, a+1]/2^L`, `y ∈ g_j + W_y [b, b+1]/2^L` -/
def boxO (T : Task) (L a b : Nat) : Bool :=
  let D := Nat.mul 1000000 (Nat.pow 2 (L + 1))
  let p0 := Nat.mul T.pi (Nat.pow 2 (L + 1))
  let q0 := Nat.mul T.pj (Nat.pow 2 (L + 1))
  let W := T.pi1 - T.pi
  let Wy := T.pj1 - T.pj
  boxTest T (flq (p0 + W * (2 * a + 1)) D, ceq (p0 + W * (2 * a + 1)) D)
    (flq (q0 + Wy * (2 * b + 1)) D, ceq (q0 + Wy * (2 * b + 1)) D)
    (flq (p0 + W * (2 * a)) D, ceq (p0 + W * (2 * a + 2)) D)
    (flq (q0 + Wy * (2 * b)) D, ceq (q0 + Wy * (2 * b + 2)) D) (1, 0) (0, 1) (ceq W D) (ceq Wy D)

/-- diagonal box `(L, a, b)` in coordinates `(x, d = y − x)`: `x ∈ g_i + W [a, a+1]/2^L`,
`d ∈ W [b, b+1]/2^L` -/
def boxD (T : Task) (L a b : Nat) : Bool :=
  let D := Nat.mul 1000000 (Nat.pow 2 (L + 1))
  let p0 := Nat.mul T.pi (Nat.pow 2 (L + 1))
  let W := T.pi1 - T.pi
  boxTest T (flq (p0 + W * (2 * a + 1)) D, ceq (p0 + W * (2 * a + 1)) D)
    (flq (p0 + W * (2 * a + 2 * b + 2)) D, ceq (p0 + W * (2 * a + 2 * b + 2)) D)
    (flq (p0 + W * (2 * a)) D, ceq (p0 + W * (2 * a + 2)) D)
    (flq (p0 + W * (2 * a + 2 * b)) D, ceq (p0 + W * (2 * a + 2 * b + 4)) D) (1, 1) (0, 1) (ceq W D) (ceq W D)

def boxOk (T : Task) (L a b : Nat) : Bool := if T.diag then boxD T L a b else boxO T L a b

/-- recursive checker; boxes of a diagonal task outside the triangle `x + d ≤ g_{i+1}` pass trivially -/
def chk (T : Task) : Nat → Nat → Nat → Nat → Bool
  | L, a, b, fuel =>
    if T.diag && decide (Nat.mul T.pi1 (Nat.pow 2 L) < Nat.mul T.pi (Nat.pow 2 L) + (T.pi1 - T.pi) * (a + b))
    then true
    else if boxOk T L a b then true
    else match fuel with
      | 0 => false
      | f + 1 => chk T (L + 1) (2 * a) (2 * b) f && chk T (L + 1) (2 * a) (2 * b + 1) f &&
                 chk T (L + 1) (2 * a + 1) (2 * b) f && chk T (L + 1) (2 * a + 1) (2 * b + 1) f

end UCFormal.PCC
