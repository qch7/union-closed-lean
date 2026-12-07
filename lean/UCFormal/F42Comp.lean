module

@[expose] public section
/-!
# Kernel-computable interval checker for `F42 ≥ 0` on the interior (computation only)

Fixed point: an `Int` `m` stands for `m / 2^P` with `P = 80`.  An interval is a pair `(lo, hi)`.
Natural units: `Fs(x,y) = λ (η(s) − (1−y)η(x) − (1−x)η(y)) + (1−λ) η(r)`, `η` = natural binary entropy.
Region `a ≤ x ≤ y ≤ b`, coordinates `(x, d = y − x)`; centred form with two 1-D mean value theorems.
Mirrors `f42_int_proto.py`.  Soundness is proved in `F42Sound.lean`.
-/

namespace UCFormal.FC

/-- `2^80` -/
def one : Int := 1208925819614629174706176
def P : Nat := 80
/-- number of series terms -/
def K : Nat := 26

/-- `⌈a / b⌉` for `b > 0` -/
def cdiv (a b : Int) : Int := -((-a) / b)

def imin (a b : Int) : Int := if a ≤ b then a else b
def imax (a b : Int) : Int := if a ≤ b then b else a
def iabs (a : Int) : Int := if 0 ≤ a then a else -a

/-- `2^80` as a natural number -/
def oneN : Nat := 1208925819614629174706176

/-- `⌈a / b⌉` on `Nat` -/
def cdivN (a b : Nat) : Nat := Nat.div (Nat.sub (Nat.add a b) 1) b

/-- series loop (all in `Nat`; literals are always the *first* factor of `Nat.mul`, which recurses on
its second argument, so that the kernel never unfolds a product by `2^80` symbolically):
terms `k = j, …, j+n-1` of `2 A^(2k+1) 2^P / ((2k+1) B^(2k+1))`, with `num = A^(2j+1)`, `den = B^(2j+1)`;
`lo` accumulates floors, `hi` ceilings. -/
def lnLoop : Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat × Nat × Nat × Nat
  | 0, _, num, den, _, _, lo, hi => (lo, hi, num, den)
  | n + 1, j, num, den, A2, B2, lo, hi =>
      lnLoop n (Nat.succ j) (Nat.mul A2 num) (Nat.mul B2 den) A2 B2
        (Nat.add lo (Nat.div (Nat.mul oneN (Nat.mul 2 num)) (Nat.mul den (Nat.add (Nat.mul 2 j) 1))))
        (Nat.add hi (cdivN (Nat.mul oneN (Nat.mul 2 num)) (Nat.mul den (Nat.add (Nat.mul 2 j) 1))))

/-- bounds of `2^P · ln((B+A)/(B−A))`, `0 ≤ A < B`: partial sum (floors) and partial sum (ceilings) + tail -/
def lnw (A B : Nat) : Nat × Nat :=
  match lnLoop K 0 A B (Nat.mul A A) (Nat.mul B B) 0 0 with
  | (lo, hi, num, den) =>
      (lo, Nat.add hi (cdivN (Nat.mul oneN (Nat.mul (Nat.mul B B) (Nat.mul 2 num)))
              (Nat.mul (Nat.sub (Nat.mul B B) (Nat.mul A A)) (Nat.mul den (Nat.add (Nat.mul 2 K) 1)))))

def l2lo : Int := 837963523372001241319893
def l2hi : Int := 837963523372001241319920

/-- `ln 2 = ln((3+1)/(3−1))`: the constants above are exactly `lnw 1 3` -/
theorem lnw13 : lnw 1 3 = (837963523372001241319893, 837963523372001241319920) := by decide +kernel

/-- bounds of `2^P · ln(m / 2^P)` for `m > 0`: `m = w 2^e`, `w ∈ [1,2)`, `ln w = ln((B+A)/(B−A))`
with `A = m − 2^e`, `B = m + 2^e`. -/
def logPt (m : Int) : Int × Int :=
  let e : Nat := Nat.log2 m.toNat
  let p : Nat := Nat.pow 2 e
  let r := lnw (Nat.sub m.toNat p) (Nat.add m.toNat p)
  let c : Int := (e : Int) - (P : Int)
  if 0 ≤ c then (Int.ofNat r.1 + c * l2lo, Int.ofNat r.2 + c * l2hi)
  else (Int.ofNat r.1 + c * l2hi, Int.ofNat r.2 + c * l2lo)

abbrev I := Int × Int

def add (X Y : I) : I := (X.1 + Y.1, X.2 + Y.2)
def sub (X Y : I) : I := (X.1 - Y.2, X.2 - Y.1)
def neg (X : I) : I := (-X.2, -X.1)
def mul (X Y : I) : I :=
  let p1 := X.1 * Y.1
  let p2 := X.1 * Y.2
  let p3 := X.2 * Y.1
  let p4 := X.2 * Y.2
  (imin (imin p1 p2) (imin p3 p4) / one, cdiv (imax (imax p1 p2) (imax p3 p4)) one)
def oneI : I := (one, one)

/-- `(ln T, ln (1−T))` intervals (meaningful when `0 < T.1`, `T.2 < one`) -/
def lns (T : I) : I × I :=
  ((( logPt T.1).1, (logPt T.2).2), ((logPt (one - T.2)).1, (logPt (one - T.1)).2))

/-- `η(T) = −T ln T − (1−T) ln(1−T)` from precomputed logs -/
def etaL (T : I) (L : I × I) : I := sub (neg (mul T L.1)) (mul (sub oneI T) L.2)
/-- `η'(T) = ln(1−T) − ln T` -/
def detaL (L : I × I) : I := sub L.2 L.1

/-- interval constants (`λ`, `1−λ`, `θ`, `1−θ`), each `(⌊q 2^P⌋, ⌈q 2^P⌉)` -/
def lamI : I := (979498413581591283610397, 979498413581591283610398)
def omlI : I := (229427406033037891095778, 229427406033037891095779)
def thI : I := (128201317983866289167730, 128201317983866289167731)
def omtI : I := (1080724501630762885538445, 1080724501630762885538446)

def inUnit (T : I) : Bool := decide (0 < T.1) && decide (T.2 < one)

/-- `s = 1 − (1−x)(1−y)` -/
def Sof (X Y : I) : I := sub oneI (mul (sub oneI X) (sub oneI Y))
/-- `r = θ y + (1−θ) s` -/
def Rof (X Y : I) : I := add (mul thI Y) (mul omtI (Sof X Y))

/-- every interval whose logarithms are taken lies inside `(0,1)` -/
def validXY (X Y : I) : Bool := inUnit X && inUnit Y && inUnit (Sof X Y) && inUnit (Rof X Y)

/-- enclosure of `Fs` over `X × Y` -/
def FsI (X Y : I) : I :=
  let U := sub oneI X
  let V := sub oneI Y
  let S := Sof X Y
  let R := Rof X Y
  let k2 := sub (sub (etaL S (lns S)) (mul V (etaL X (lns X)))) (mul U (etaL Y (lns Y)))
  add (mul lamI k2) (mul omlI (etaL R (lns R)))

/-- enclosures of `∂x Fs + ∂y Fs` and `∂y Fs` over `X × Y` -/
def gradI (X Y : I) : I × I :=
  let U := sub oneI X
  let V := sub oneI Y
  let S := Sof X Y
  let R := Rof X Y
  let LS := lns S
  let LX := lns X
  let LY := lns Y
  let LR := lns R
  let ds := detaL LS
  let dr := detaL LR
  let Fx := add (mul lamI (add (mul V (sub ds (detaL LX))) (etaL Y LY))) (mul (mul omlI omtI) (mul V dr))
  let Fy := add (mul lamI (add (mul U (sub ds (detaL LY))) (etaL X LX))) (mul omlI (mul (add thI (mul omtI U)) dr))
  (add Fx Fy, Fy)

def amax (X : I) : Int := imax (iabs X.1) (iabs X.2)

/-- `a = 3·2^-15`, `b = 1 − a`, `W = b − a` (fixed point) -/
def aF : Int := 110680464442257309696
def bF : Int := one - aF
def WF : Int := bF - aF

/-- one box `[x0,x1] × [d0,d1]` -/
def boxOk (x0 x1 d0 d1 : Int) : Bool :=
  let X : I := (x0, x1)
  let Y : I := (x0 + d0, x1 + d1)
  let mx := (x0 + x1) / 2
  let md := (d0 + d1) / 2
  let Mi : I := (mx, mx)
  let Ni : I := (mx + md, mx + md)
  let hx := imax (mx - x0) (x1 - mx)
  let hd := imax (md - d0) (d1 - md)
  let g := gradI X Y
  decide (x0 ≤ x1) && decide (d0 ≤ d1) && validXY X Y && validXY Mi Ni &&
    decide (amax g.1 * hx + amax g.2 * hd < (FsI Mi Ni).1 * one)

def pw (L : Nat) : Int := ((Nat.pow 2 L : Nat) : Int)

/-- recursive checker for the box of level `L`, index `(i,j)` -/
def chk : Nat → Nat → Nat → Nat → Bool
  | L, i, j, fuel =>
    let x0 := aF + WF * (i : Int) / pw L
    let x1 := aF + WF * ((i : Int) + 1) / pw L
    let d0 := WF * (j : Int) / pw L
    let d1 := WF * ((j : Int) + 1) / pw L
    if bF < x0 + d0 then true
    else if boxOk x0 x1 d0 d1 then true
    else match fuel with
      | 0 => false
      | f + 1 => chk (L + 1) (2 * i) (2 * j) f && chk (L + 1) (2 * i) (2 * j + 1) f &&
                 chk (L + 1) (2 * i + 1) (2 * j) f && chk (L + 1) (2 * i + 1) (2 * j + 1) f

/-- a parent box passes when its four children pass (used to split heavy subtrees into small
kernel checks) -/
theorem chk_of_children {L i j f : Nat}
    (h1 : chk (L + 1) (2 * i) (2 * j) f = true) (h2 : chk (L + 1) (2 * i) (2 * j + 1) f = true)
    (h3 : chk (L + 1) (2 * i + 1) (2 * j) f = true) (h4 : chk (L + 1) (2 * i + 1) (2 * j + 1) f = true) :
    chk L i j (f + 1) = true := by
  rw [chk]
  simp only [h1, h2, h3, h4, Bool.and_self]
  split
  · rfl
  · split <;> rfl

end UCFormal.FC
