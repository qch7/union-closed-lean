module

public import Mathlib
public import UCFormal.Dual
public import UCFormal.Params
public import UCFormal.CertLemmas

@[expose] public section

/-!
# Definitions for the dual certificates `D_N`, `N ≥ 1300` (Blueprint 4.3)

All constants are explicit rationals (as reals).  `ub` is the continuous `u_B`, `uAt N` the discrete `u_A`.
-/

open Finset

namespace UCFormal
namespace Tail

noncomputable section

def csR : ℝ := 94691 / 2000000
def chiR : ℝ := 36061 / 2000000
def LR : ℝ := 33083 / 50000000
def gtR : ℝ := 152303 / 10000000
def c42R : ℝ := 382885259 / 1000000000
def t0R : ℝ := 83 / 250
def δR : ℝ := 3 / 10
def HcR : ℝ := 21 / 25
def HmaxR : ℝ := 480129 / 500000

def αA : ℝ := 964636 / 1000000
def αB : ℝ := 35364 / 1000000
def tA : ℝ := 4174739 / 10000000
def tB1 : ℝ := 666112 / 10000000
def tB2 : ℝ := 2905759 / 10000000
def Cb : ℝ := -(797830 / 1000000000)

def capA : ℝ := αA * csR
def capB : ℝ := αB * chiR
def kap : ℝ := (c42R - t0R) * αA * csR

/-- continuous `u_B` -/
def ub (τ : ℝ) : ℝ :=
  if τ ≤ tB1 then capB else if τ < tB2 then -Cb + kap * Real.log (1 - τ) else 0

/-- `K_A = ⌊t_A N⌋` -/
def KA (N : ℕ) : ℕ := 4174739 * N / 10000000
def θN (N : ℕ) : ℝ := tA * N - KA N

/-- discrete `u_A` -/
def uAt (N k : ℕ) : ℝ := if k < KA N then capA else if k = KA N then θN N * capA else 0

/-- the six NWF triples: weights `ν_r`, numerators of `x_r = cx/600`, `y_r = cy/600`, and constants `ĉ_r` -/
def nuT : ℕ → ℝ
  | 0 => 138322 / 1000000000
  | 1 => 53195 / 1000000000
  | 2 => 114711 / 1000000000
  | 3 => 87027 / 1000000000
  | 4 => 111819 / 1000000000
  | 5 => 89106 / 1000000000
  | _ => 0

def cxT : ℕ → ℕ
  | 0 => 221 | 1 => 233 | 2 => 245 | 3 => 245 | 4 => 257 | 5 => 269 | _ => 0

def cyT : ℕ → ℕ
  | 0 => 184 | 1 => 196 | 2 => 208 | 3 => 221 | 4 => 233 | 5 => 245 | _ => 0

def chatT : ℕ → ℝ
  | 0 => 775539046977 / 1000000000000
  | 1 => 777082167291 / 1000000000000
  | 2 => 38955964591 / 50000000000
  | 3 => 94825036543 / 125000000000
  | 4 => 152449984091 / 200000000000
  | 5 => 383097549223 / 500000000000
  | _ => 0

/-- `m_r`, `k_r` -/
def mT (N r : ℕ) : ℕ := cyT r * N / 600
def kT (N r : ℕ) : ℕ := cxT r * N / 600

/-- `y_r` -/
def yT (r : ℕ) : ℝ := (cyT r : ℝ) / 600

/-- `A`-term lower function:  `c + (1-t) ln(1-c)` with `c = min t tA`. -/
def aLB (t : ℝ) : ℝ := min t tA + (1 - t) * Real.log (1 - min t tA)

end

end Tail
end UCFormal
