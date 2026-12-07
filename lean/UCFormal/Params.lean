module

public import Mathlib
public import UCFormal.Dual

@[expose] public section

namespace UCFormal

/-- The fixed rational parameters of the CP19 constraint system (Blueprint 0.2). -/
noncomputable def par : Par where
  L := (33083 / 50000000 : ℝ)
  cs := (94691 / 2000000 : ℝ)
  gt := (152303 / 10000000 : ℝ)
  chi := (36061 / 2000000 : ℝ)
  δ := (3 / 10 : ℝ)
  Hc := (21 / 25 : ℝ)
  Hmax := (480129 / 500000 : ℝ)
  c42 := (382885259 / 1000000000 : ℝ)
  t0 := (83 / 250 : ℝ)

end UCFormal
