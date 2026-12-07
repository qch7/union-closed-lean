module

public import UCFormal.PbFinal
public import UCFormal.PcFinal
public import UCFormal.F42Final

@[expose] public section

/-! # Theorem 48, fully discharged

`PointwiseCerts` = interior (`PcFinal.interior_all`) + boundary (`PbFinal`);
`F42Nonneg` from `F42Final`. -/

namespace UCFormal

theorem interiorOK : PCC.InteriorOK :=
  fun _ _ hnm hw _ _ hx hxy hy => PCC.interior_all hnm hw hx hxy hy

theorem pointwiseCerts_proof : PointwiseCerts := PCC.pointwise_of_interior interiorOK

theorem thm48 : Thm48Claim := thm48_of_pointwise pointwiseCerts_proof

end UCFormal

#print axioms UCFormal.thm48
