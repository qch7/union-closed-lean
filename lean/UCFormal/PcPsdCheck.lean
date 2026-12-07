module

public import UCFormal.PcPsd

@[expose] public section

/-! Kernel checks of the eight PSD certificates (`decide +kernel`, ~25 s each). -/

namespace UCFormal.PC

theorem Lfl_P_rows : (List.range 45).all (rowOK Lfl_P Lfl_P_L Lfl_P_N Lfl_P_D) = true := by decide +kernel
theorem Lfl_P_dok : dOK Lfl_P_D = true := by decide +kernel
theorem Lfl_P_psd : PsdKernel (matF Lfl_P) := psd_of_all Lfl_P_rows Lfl_P_dok

theorem Lfl_S_rows : (List.range 45).all (rowOK Lfl_S Lfl_S_L Lfl_S_N Lfl_S_D) = true := by decide +kernel
theorem Lfl_S_dok : dOK Lfl_S_D = true := by decide +kernel
theorem Lfl_S_psd : PsdKernel (matF Lfl_S) := psd_of_all Lfl_S_rows Lfl_S_dok

theorem cs_P_rows : (List.range 45).all (rowOK cs_P cs_P_L cs_P_N cs_P_D) = true := by decide +kernel
theorem cs_P_dok : dOK cs_P_D = true := by decide +kernel
theorem cs_P_psd : PsdKernel (matF cs_P) := psd_of_all cs_P_rows cs_P_dok

theorem cs_S_rows : (List.range 45).all (rowOK cs_S cs_S_L cs_S_N cs_S_D) = true := by decide +kernel
theorem cs_S_dok : dOK cs_S_D = true := by decide +kernel
theorem cs_S_psd : PsdKernel (matF cs_S) := psd_of_all cs_S_rows cs_S_dok

theorem gt_P_rows : (List.range 45).all (rowOK gt_P gt_P_L gt_P_N gt_P_D) = true := by decide +kernel
theorem gt_P_dok : dOK gt_P_D = true := by decide +kernel
theorem gt_P_psd : PsdKernel (matF gt_P) := psd_of_all gt_P_rows gt_P_dok

theorem gt_S_rows : (List.range 45).all (rowOK gt_S gt_S_L gt_S_N gt_S_D) = true := by decide +kernel
theorem gt_S_dok : dOK gt_S_D = true := by decide +kernel
theorem gt_S_psd : PsdKernel (matF gt_S) := psd_of_all gt_S_rows gt_S_dok

theorem chi_P_rows : (List.range 45).all (rowOK chi_P chi_P_L chi_P_N chi_P_D) = true := by decide +kernel
theorem chi_P_dok : dOK chi_P_D = true := by decide +kernel
theorem chi_P_psd : PsdKernel (matF chi_P) := psd_of_all chi_P_rows chi_P_dok

theorem chi_S_rows : (List.range 45).all (rowOK chi_S chi_S_L chi_S_N chi_S_D) = true := by decide +kernel
theorem chi_S_dok : dOK chi_S_D = true := by decide +kernel
theorem chi_S_psd : PsdKernel (matF chi_S) := psd_of_all chi_S_rows chi_S_dok

end UCFormal.PC
