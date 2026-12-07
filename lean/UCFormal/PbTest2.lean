module

public import UCFormal.PbComp

@[expose] public section
namespace UCFormal.PCC

theorem t_B_0_1_0_0 : taskB 0 1 (.sx .leaf (.sx (.sx .leaf (.sx .leaf .leaf)) (.sx (.sx (.sx .leaf .leaf) (.sx .leaf .leaf)) (.sx (.sx (.sx .leaf .leaf) (.sx .leaf .leaf)) (.sx (.sx (.sx .leaf .leaf) (.sx .leaf .leaf)) (.sx (.sx .leaf .leaf) (.sx .leaf .leaf))))))) = true := by decide +kernel
theorem t_R_1_2_0_1 : taskR 1 2 0 1 (.sx (.sx (.sx (.sx (.sx (.sx (.sx (.sx .leaf .leaf) .leaf) .leaf) .leaf) (.sx .leaf .leaf)) (.sx (.sx .leaf (.sx .leaf .leaf)) (.sy (.sx .leaf .leaf) .leaf))) (.sx (.sy (.sx (.sx .leaf .leaf) (.sy (.sx .leaf .leaf) .leaf)) .leaf) (.sy (.sx (.sy (.sx .leaf .leaf) .leaf) (.sy (.sx .leaf .leaf) .leaf)) .leaf))) (.sx (.sx (.sy (.sx (.sy (.sx .leaf .leaf) .leaf) (.sy (.sx .leaf (.sy .leaf .leaf)) .leaf)) .leaf) (.sy (.sx (.sy (.sy (.sx .leaf .leaf) .leaf) .leaf) (.sy (.sy (.sx .leaf .leaf) .leaf) .leaf)) .leaf)) (.sx (.sy (.sx (.sy (.sy (.sx .leaf .leaf) .leaf) .leaf) (.sy (.sy (.sx .leaf .leaf) .leaf) .leaf)) .leaf) (.sy (.sx (.sy (.sy (.sx .leaf .leaf) .leaf) .leaf) (.sy (.sy (.sy (.sx .leaf .leaf) .leaf) .leaf) .leaf)) .leaf)))) = true := by decide +kernel
theorem t_D_1_2_43_43 : taskD 1 2 43 (.sx (.sx (.sy .leaf .leaf) (.sx .leaf .leaf)) (.sy (.sx (.sx .leaf .leaf) (.sx .leaf .leaf)) .leaf)) = true := by decide +kernel

end UCFormal.PCC
