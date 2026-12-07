module

public import UCFormal.Thm46
public import UCFormal.DualProof
public import UCFormal.Inst
public import UCFormal.Skeleton
public import UCFormal.ReflectSound
public import UCFormal.Assembly2
public import UCFormal.ChainLift
public import UCFormal.GreedyExist
public import UCFormal.CondAnti
public import UCFormal.HbBound
public import UCFormal.SingleEnt
public import UCFormal.Statements
public import UCFormal.F42Bdry
public import UCFormal.DualFinal
public import UCFormal.Thm42Ent
public import UCFormal.Thm46Ent
public import UCFormal.RInst1
public import UCFormal.RInstN100
public import UCFormal.RInstN300
public import UCFormal.RInstN1299

@[expose] public section

/-! Axiom audit.  Expected output for every theorem: only
`propext`, `Classical.choice`, `Quot.sound` (no `sorryAx`, no `Lean.ofReduceBool`). -/

#print axioms UCFormal.thm46
#print axioms UCFormal.Submod.union_sub_le
#print axioms UCFormal.sum_card_sdiff
#print axioms UCFormal.abel_lower
#print axioms UCFormal.infeasible_of_cert

#print axioms UCFormal.noFeas_1
#print axioms UCFormal.noFeas_2
#print axioms UCFormal.noFeas_3
#print axioms UCFormal.noFeas_4
#print axioms UCFormal.noFeas_5
#print axioms UCFormal.noFeas_6
#print axioms UCFormal.noFeas_7
#print axioms UCFormal.noFeas_8

#print axioms UCFormal.noFeasible_of_dual
#print axioms UCFormal.thm48_of_numerics

#print axioms UCFormal.QCert.go_sound
#print axioms UCFormal.ok_sound
#print axioms UCFormal.noFeas_of_ok
#print axioms UCFormal.noFeas12
#print axioms UCFormal.noFeas100
#print axioms UCFormal.noFeas300
#print axioms UCFormal.noFeas1299

#print axioms UCFormal.Ent_submod
#print axioms UCFormal.submod_jointEnt
#print axioms UCFormal.ratio_sum_le
#print axioms UCFormal.avgSub_succ
#print axioms UCFormal.thm46_entropy
#print axioms UCFormal.feasible_of_greedy
#print axioms UCFormal.exists_feasible'

-- new proofs (expected: no sorryAx)
#print axioms UCFormal.exists_greedy_generic
#print axioms UCFormal.exists_greedy
#print axioms UCFormal.condAvg_antitone
#print axioms UCFormal.binEntropy_lim_lt
#print axioms UCFormal.condAvg_le_Hmax
#print axioms UCFormal.freq_univ
#print axioms UCFormal.freq_pair
-- ordering average / sums / Theorem 47 (new): no sorry expected
#print axioms UCFormal.thm47_entropy
#print axioms UCFormal.sums_entropy
#print axioms UCFormal.greedy_empty_false

-- Theorem 42 for the real entropy (new): only the three standard axioms; the sole extra hypothesis is F42Nonneg
#print axioms UCFormal.minKer_form
#print axioms UCFormal.K2_hasSum
#print axioms UCFormal.loewner
#print axioms UCFormal.coupling_bound
#print axioms UCFormal.K2_sum_le
#print axioms UCFormal.thm42_core

-- Lemma L2.1 and its instantiation on the mixing chain (new)
#print axioms UCFormal.LiftData.core
#print axioms UCFormal.LiftData.B1
#print axioms UCFormal.LiftData.B2
#print axioms UCFormal.LiftData.B3
#print axioms UCFormal.LiftData.B4
#print axioms UCFormal.LiftData.B14
#print axioms UCFormal.W_marg
#print axioms UCFormal.sum_EE_nonpos
#print axioms UCFormal.qTerm_eq

#print axioms UCFormal.avg_le_of_orderings
#print axioms UCFormal.extend_to
#print axioms UCFormal.chain_bits
#print axioms UCFormal.prefix_ineq
#print axioms UCFormal.per_order

-- fast reflective checker + DualCerts for all N <= 1299 (kernel-checked)
#print axioms UCFormal.ok2_sound
#print axioms UCFormal.ok2_all
#print axioms UCFormal.dualCerts_le
#print axioms UCFormal.dualCerts_of_tail
#print axioms UCFormal.thm48_of_tail

-- tail N >= 1300 and the final theorem
#print axioms UCFormal.Tail.A_lower
#print axioms UCFormal.Tail.B_lower
#print axioms UCFormal.Tail.G_ge
#print axioms UCFormal.Tail.nwf_lower
#print axioms UCFormal.Tail.tailCert_valid
#print axioms UCFormal.dualCerts_all
#print axioms UCFormal.thm48_of_arb

-- F42 boundary zones B1-B3 (the interior is covered by the kernel checks F42Run_* / F42Final)
-- `UCFormal.thm48` itself is audited at the end of `Thm48.lean` (it needs the heavy *Run_* modules)
#print axioms UCFormal.F42_symm
#print axioms UCFormal.F42_bdry
