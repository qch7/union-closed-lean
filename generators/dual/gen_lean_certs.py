"""Generate Lean certificate instances (UCFormal/Inst.lean) for small N.

Witnesses come from arb_stage1_finiteN (LP duals, rationalised; NOT trusted).  Everything is re-checked here with exact
Fractions, then Lean re-checks it again with norm_num (`Cert.Valid`), and `infeasible_of_cert` gives `¬ Feasible`.
Usage: venv-python gen_lean_certs.py 1 2 3
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "module_port"))
from port_to_module import port  # emit Lean files in module-system form (Palomar)
import sys, os, importlib.util
from fractions import Fraction as Fr

here = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
spec = importlib.util.spec_from_file_location("st1", os.path.join(ROOT, "verification", "arb_stage1_finiteN.py"))
st1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(st1)

c42, t0, delta, Hc = st1.c42, st1.t0, st1.delta, st1.Hc
L, cs, gt, chi, Hmax = st1.Lfl, st1.cs, st1.gt, st1.chi, st1.Hmax


def lit(q):
    q = Fr(q)
    return f"({q.numerator} / {q.denominator} : ℝ)" if q.denominator != 1 else f"({q.numerator} : ℝ)"


def fun_expr(vals):
    """fun k => if k = 0 then v0 else if k = 1 then v1 else ... else 0"""
    s = "0"
    for i in reversed(range(len(vals))):
        s = f"if k = {i} then {lit(vals[i])} else {s}"
    return "fun k => " + s


def fun_expr_nat(vals):
    s = "0"
    for i in reversed(range(len(vals))):
        s = f"if k = {i} then {vals[i]} else {s}"
    return "fun k => " + s


def exact_check(N, aA, aB, nu0, nwf, uA, uB):
    """exact Fraction version of Lemma L4.1; returns (M, CB, margin)"""
    CB = (aA + aB) * gt - (1 - c42) * sum(uA[k] / (N - k) for k in range(N))
    Const = nu0 * delta + sum(nu * (1 - Fr(k_, N)) * delta for (nu, m_, k_, c_) in nwf) - Hc / N * sum(uB)
    W = []
    for j in range(N):
        w = -(aA + aB) * L - nu0 - sum(nu for (nu, _, _, _) in nwf)
        w += sum(nu * c_ for (nu, m_, k_, c_) in nwf if j < m_)
        w += (c42 - t0) * sum(uA[k] / (N - k) for k in range(j + 1)) + uB[j]
        W.append(w)
    S = [sum(W[: s + 1]) / N for s in range(N)]
    M = min([Fr(0)] + S)
    return M, CB, Const + Hmax * M


def build(N):
    aA, aB, nu0, nwf, uA, uB = st1.lp_witness(N)
    fixed = []
    for (nu, m_, k_, c_) in nwf:
        c2 = c_
        while not ((1 - Fr(k_, N)) ** N <= (1 - c2) ** m_):     # integer-power criterion (Blueprint 4.4)
            c2 = c2 * (1 - Fr(1, 10 ** 6))
        fixed.append((nu, m_, k_, c2))
    nwf = fixed
    M, CB, margin = exact_check(N, aA, aB, nu0, nwf, uA, uB)
    assert CB >= 0 and margin > 0, (N, float(CB), float(margin))
    return aA, aB, nu0, nwf, uA, uB, M, CB, margin


def emit(N):
    aA, aB, nu0, nwf, uA, uB, M, CB, margin = build(N)
    R = len(nwf)
    nus = [x[0] for x in nwf]; ms = [x[1] for x in nwf]; ks = [x[2] for x in nwf]; cs_ = [x[3] for x in nwf]
    name = f"cert{N}"
    o = []
    o.append(f"/-- N = {N}.  exact margin = {float(margin):.4e},  C_B = {float(CB):.3e} -/")
    o.append(f"noncomputable def {name} : Cert par {N} where")
    o.append(f"  aA := {lit(aA)}\n  aB := {lit(aB)}\n  nu0 := {lit(nu0)}\n  R := {R}")
    o.append(f"  nu := {fun_expr(nus)}\n  m := {fun_expr_nat(ms)}\n  k := {fun_expr_nat(ks)}\n  c := {fun_expr(cs_)}")
    o.append(f"  uA := {fun_expr(uA)}\n  uB := {fun_expr(uB)}\n  M := {lit(M)}")
    o.append("")
    o.append(f"theorem {name}_valid : {name}.Valid := by")
    o.append("  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩")
    o.append(f"  · norm_num [{name}, par]")
    o.append(f"  · norm_num [{name}, par]")
    o.append(f"  · norm_num [{name}, par]")
    rloop = f"intro r hr; have hr' : r < {R} := hr; interval_cases r <;> norm_num [{name}, par]" if R > 0 else \
            f"intro r hr; have hr' : r < 0 := hr; omega"
    o.append(f"  · {rloop}")      # nu_nn
    o.append(f"  · {rloop}")      # idx
    o.append(f"  · {rloop}")      # c_nn
    if R > 0:
        o.append(f"  · intro r hr; have hr' : r < {R} := hr; interval_cases r <;>")
        o.append(f"      exact c_le_cN (by norm_num) (by norm_num [{name}, par]) (by norm_num [{name}, par]) (by norm_num [{name}, par])"
                 f" (by norm_num [{name}, par])")
    else:
        o.append("  · intro r hr; have hr' : r < 0 := hr; omega")
    o.append(f"  · intro k hk; have hk' : k < {N} := hk; interval_cases k <;> norm_num [{name}, par]")
    o.append(f"  · intro k hk; have hk' : k < {N} := hk; interval_cases k <;> norm_num [{name}, par]")
    o.append(f"  · norm_num [{name}, par, Cert.CB, Finset.sum_range_succ]")
    o.append(f"  · norm_num [{name}, par]")
    o.append(f"  · intro s hs; have hs' : s < {N} := hs; interval_cases s <;> norm_num [{name}, par, Cert.W, Finset.sum_range_succ]")
    o.append(f"  · norm_num [{name}, par, Cert.Const, Finset.sum_range_succ]")
    o.append("")
    o.append(f"/-- **No real point satisfies the constraint system `P_{N}`.** -/")
    o.append(f"theorem noFeas_{N} : ¬ ∃ (h q r : ℕ → ℝ) (B : ℝ), Feas par {N} h q r B :=")
    o.append(f"  fun ⟨_, _, _, _, hf⟩ => infeasible_of_cert {name} {name}_valid hf")
    o.append("")
    return "\n".join(o), margin


if __name__ == "__main__":
    Ns = [int(x) for x in sys.argv[1:]] or [1, 2]
    head = """import Mathlib
import UCFormal.DualProof
import UCFormal.CertLemmas
import UCFormal.Params

/-! Auto-generated by gen_lean_certs.py.  Rational dual certificates for small N, checked by `norm_num`. -/

namespace UCFormal

"""
    body = []
    for N in Ns:
        txt, margin = emit(N)
        print(f"N={N}: exact margin {float(margin):.4e}")
        body.append(txt)
    out = os.path.join(ROOT, "lean", "UCFormal", "Inst.lean")
    open(out, "w", encoding="utf-8").write(port(head + "\n".join(body) + "\nend UCFormal\n"))
    print("written", out)
