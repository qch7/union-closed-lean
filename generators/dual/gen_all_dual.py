"""Generate all chunk files DualC_a_b.lean for N=1..1299 (chunks of 25) in parallel, plus DualAll.lean."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "module_port"))
from port_to_module import port  # emit Lean files in module-system form (Palomar)
import subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
py = sys.executable
CH, NMAX = 25, 1299
chunks = [(a, min(a + CH - 1, NMAX)) for a in range(1, NMAX + 1, CH)]

def run(ab):
    a, b = ab
    r = subprocess.run([py, "-I", os.path.join(here, "gen_reflect2.py"), f"DualC_{a}_{b}"] + [str(n) for n in range(a, b + 1)],
                       capture_output=True, text=True)
    ok = r.returncode == 0
    print(f"chunk {a}-{b}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok: print(r.stdout[-500:], r.stderr[-1500:], flush=True)
    return ok

if __name__ == "__main__":
    only = [tuple(map(int, x.split("-"))) for x in sys.argv[1:]]
    todo = only or chunks
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(run, todo))
    print("all ok" if all(res) else "SOME FAILED")
    o = ["import Mathlib", ""] + [f"import UCFormal.DualC_{a}_{b}" for a, b in chunks] + ["", "namespace UCFormal", "", "open QCert", "",
         f"theorem ok2_all : ∀ N : ℕ, 1 ≤ N → N ≤ {NMAX} → ∃ C : QCert, C.Ok2 N := by", "  intro N h1 h2"]
    for i, (a, b) in enumerate(chunks):
        if i < len(chunks) - 1:
            o.append(f"  rcases Nat.lt_or_ge N {b + 1} with h | h")
            o.append(f"  · exact chunk_{a}_{b} N (by omega) (by omega)")
        else:
            o.append(f"  exact chunk_{a}_{b} N (by omega) (by omega)")
    o += ["", "end UCFormal"]
    open(os.path.join(ROOT, "lean", "UCFormal", "DualAll.lean"), "w", encoding="utf8").write(port("\n".join(o) + "\n"))
