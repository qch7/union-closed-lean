"""emit Lean `Task` literals (UCFormal.PCC) for given tasks + a kernel check theorem each"""
import sys, int2_proto as I
NL = chr(10)


def iv(X): return f"(({X[0]} : Int), ({X[1]} : Int))"


def side(k):
    if k in (32, 33):
        return "{ spec := true, hg := zero, iw := zero }"
    return "{ spec := false, hg := " + iv(I.HG[k]) + ", iw := " + iv(I.inv(I.sub(I.HG[k + 1], I.HG[k]))) + " }"


def task_lit(nm, w, i, j):
    F = I.coeffs(nm, w, i, j)
    a = "[" + ", ".join(iv(t) for t in F.a) + "]"
    q = "[" + ", ".join("[" + ", ".join(iv(t) for t in r) + "]" for r in F.q) + "]"
    num = lambda g: int(g * 10 ** 6)
    return (f"{{ C := {{ c := {iv(F.c)}, a := {a}, q := {q} }}, sx := {side(i)}, sy := {side(j)},"
            f" diag := {'true' if i == j else 'false'}, pi := {num(I.gq[i])}, pi1 := {num(I.gq[i + 1])},"
            f" pj := {num(I.gq[j])}, pj1 := {num(I.gq[j + 1])} }}")


if __name__ == "__main__":
    out = sys.argv[1]; tasks = [t.split(":") for t in sys.argv[2:]]
    L = ["import UCFormal.PcComp", "", "namespace UCFormal.PCC", ""]
    for nm, w, i, j in tasks:
        w, i, j = int(w), int(i), int(j)
        nmT = f"T_{nm}_{w}_{i}_{j}"
        L.append(f"def {nmT} : Task := {task_lit(nm, w, i, j)}")
        L.append(f"theorem chk_{nm}_{w}_{i}_{j} : chk {nmT} 0 0 0 40 = true := by decide +kernel")
        L.append("")
    L.append("end UCFormal.PCC")
    open(out, "w", encoding="utf-8").write(NL.join(L) + NL)
