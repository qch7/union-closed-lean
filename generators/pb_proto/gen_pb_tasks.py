"""Plan and write the kernel checks of the boundary cells (cell 0 in x or cell 43 in y) of the pointwise
inequalities.  Bit-exact mirror: pb_proto.py  <->  lean/UCFormal/PbComp.lean.

Task index k < 696 (see PbIndex.lean): nm = k/174, w = k/87%2+1, u = k%87:
  u < 43: rectangle (0, u+1);  43 <= u < 85: rectangle (u-42, 43);  u = 85: triangle (43,43);
  u = 86: corner (0,0) (blow-up B, or triangle D if B is not applicable).
Each task gets a split tree (searched here); the Lean checker only replays it.  Trees with more than CAP
leaves are cut into subtrees, each its own `decide +kernel` theorem, glued with chkR_sx / ... .
Correctness never depends on this script: a wrong plan only makes a kernel check fail.

Outputs  lean/UCFormal/PbRun_kkk.lean, PbTree.lean, PbAll.lean, lean/pb_tasks.json
Usage    python pb_proto/gen_pb_tasks.py [CAP] [FILECAP]      (PB_DRY=1: sorry stubs)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "module_port"))
from port_to_module import port  # emit Lean files in module-system form (Palomar)
import sys, os, json, time
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pb_proto as B

CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 40
FILECAP = int(sys.argv[2]) if len(sys.argv) > 2 else 160
TASKW = 0.5
DRY = os.environ.get("PB_DRY") == "1"
TACTIC = "sorry" if DRY else "decide +kernel"
NL = "\n"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
OUT = os.path.join(ROOT, "lean", "UCFormal")
NT = 696


def dec(k):
    nm, w, u = k // 174, k // 87 % 2 + 1, k % 87
    if u < 43: return nm, w, "R", 0, u + 1
    if u < 85: return nm, w, "R", u - 42, 43
    if u == 85: return nm, w, "D", 43, 43
    return nm, w, "C", 0, 0


def work(k):
    nm, w, kind, i, j = dec(k)
    if kind == "C":
        pre, _ = B.make_test("B", nm, w, 0, 0)
        if pre:
            try:
                t = B.search("B", nm, w, 0, 0)
                return k, "B", t
            except RuntimeError:
                pass
        return k, "D", B.search("D", nm, w, 0, 0)
    return k, kind, B.search(kind, nm, w, i, j)


def chk_head(kind, nm, w, i, j):
    """the checker applied to (tree, X, Y), as Lean text"""
    if kind == "R":
        return f"chkR (coefB {nm} {w} {i} {j}) {w} {i} {j} (linOk (coefB {nm} {w} {i} {j}) (relK {w}))"
    if kind == "D":
        return f"chkD (coefB {nm} {w} {i} {i}) {w} {i} (linOk (coefB {nm} {w} {i} {i}) (relK {w})) (gn ({i} + 1), 1000000)"
    return f"chkB (coefB {nm} {w} 0 0) {w}"


def roots(kind, i):
    if kind == "R": return None
    if kind == "D": return f"(cellSeg {i})", f"(0, gn ({i} + 1) - gn {i}, 1000000)"
    return "(0, 1, 1)", "(0, 1, 1)"


def main():
    t0 = time.time()
    with mp.Pool(int(os.environ.get("NPROC", "6"))) as pool:
        res = {k: (kind, t) for k, kind, t in pool.imap_unordered(work, range(NT), chunksize=2)}
    print("search done", f"{time.time()-t0:.0f}s", "total leaves", sum(B.leaves(t) for _, t in res.values()),
          "max", max(B.leaves(t) for _, t in res.values()))

    leaves_thm = []     # (name, statement, cost)
    combos = []         # (name, statement, proof)
    finals = []         # Lean term for RB k
    for k in range(NT):
        nm, w, kind0, i, j = dec(k)
        kind, T = res[k]
        if kind == "D" and kind0 == "C": i = j = 0
        head = chk_head(kind, nm, w, i, j)
        if kind == "R":
            X0, Y0 = f"(cellSeg {i})", f"(cellSeg {j})"
            top = f"taskR {nm} {w} {i} {j}"
        elif kind == "D":
            X0, Y0 = roots("D", i)
            top = f"taskD {nm} {w} {i}"
        else:
            X0, Y0 = roots("B", 0)
            top = None
        cnt = [0]

        def split(t, X, Y):
            n = B.leaves(t)
            nmq = f"ps_{k}_{cnt[0]}"; cnt[0] += 1
            st = f"{head} {B.lean_tree(t)} {X} {Y} = true"
            if n + TASKW <= CAP or t == 'L':
                leaves_thm.append((nmq, st, n + TASKW))
                return nmq
            if t[0] == 'x':
                a = split(t[1], f"(lhalf {X})", Y); b = split(t[2], f"(rhalf {X})", Y)
            else:
                a = split(t[1], X, f"(lhalf {Y})"); b = split(t[2], X, f"(rhalf {Y})")
            lem = {"R": "chkR", "D": "chkD", "B": "chkB"}[kind] + "_s" + t[0]
            combos.append((nmq, st, f"{lem} {a} {b}"))
            return nmq
        rootname = split(T, X0, Y0)
        pk = f"pk_{k}"
        if kind == "B":
            combos.append((pk, f"taskB {nm} {w} {B.lean_tree(T)} = true",
                           f"taskB_of (by {TACTIC}) {rootname}"))
            finals.append(f"ofB {pk} (by decide) (by decide)")
        else:
            combos.append((pk, f"{top} {B.lean_tree(T)} = true", rootname))
            if kind == "R" and i == 0:
                finals.append(f"ofR0 {pk} (by decide) (by decide) (by decide)")
            elif kind == "R":
                finals.append(f"ofR43 {pk} (by decide) (by decide) (by decide)")
            elif i == 43:
                finals.append(f"ofD43 {pk} (by decide) (by decide)")
            else:
                finals.append(f"ofD0 {pk} (by decide) (by decide)")
    print("leaf theorems", len(leaves_thm), "max cost", max(c for _, _, c in leaves_thm), "combos", len(combos))

    files = []; cur = []; acc = 0
    for l in leaves_thm:
        if cur and acc + l[2] > FILECAP:
            files.append(cur); cur = []; acc = 0
        cur.append(l); acc += l[2]
    if cur: files.append(cur)
    for f in os.listdir(OUT):
        if (f.startswith("PbRun_") and f.endswith(".lean")) or f in ("PbTree.lean", "PbAll.lean"):
            os.remove(os.path.join(OUT, f))
    names = []
    for kf, fl in enumerate(files):
        L = ["import UCFormal.PbIndex",
             f"/-! Auto-generated by pb_proto/gen_pb_tasks.py (CAP {CAP}): {len(fl)} kernel checks, "
             f"about {sum(l[2] for l in fl):.0f} box tests. -/", "", "namespace UCFormal.PCC", ""]
        for nmq, st, _ in fl:
            L.append(f"theorem {nmq} : {st} := by")
            L.append(f"  {TACTIC}")
        L += ["", "end UCFormal.PCC", ""]
        nmf = f"PbRun_{kf:03d}"; names.append(nmf)
        open(os.path.join(OUT, nmf + ".lean"), "w", newline=NL, encoding="utf-8").write(port(NL.join(L)))
    L = ["import UCFormal.PbIndex"] + [f"import UCFormal.{n}" for n in names] + [
        "", "/-! Auto-generated by pb_proto/gen_pb_tasks.py: glue split trees, the task statements. -/", "",
        "namespace UCFormal.PCC", ""]
    for nmq, st, pf in combos:
        L.append(f"theorem {nmq} : {st} :=")
        L.append(f"  {pf}")
    L += ["", "end UCFormal.PCC", ""]
    open(os.path.join(OUT, "PbTree.lean"), "w", newline=NL, encoding="utf-8").write(port(NL.join(L)))
    L = ["import UCFormal.PbTree", "", "/-! Auto-generated by pb_proto/gen_pb_tasks.py: all boundary tasks. -/", "",
         "namespace UCFormal.PCC", ""]
    for k in range(NT):
        L.append(f"theorem pb_{k} : RB {k} := {finals[k]}")
    L.append("")
    L.append("theorem pacc_b0 : ∀ u < 1, RB (0 + u) := oneB pb_0")
    for k in range(1, NT):
        L.append(f"theorem pacc_b{k} : ∀ u < {k + 1}, RB (0 + u) :=")
        L.append(f"  joinB pacc_b{k-1} (oneB pb_{k}) (by decide) (by decide)")
    L += ["", f"theorem bdry_tasks : ∀ u < {NT}, RB (0 + u) := pacc_b{NT-1}", "", "end UCFormal.PCC", ""]
    open(os.path.join(OUT, "PbAll.lean"), "w", newline=NL, encoding="utf-8").write(port(NL.join(L)))
    plan = {"CAP": CAP, "FILECAP": FILECAP, "files": names,
            "kinds": {str(k): res[k][0] for k in range(NT)},
            "leaves": {str(k): B.leaves(res[k][1]) for k in range(NT)},
            "file_cost": [sum(l[2] for l in fl) for fl in files]}
    json.dump(plan, open(os.path.join(ROOT, "lean", "pb_tasks.json"), "w"))
    print(len(files), "run files; max cost per file", max(plan["file_cost"]), f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
