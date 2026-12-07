"""Plan the kernel checks of the interior pointwise inequalities (cells 1..42) so that every
`decide +kernel` theorem stays small (kernel memory grows ~25 MB per box; 621 boxes in one theorem hit 15 GB).

Task index  t = ((nm*2 + (w-1))*43 + i)*43 + j,  0 <= t < 14792  (nm 0..3 = Lfl, cs, gt, chi; w = 1, 2),
`chkT t` (UCFormal/PcSplit.lean) is trivially true unless 1 <= i <= j.

The integer prototype int2_proto.py (bit-identical coefficients to `PcCoef.mkTask`, same box test as
`PcComp.chk`) gives the box tree of every task.  Light tasks are grouped into contiguous index ranges
(`List.all` theorems, <= CAP box evaluations each); heavy tasks are split with `chk_of_children` until each
leaf has <= CAP evaluations.  The counts only drive load balancing: correctness never depends on them
(a wrong plan just makes a `decide +kernel` fail).

Outputs  lean/UCFormal/PcRun_kkk.lean  (kernel checks, about FILECAP evaluations per file)
         lean/UCFormal/PcTree.lean     (chk_of_children applications for heavy tasks)
         lean/UCFormal/PcFinal.lean    (index-range chain -> `interior_all`)
         lean/pc_tasks.json
Usage:   python gen_pc_tasks.py [CAP] [FILECAP]        (PC_DRY=1: `sorry` stubs, to test the assembly)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "module_port"))
from port_to_module import port  # emit Lean files in module-system form (Palomar)
import sys, os, json, time
import multiprocessing as mp
from fractions import Fraction as Fr
import int2_proto as P

CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 50
FILECAP = int(sys.argv[2]) if len(sys.argv) > 2 else 200
TASKW = 0.5          # cost of computing `mkTask` in the kernel, in box evaluations (load balancing only)
DRY = os.environ.get("PC_DRY") == "1"
TACTIC = "sorry" if DRY else "decide +kernel"
NAMES = ["Lfl", "cs", "gt", "chi"]
NT = 8 * 43 * 43
NL = "\n"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
OUT = os.path.join(ROOT, "lean", "UCFormal")
FUEL = 40


def dec(t):
    return t // 3698, t // 1849 % 2 + 1, t // 43 % 43, t % 43


def valid(t):
    _, _, i, j = dec(t)
    return 1 <= i <= j


def task_tree(t):
    """box tree of task t: (ok, evals, children|None), exactly as `chk` recurses"""
    nm, w, i, j = dec(t)
    F = P.coeffs(NAMES[nm], w, i, j); M = P.full_q(F)
    diag = i == j
    gi, gi1, gj = P.gq[i], P.gq[i + 1], P.gq[j]
    Wx = gi1 - gi; Wy = Wx if diag else P.gq[j + 1] - gj

    def rec(L, a, b, fuel):
        if diag and gi + Wx * (a + b) * Fr(1, 2 ** L) > gi1:
            return (True, 0, None)
        try:
            ok = P.box_ok(F, M, diag, i, j, gi, Wx, gj, Wy, L, a, b)
        except AssertionError:
            ok = False
        if ok:
            return (True, 1, None)
        if fuel == 0:
            return (False, 1, None)
        ch = [rec(L + 1, 2 * a + da, 2 * b + db, fuel - 1) for da in (0, 1) for db in (0, 1)]
        return (all(c[0] for c in ch), 1 + sum(c[1] for c in ch), ch)

    return rec(0, 0, 0, FUEL)


def work(t):
    return t, task_tree(t)


def task_term(t):
    nm, w, i, j = dec(t)
    return f"(mkTask hgComp {nm} {w} {i} {j})"


def main():
    t0 = time.time()
    tasks = [t for t in range(NT) if valid(t)]
    assert len(tasks) == 7224
    with mp.Pool(int(os.environ.get("NPROC", "12"))) as pool:
        res = dict(pool.map(work, tasks, chunksize=4))
    bad = [t for t in tasks if not res[t][0]]
    assert not bad, f"prototype check FAILED for {bad[:5]}"
    print("prototype ok, total box evaluations", sum(res[t][1] for t in tasks), f"{time.time()-t0:.0f}s")

    leaves = []        # ('range', s, n, cost) | ('node', t, L, a, b, fuel, cost)
    combos = []        # (t, L, a, b, fuel) bottom-up

    def split(t, L, a, b, fuel, node):
        ok, ev, ch = node
        if ev + TASKW <= CAP or ch is None:
            leaves.append(('node', t, L, a, b, fuel, ev + TASKW)); return
        for k, (da, db) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            split(t, L + 1, 2 * a + da, 2 * b + db, fuel - 1, ch[k])
        combos.append((t, L, a, b, fuel))

    rng = None
    heavy = []
    for t in range(NT):
        cost = (res[t][1] + TASKW) if valid(t) else 0
        if cost <= CAP:
            if rng and rng[3] + cost <= CAP:
                rng[2] += 1; rng[3] += cost
            else:
                if rng: leaves.append(tuple(rng))
                rng = ['range', t, 1, cost]
        else:
            if rng: leaves.append(tuple(rng)); rng = None
            heavy.append(t)
            split(t, 0, 0, 0, FUEL, res[t])
    if rng: leaves.append(tuple(rng))
    print("leaf theorems", len(leaves), " max leaf cost", max(l[-1] for l in leaves),
          " heavy tasks", len(heavy), " combos", len(combos))

    files = []; cur = []; acc = 0
    for l in leaves:
        if cur and acc + l[-1] > FILECAP:
            files.append(cur); cur = []; acc = 0
        cur.append(l); acc += l[-1]
    if cur: files.append(cur)
    for f in os.listdir(OUT):
        if (f.startswith("PcRun_") and f.endswith(".lean")) or f in ("PcTree.lean", "PcFinal.lean"):
            os.remove(os.path.join(OUT, f))
    names = []
    for k, fl in enumerate(files):
        lines = ["import UCFormal.PcSplit",
                 f"/-! Auto-generated by gen_pc_tasks.py (CAP {CAP}): {len(fl)} kernel checks, "
                 f"about {sum(l[-1] for l in fl):.0f} box evaluations. -/",
                 "namespace UCFormal.PCC", ""]
        for l in fl:
            if l[0] == 'range':
                _, s, n, _ = l
                lines.append(f"theorem pr_{s} : ((List.range {n}).all fun u => chkT ({s} + u)) = true := by")
            else:
                _, t, L, a, b, fu, _ = l
                lines.append(f"theorem pn_{t}_{L}_{a}_{b} : chk {task_term(t)} {L} {a} {b} {fu} = true := by")
            lines.append("  " + TACTIC)
        lines += ["", "end UCFormal.PCC", ""]
        nmf = f"PcRun_{k:03d}"
        names.append(nmf)
        open(os.path.join(OUT, nmf + ".lean"), "w", newline=NL).write(port(NL.join(lines)))

    lines = ["import UCFormal.PcSplit"] + [f"import UCFormal.{n}" for n in names] + [
        "/-! Auto-generated by gen_pc_tasks.py: assembles split subtrees of heavy tasks with `chk_of_children`. -/",
        "namespace UCFormal.PCC", ""]
    for (t, L, a, b, fu) in combos:
        c = [f"pn_{t}_{L+1}_{2*a+da}_{2*b+db}" for da in (0, 1) for db in (0, 1)]
        lines.append(f"theorem pn_{t}_{L}_{a}_{b} : chk {task_term(t)} {L} {a} {b} {fu} = true :=")
        lines.append(f"  chk_of_children (L := {L}) (a := {a}) (b := {b}) (f := {fu - 1}) {' '.join(c)}")
    lines += ["", "end UCFormal.PCC", ""]
    open(os.path.join(OUT, "PcTree.lean"), "w", newline=NL).write(port(NL.join(lines)))

    # chain over t = 0 .. NT-1
    segs = []
    rng_by_start = {l[1]: l for l in leaves if l[0] == 'range'}
    t = 0
    while t < NT:
        if t in rng_by_start:
            _, s0, n, _ = rng_by_start[t]
            segs.append((n, f"ofRange (s := {s0}) (n := {n}) pr_{s0}")); t += n
        else:
            nm, w, i, j = dec(t)
            segs.append((1, f"ofSingle (t := {t}) (nm := {nm}) (w := {w}) (i := {i}) (j := {j}) pn_{t}_0_0_0 "
                            f"(by norm_num) (by norm_num) (by norm_num) (by norm_num)")); t += 1
    assert sum(n for n, _ in segs) == NT
    L = ["import UCFormal.PcTree", "",
         "/-! Auto-generated by gen_pc_tasks.py: the interior pointwise inequalities from the kernel checks. -/", "",
         "namespace UCFormal.PCC", "", "open UCFormal.PC", ""]
    cum = segs[0][0]
    L.append(f"theorem pacc_0 : ∀ u < {cum}, RT' (0 + u) := {segs[0][1]}")
    for k in range(1, len(segs)):
        n, term = segs[k]
        L.append(f"theorem pacc_{k} : ∀ u < {cum + n}, RT' (0 + u) :=")
        L.append(f"  join pacc_{k-1} ({term}) (by norm_num) (by norm_num)")
        cum += n
    L += ["",
          f"theorem all_tasks : ∀ u < 14792, RT' (0 + u) := pacc_{len(segs)-1}", "",
          "/-- all eight interior inequalities (certificate `nm`, `G_w`) on `g_1 ≤ x ≤ y ≤ g_43` -/",
          "theorem interior_all {nm w : ℕ} (hnm : nm < 4) (hw : w = 1 ∨ w = 2) {x y : ℝ}",
          "    (hx : g 1 ≤ x) (hxy : x ≤ y) (hy : y ≤ g 43) : 0 ≤ Ge nm w x y :=",
          "  interior_of (fun _ _ hi hij hj => chk_of_all all_tasks hnm hw hi hij hj) hx hxy hy", "",
          "end UCFormal.PCC", ""]
    open(os.path.join(OUT, "PcFinal.lean"), "w", newline=NL, encoding="utf-8").write(port(NL.join(L)))
    plan = {"CAP": CAP, "FILECAP": FILECAP, "files": names, "heavy": heavy,
            "file_cost": [sum(l[-1] for l in fl) for fl in files],
            "boxes": {str(t): res[t][1] for t in tasks}}
    json.dump(plan, open(os.path.join(ROOT, "lean", "pc_tasks.json"), "w"))
    print(len(files), "run files; cost per file max", max(plan["file_cost"]), "; segments", len(segs))


if __name__ == "__main__":
    main()
