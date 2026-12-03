import sys; sys.path.insert(0, "pb_proto")
from pb_proto import *
L = ["import UCFormal.PbComp", "namespace UCFormal.PCC", ""]
for a, expr in [("B:0:1:0:0", "taskB 0 1"), ("R:1:2:0:1", "taskR 1 2 0 1"), ("D:1:2:43:43", "taskD 1 2 43")]:
    kind, nm, w, i, j = a.split(":"); t = search(kind, int(nm), int(w), int(i), int(j))
    assert replay(kind, int(nm), int(w), int(i), int(j), t)
    print(a, leaves(t))
    L.append(f"theorem t_{kind}_{nm}_{w}_{i}_{j} : {expr} {lean_tree(t)} = true := by decide +kernel")
L += ["", "end UCFormal.PCC", ""]
open("lean/UCFormal/PbTest2.lean", "w").write("\n".join(L))
