import sys; sys.path.insert(0, "pb_proto")
from pb_proto import *
for (nm, w, i, j) in [(3, 2, 22, 43), (0, 1, 0, 5), (1, 2, 0, 42), (2, 1, 43, 43), (0, 2, 32, 43)]:
    F = coeffsB(nm, w, i, j); rel = linOk(F, relK(w))
    x0, x1, y0, y1 = gq[i], gq[i + 1], gq[j], gq[j + 1]
    Z = atoms4(x0, x1, y0, y1)
    print(nm, w, i, j, [slopeLow(G, Z) for G in candBox(F, w, i, j, rel, x0, x1, y0, y1)], Z[2], Z[4])
F = coeffsB(0, 1, 0, 0)
print("B", slopeLow(scaleC(relax00(F, 1, omHi(Fr(1, 2))), segI(Fr(1, 4), Fr(1, 2))), zbox(segI(Fr(1, 4), Fr(1, 2)))))
