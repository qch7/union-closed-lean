import sys
from bd_proto import *
names = ["x","y","px","py","hs","hr","hx","hy"]
def f(I): return (I[0]+I[1])/2/ONE
for t in sys.argv[1:]:
    nm, w, i, j = t.split(":"); F = coeffs(nm, int(w), int(i), int(j))
    print(t, "c", f"{f(F.c):.3e}")
    print("  lin:", {names[k]: f"{f(F.a[k]):.3e}" for k in range(8) if F.a[k] != ZERO})
    print("  quad:", {names[k]+"*"+names[l]: f"{f(F.q[k][l]):.3e}" for k in range(8) for l in range(k,8) if F.q[k][l] != ZERO})
