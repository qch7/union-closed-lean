import sys, time
from bd_proto import *
def run2(task, maxd=80, budget=100000):
    name, w, i, j = task
    F = coeffs(name, w, i, j)
    st = [(gq[i], gq[i + 1], gq[j], gq[j + 1], 0)]; n = 0; fails = []
    while st:
        x0, x1, y0, y1, d = st.pop(); n += 1
        if n > budget: return n, ["budget"]
        lo = box_lower(F, atoms(i, j, x0, x1, y0, y1))
        if lo >= 0: continue
        if d >= maxd: fails.append((float(x0), float(x1), float(1-y0), float(1-y1))); continue
        xm = (x0 + x1) / 2; ym = (y0 + y1) / 2
        cx = [box_lower(F, atoms(i, j, x0, xm, y0, y1)), box_lower(F, atoms(i, j, xm, x1, y0, y1))]
        cy = [box_lower(F, atoms(i, j, x0, x1, y0, ym)), box_lower(F, atoms(i, j, x0, x1, ym, y1))]
        # prefer the split that certifies a child; else the larger min
        px = sum(c >= 0 for c in cx); py = sum(c >= 0 for c in cy)
        if (px, min(cx)) >= (py, min(cy)): st += [(x0, xm, y0, y1, d + 1), (xm, x1, y0, y1, d + 1)]
        else: st += [(x0, x1, y0, ym, d + 1), (x0, x1, ym, y1, d + 1)]
    return n, fails
for t in sys.argv[1:]:
    t = tuple(a if k == 0 else int(a) for k, a in enumerate(t.split(":")))
    t0 = time.time(); n, f = run2(t)
    print(t, "boxes", n, "fails", len(f), f[:3], f"{time.time()-t0:.1f}s", flush=True)
