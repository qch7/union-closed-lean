import sys, time
from naive_count import naive, GQ, S
from fractions import Fraction as Fr
def run(task, maxd=80, budget=300000):
    name, w, i, j = task
    st = [(GQ[i], GQ[i+1], GQ[j], GQ[j+1], 0)]; n = 0; fails = []
    while st:
        x0, x1, y0, y1, d = st.pop(); n += 1
        if n > budget: return n, ["budget"]
        ok, G = naive(name, w, i, j, x0, x1, y0, y1)
        if ok: continue
        if d >= maxd: fails.append((float(x0), float(x1), float(y0), float(y1))); continue
        xm = (x0 + x1) / 2; ym = (y0 + y1) / 2
        # axis choice: which half-split improves the worse child more
        okx = min(naive(name, w, i, j, x0, xm, y0, y1)[1].lower(), naive(name, w, i, j, xm, x1, y0, y1)[1].lower()) if True else None
        oky = min(naive(name, w, i, j, x0, x1, y0, ym)[1].lower(), naive(name, w, i, j, x0, x1, ym, y1)[1].lower())
        if okx >= oky: st += [(x0, xm, y0, y1, d+1), (xm, x1, y0, y1, d+1)]
        else: st += [(x0, x1, y0, ym, d+1), (x0, x1, ym, y1, d+1)]
    return n, fails
if __name__ == "__main__":
    for t in sys.argv[1:]:
        t = tuple(a if k == 0 else int(a) for k, a in enumerate(t.split(":")))
        t0 = time.time(); n, f = run(t)
        print(t, "boxes", n, "fails", len(f), f[:2], f"{time.time()-t0:.1f}s", flush=True)
