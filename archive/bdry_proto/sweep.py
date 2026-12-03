import sys, time, json, multiprocessing as mp
import bd3 as bd2
NAMES = ["Lfl", "cs", "gt", "chi"]
def tasks():
    T = []
    for nm in NAMES:
        for w in (1, 2):
            for j in range(1, 44): T.append((nm, w, 0, j))
            for i in range(1, 44): T.append((nm, w, i, 43))
    return T
def work(t):
    t0 = time.time(); n, f, md = bd2.run(t, budget=20000)
    return t, n, len(f), f[:1], time.time() - t0
if __name__ == "__main__":
    T = tasks(); res = []
    with mp.Pool(6) as p:
        for r in p.imap_unordered(work, T):
            res.append(r)
            if r[2] or r[1] > 300: print(r, flush=True)
    print("tasks", len(res), "fails", sum(1 for r in res if r[2]), "total boxes", sum(r[1] for r in res),
          "max", max(r[1] for r in res))
    json.dump([[list(r[0]), r[1], r[2]] for r in res], open("sweep.json", "w"))
