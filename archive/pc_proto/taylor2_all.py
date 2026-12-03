"""Second-order Taylor bound over all interior tasks (cells 1..42, x <= y): total box count."""
import sys, time, json, multiprocessing as mp
import taylor2_test as T


def work(task):
    t = time.time(); nb, und = T.run(task, 2, 2_000_000)
    return list(task), nb, und, time.time() - t


if __name__ == "__main__":
    tasks = [(nm, w, i, j) for nm in ("Lfl", "cs", "gt", "chi") for w in (1, 2) for i in range(1, 43) for j in range(i, 43)]
    t0 = time.time()
    with mp.Pool(16) as pool:
        res = pool.map(work, tasks, chunksize=4)
    res.sort(key=lambda r: -r[1])
    json.dump(res, open("taylor2_all.json", "w"))
    tot = sum(r[1] for r in res)
    bad = [r for r in res if r[2] != 0]
    print(f"total boxes {tot}  tasks {len(res)}  undecided/budget {len(bad)}  wall {time.time()-t0:.0f}s")
    for nm in ("Lfl", "cs", "gt", "chi"):
        for w in (1, 2):
            print(nm, w, sum(r[1] for r in res if r[0][0] == nm and r[0][1] == w))
    print("top", res[:8])
    print("bad", bad[:10])
