"""Profile the Arb stage-5 interior run: box count per (cert, G, i, j) task. Usage: python profile_stage5.py cs 2"""
import sys, os, json, time, importlib.util, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("s5", os.path.join(ROOT, "arb_stage5_pointwise.py"))
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)

def run(t):
    t0 = time.time(); task, nc, no, nb, und = S.run_cell(t, maxdepth=40)
    return list(task), nb, len(und), time.time() - t0

if __name__ == "__main__":
    name, which = sys.argv[1], int(sys.argv[2])
    T = [(name, which, i, j) for i in range(1, 43) for j in range(i, 43)]
    with mp.Pool(16) as pool:
        res = pool.map(run, T, chunksize=1)
    res.sort(key=lambda r: -r[1])
    json.dump(res, open(os.path.join(HERE, f"profile_{name}{which}.json"), "w"))
    tot = sum(r[1] for r in res)
    print("total", tot)
    for r in res[:25]:
        print(r)
    print("diag share", sum(r[1] for r in res if r[0][2] == r[0][3]) / tot)
