# union-closed-lean

A Lean 4 / Mathlib formalization of a lower bound for Frankl's union-closed sets conjecture:

```lean
-- lean/UCFormal/Statements.lean
def Thm48Claim : Prop :=
  ∀ (n : ℕ) (F : Finset (Finset (Fin n))), UnionClosed F → 2 ≤ F.card →
    ∃ i : Fin n, (383180000 / 1000000000 : ℝ) ≤ freq F i
```

In words: every union-closed family of at least two subsets of an `n`-element set has an element that lies in at
least a `0.38318` fraction of the sets. The final theorem is `UCFormal.thm48 : Thm48Claim` in
[`lean/UCFormal/Thm48.lean`](lean/UCFormal/Thm48.lean).

## Status

| Part | Lean module(s) | State |
|---|---|---|
| Statement and reduction `F42Nonneg → PointwiseCerts → Thm48Claim` | `Statements`, `Thm46`, `Thm47`, `Assembly*`, … | proved, standard axioms only |
| Finite-`N` dual certificates (`N ≤ 1299`) and analytic tail (`N ≥ 1300`) | `DualC_*`, `DualAll`, `Tail*`, `DualFinal` | proved, standard axioms only |
| `F42Nonneg` (interval-arithmetic kernel checks) | `F42Comp`, `F42Sound*`, `F42Run_*`, `F42Final` | proved, standard axioms only (`FC.F42Nonneg_proof`) |
| `PointwiseCerts`: PSD part | `PcPsd`, `PcPsdCheck` | proved, standard axioms only |
| `PointwiseCerts`: interior cells | `PcComp`, `PcSound*`, `PcReduce*`, `PcSplit`, `PcRun_*`, `PcFinal` | proved, standard axioms only (`PCC.interior_all`) |
| `PointwiseCerts`: boundary cells and assembly | `PbComp`, `PbSound*`, `PbRun_*`, `PbAll`, `PbFinal` | proved, standard axioms only (`pointwise_of_interior`) |
| Final theorem | `Thm48` | **proved, standard axioms only (`UCFormal.thm48`)** |

"Standard axioms" means `#print axioms` reports exactly `propext`, `Classical.choice`, `Quot.sound`: no `sorry`,
no `native_decide` (all large computations use `decide +kernel`, i.e. they are checked by the Lean kernel).

**Full kernel check.** On 2026-12-04 the whole development, including all 259 heavy kernel-check files, was built
from a fresh checkout of commit `9733211a` (recorded at run time as `91b788f0`; same files). The run used an independent axiom audit that restates the theorem without
the repository's own definitions, and the result was
`'UCFormal.thm48' depends on axioms: [propext, Classical.choice, Quot.sound]`.
The setup, timings, audit files and outputs are in
[`verification/lean-kernel-run-2026-12-04/`](verification/lean-kernel-run-2026-12-04/README.md).

**Port to Lean's module system (for Palomar).** After that run, every `.lean` file under `lean/` was ported to Lean's
module system, which the Palomar registry requires: the header `import X` became `module`, `public import X`,
`@[expose] public section` (script: [`generators/module_port/port_to_module.py`](generators/module_port/port_to_module.py);
the generators in `generators/` now emit the same header), `UCFormal/{F42Bdry,HbBound,SingleEnt}.lean` additionally
use `import all Mathlib.Analysis.SpecialFunctions.BinaryEntropy` so that `unfold Real.binEntropy` still works, and the
six debugging `#eval` lines of `PbTest.lean` are commented out. The statement in `Statements.lean` and all proofs are
otherwise unchanged. The 2026-12-04 run above therefore describes the pre-port commit. For the ported version, the 84
light modules (everything except the generated `*Run_*`/`DualC_*` files, their aggregators and what depends on them)
and one generated file (`F42Run_000`) were built locally; the full kernel check of the ported version is run with
`lean/scripts/verify_thm48_independent.sh` and is not recorded here yet.

**Palomar files.** `lean/Challenge.lean` (the three definitions and the statement, with `sorry`), `lean/Solution.lean`
(imports the proof), `lean/comparator.json` and `lean/formalization.yaml`. `python lean/scripts/check_lean_sources.py`
checks Palomar's source rules (module header, at most 10,000 lines per file).

What the kernel check does **not** cover: that the definitions in `lean/UCFormal/Statements.lean`
(`UnionClosed`, `freq`, `Thm48Claim`) say what is intended. They are short and meant to be read by a human.

Some comments and docstrings predate the completed proof and are out of date. `Statements.lean`, for example, still
says the claim is "NOT proved" and "left as `sorry`", and parts of `Assembly.lean` and `Check.lean` mention `sorry`s
that no longer exist. `#print axioms` is authoritative. These comments were deliberately left untouched: editing any
`.lean` file changes the module hashes, so every dependent kernel check would have to be run again.

## Repository layout

```
lean/            Lean project (lakefile, toolchain, UCFormal/ sources incl. generated *Run_*.lean files);
                 see lean/AGENTS.md for how to verify and what counts as a proof
  scripts/       build drivers for the heavy kernel checks (see below)
  *_tasks.json   task plans written by the generators
generators/      Python scripts that write the generated Lean files (bit-exact mirrors of the Lean checkers)
  dual/          DualC_*, DualAll, Inst, RInst*, TailNum, TailG
  f42/           F42Run_*, F42Tree, F42Final
  pc_proto/      PcData, PcPsdData, PcRun_*, PcTree, PcFinal
  pb_proto/      PbRun_*, PbTree, PbAll
certificates/    numerical certificate data (cp19_clean_certs_0383180.npz) and the script that produced it
verification/    independent checks outside Lean (Arb / python-flint ball arithmetic, exact rationals),
                 plus the record of the full Lean kernel check (lean-kernel-run-2026-12-04/)
docs/            proof blueprint, proofs of Theorems 46/47, formalization log, audit notes (in Chinese)
archive/         research history: exploratory experiments, prototypes, drafts (not maintained)
```

## Building

Requirements: [elan](https://github.com/leanprover/elan) (the toolchain `leanprover/lean4:v4.36.0` is picked up from
`lean/lean-toolchain`), git, and network access for the Mathlib cache.

Light part (everything except the heavy kernel-check files):

```sh
cd lean
lake exe cache get
lake build                    # default target UCFormal
JOBS=2 scripts/run_pb_local.sh && lake build UCFormal.PbFinal
                              # boundary cells + assembly (35 kernel-check files, ≈2 CPU-hours)
```

(`run_pb_local.sh` builds the boundary check files `JOBS` at a time; a plain `lake build UCFormal.PbFinal` would
start all of them in parallel.)

Full theorem (heavy; meant for a Linux server). The script that produced the 2026-12-04 verification record clones
the pinned commit into a fresh work directory, builds every stage in memory-bounded batches, runs an independent axiom
audit and writes `PASS` or `FAIL_<stage>` to `<workdir>/evidence/STATUS`:

```sh
tmux new -s thm48
F42_JOBS=10 PC_JOBS=6 PB_JOBS=8 bash lean/scripts/verify_thm48_independent.sh ~/thm48_verify
```

On a 2 × Xeon Gold 6330 server with about 50 GB of free memory, this took about 2 h 15 min. The comment block at the
top of the script lists the measured memory headroom per stage. Use `REPO_URL=/path/to/bundle` if the server cannot
clone from GitHub.

The older per-stage drivers still work:

```sh
cd lean
scripts/run_thm48_server.sh
```

They run `F42Nonneg` (~4 CPU-hours), the interior cells (~2.2 CPU-hours) and the boundary cells, then build
`UCFormal.Thm48` and check its axioms. Every stage can be re-run and skips finished modules. On a shared machine,
watch out for three things:

- set `JOBS` explicitly, because the default is derived from *total* RAM, not available RAM;
- build `UCFormal.DualC_*` in batches first, because `run_f42_server.sh` otherwise starts all 52 of them at once;
- raise `ulimit -n` above 1024 before `lake exe cache get`.

Do not build all `*Run_*` modules at once on a desktop machine: each Lean process needs several GB.

## Regenerating the generated Lean files

All generators write into `lean/UCFormal/` relative to the repository root and can be run from any directory.
They need `numpy`, `scipy`, `mpmath`, `python-flint` (see `requirements.txt`).

```sh
python generators/pc_proto/gen_pc_data.py            # PcData.lean
python generators/pc_proto/gen_pc_psd.py             # PcPsdData.lean
python generators/dual/gen_tail_num.py               # TailNum.lean
python generators/dual/gen_tail_g.py                 # TailG.lean
python generators/dual/gen_lean_certs.py 1 2 3 4 5 6 7 8              # Inst.lean
python generators/dual/gen_reflect_certs.py RInst1 1 2 3 4 5 6 7 8 9 10 11 12
UC_ANALYTIC_FROM=1000 python generators/dual/gen_reflect_certs.py RInstN1299 1299
python generators/dual/gen_all_dual.py               # DualC_*.lean, DualAll.lean
python generators/f42/gen_f42_tasks.py               # F42Run_*, F42Tree, F42Final (multiprocessing, heavy)
python generators/pc_proto/gen_pc_tasks.py           # PcRun_*, PcTree, PcFinal (multiprocessing, heavy)
python generators/pb_proto/gen_pb_tasks.py           # PbRun_*, PbTree, PbAll (multiprocessing, heavy)
```

The light generators above were re-run after the repository was reorganized and reproduce the committed files byte
for byte. The witnesses they emit are untrusted: Lean re-checks every one of them.

## Independent numerical verification

`verification/` contains the original rigorous floating-point checks (Arb ball arithmetic via `python-flint`) of the
same inequalities, plus cross-checks between the Lean definitions and the scripts. They are *not* part of the Lean
proof; they were used to find the certificates and to audit hand-derived inequalities. See `docs/audit.md` for an
erratum found during that audit (stage 7, corner (0,0)) and how it was fixed.

## License

Apache License 2.0, see [`LICENSE`](LICENSE).
