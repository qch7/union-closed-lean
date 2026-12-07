# Full kernel check of `UCFormal.thm48`, 2026-12-04

**Result: PASS.** `UCFormal.thm48 : Thm48Claim` was built from a fresh checkout of commit
`9733211a88d6276fc67aafc3920d93f5173f3634`, including all 259 heavy kernel-check files, and depends exactly on
the three standard axioms:

```
'UCFormal.thm48' depends on axioms: [propext, Classical.choice, Quot.sound]
```

This was the first complete run of the formalization: before it, the `F42Run_*` (77 files) and `PcRun_*` (95 files)
stages had not been run in full.

The run was driven by [`lean/scripts/verify_thm48_independent.sh`](../../lean/scripts/verify_thm48_independent.sh).
The files in this directory are its outputs, copied verbatim. The only edit is to `progress.txt`, where the hostname
and three Chinese-locale timestamps were rewritten. [`logs/`](logs/) holds the raw Lake build logs of every stage,
the memory/load monitor (`mem.log`, one line every 20 s), the Mathlib cache log, `STATUS` and the two (empty)
`git status --porcelain` outputs, all unedited.

**Commit hash.** At run time this commit was `91b788f031f1671fd6c0be1b2d60a07dc3927972`, the hash that appears in
the run's own outputs. Later on 2026-12-04 the repository history was rewritten to change author metadata only. The
commit became `9733211a…`, and both have the same tree `3bc3d4aa82288fb53cf2bfe9f389942c5f69344c`, so every file
that was checked is byte-for-byte the same.

## Setup

| | |
|---|---|
| Commit | `9733211a88d6276fc67aafc3920d93f5173f3634` (tree `3bc3d4aa…`; `91b788f0…` at run time) |
| `Statements.lean` sha256 | `27b16a50df616de8ee2c3346253fe2038cb1e812a55636256891b1b880743f91` (unchanged before/after) |
| Toolchain | Lean 4.36.0 (`611c117b`), Lake 5.0.0, elan 4.5.0 ([`versions.txt`](versions.txt)) |
| Mathlib | v4.36.0 (`fc4f59e5`), official pre-built cache (`lake exe cache get`) |
| Machine | physical Linux server, 2 × Xeon Gold 6330 (56 cores / 112 threads), 125 GB RAM, shared with other users (~50 GB available) |
| Wall time | 2026-12-03 23:06:54 → 2026-12-04 01:20:10 (UTC+8), about 2 h 13 min |

## What was checked

| Stage | Modules | Jobs | Wall time |
|---|---|---|---|
| `DualC_*` (finite-N dual certificates) | 52 | 16 | 17 min 35 s |
| default target `UCFormal` (incl. `RInstN1299`, `Tail*`, `DualFinal`) | – | – | 4 min 55 s |
| `F42Run_*` → `F42Final` | 77 | 16, then 10 | ≈ 31 min + 1 min |
| `PcRun_*` → `PcFinal` | 95 | 6 | 61 min 25 s + 19 s |
| `PbRun_*` → `PbAll` → `PbFinal` | 35 | 8 | 9 min 39 s + 4 min 10 s |
| `UCFormal.Thm48` | 1 | – | 19 s |

Every `lake build` exited with 0. The build logs contain no `error:` and no `declaration uses 'sorry'`. The roughly 2900
warnings (2888 in [`logs/`](logs/)) come in two kinds only: the module-system hint for `import Mathlib`, and
linter/deprecation notices such as unused `simp` arguments or the deprecated `if_neg`/`push_neg`.
[`logs/build_thm48.log`](logs/build_thm48.log) contains the output of the `#print axioms UCFormal.thm48` at the end of
`Thm48.lean`.

## Independent axiom audit

(The audit files are stored here as `*.lean.txt` so that the repository contains no Lean file outside `lean/`, as the Palomar registry requires; rename them to `.lean` to run them.)

[`AuditTerm.lean.txt`](AuditTerm.lean.txt) restates the theorem from scratch, without `UnionClosed`, `freq` or
`Thm48Claim`, and uses `UCFormal.thm48` directly as the proof term:

```lean
theorem indep_thm48 :
    ∀ (n : ℕ) (F : Finset (Finset (Fin n))),
      (∀ A ∈ F, ∀ B ∈ F, A ∪ B ∈ F) → 2 ≤ F.card →
      ∃ i : Fin n, (383180000 / 1000000000 : ℝ) ≤ ((F.filter (fun A => i ∈ A)).card : ℝ) / F.card :=
  UCFormal.thm48
```

Since this type-checks, the statement proved is definitionally the one written out above. The file also prints the
axioms of the intermediate audit points. [`AuditTactic.lean.txt`](AuditTactic.lean.txt) states the bound as `0.38318` and
derives it with tactics.

Output ([`audit_term.out`](audit_term.out), [`audit_tactic.out`](audit_tactic.out)):

```
'indep_thm48' depends on axioms: [propext, Classical.choice, Quot.sound]
'UCFormal.thm48' depends on axioms: [propext, Classical.choice, Quot.sound]
'UCFormal.thm48_of_arb' depends on axioms: [propext, Classical.choice, Quot.sound]
'UCFormal.thm48_of_pointwise' depends on axioms: [propext, Classical.choice, Quot.sound]
'UCFormal.FC.F42Nonneg_proof' depends on axioms: [propext, Classical.choice, Quot.sound]
'UCFormal.PCC.interior_all' depends on axioms: [propext, Classical.choice, Quot.sound]
'UCFormal.PCC.pointwise_of_interior' depends on axioms: [propext, Classical.choice, Quot.sound]
'indep_thm48'' depends on axioms: [propext, Classical.choice, Quot.sound]
```

## Acceptance criteria (`lean/AGENTS.md` §5)

| # | Criterion | Result |
|---|---|---|
| 1 | Build of `UCFormal.Thm48` from a fresh checkout, exit code 0, no `error:` | pass |
| 2 | Axioms are exactly `propext, Classical.choice, Quot.sound` | pass |
| 3 | `Statements.lean` unchanged (sha256 above); `Thm48.lean` still states `theorem thm48 : Thm48Claim` | pass ([`hashes_before.txt`](hashes_before.txt) = [`hashes_after.txt`](hashes_after.txt)) |
| 4 | `lean-toolchain`, `lake-manifest.json` unchanged | pass |
| – | `git status --porcelain` empty after the build | pass |

[`keyword_scan.txt`](keyword_scan.txt) lists every occurrence of `sorry`, `axiom`, `native_decide`, `implemented_by`,
`@[extern]`, `unsafe`, `ofReduceBool`, `trustCompiler`, `skipKernelTC`, `run_cmd`, `run_elab` and `import Lean` in
`lean/UCFormal/*.lean`. All 34 hits are in comments or docstrings.

## Incidents during the run (none affects the result)

1. **Clone from GitHub stalled.** The server's `git clone` from GitHub hung, so the same commit was transferred as a
   git bundle and cloned from that. The HEAD was then checked to be `91b788f0…`.
2. **`lake exe cache get` failed with EMFILE.** The server's default soft open-file limit is 1024, too low for
   `leantar` decompressing about 9100 files. The script now raises the soft limit to 65536.
3. **Memory pressure in F42.** `F42Run_*` processes grow during the kernel computation. With 16 jobs, available memory
   fell to 6 GB at the end of the first batch. The run was stopped and resumed with 10 jobs; finished modules were
   skipped. After the resume the minimum available memory was 17 GB.

## Not covered

- **Faithfulness of the definitions** in `lean/UCFormal/Statements.lean` (`UnionClosed`, `freq`, `Thm48Claim`). A
  kernel check cannot cover this; it needs human review.
- **External kernel replay.** The build was not re-checked with `leanchecker`, `lean4lean` or `nanoda`.
- **Mathlib from source.** Mathlib was not recompiled; the official cache was used.
- **Generator reproducibility.** The Python generators were not re-run. Their output is re-checked by the kernel, so a
  generator bug can only make the build fail, never make it pass.
