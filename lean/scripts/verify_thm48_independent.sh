#!/usr/bin/env bash
# Independent full kernel check of UCFormal.thm48 on a (possibly shared) Linux server.
#
#   tmux new -s thm48
#   F42_JOBS=10 PC_JOBS=6 PB_JOBS=8 bash verify_thm48_independent.sh ~/thm48_verify
#   cat ~/thm48_verify/evidence/STATUS        # PASS or FAIL_<stage>
#
# What it does (all output goes to <workdir>/evidence):
#   * clones REPO_URL into <workdir>/union-closed-lean and checks out COMMIT (detached); refuses to run
#     if Statements.lean does not have one of the reviewed sha256 values (STMT_SHAS) or Thm48.lean no longer states
#     `theorem thm48 : Thm48Claim`;
#   * records hashes, git status, toolchain versions and a keyword scan (sorry/axiom/native_decide/...);
#   * builds every heavy stage in batches of *_JOBS modules (Lake itself starts all modules at once):
#     DualC_* -> default target -> F42Run_* -> F42Final -> PcRun_* -> PcFinal -> PbRun_* -> PbAll ->
#     PbFinal -> Thm48;
#   * runs its own axiom audit (audit/AuditTerm.lean, audit/AuditTactic.lean): the theorem is restated
#     from scratch without UnionClosed/freq/Thm48Claim and must depend exactly on
#     [propext, Classical.choice, Quot.sound];
#   * re-checks the hashes and that `git status --porcelain` is empty, then writes STATUS=PASS.
#
# Memory: each stage waits for enough MemAvailable before starting a batch, and a monitor kills this
# run's own lean processes (only those whose cwd is inside the checkout) if MemAvailable drops below
# 8 GB.  Measured on 2x Xeon Gold 6330 with ~50 GB available: DualC 16 jobs (min 27 GB free),
# F42 10 jobs (min 17 GB free; 16 jobs went down to 6 GB), Pc 6 jobs (min 25 GB), Pb 8 jobs (min 26 GB);
# total about 2 h 15 min wall time.  Re-running is safe: finished modules are skipped.
#
# Environment overrides: REPO_URL, COMMIT, DUALC_JOBS, F42_JOBS, PC_JOBS, PB_JOBS.
# REPO_URL may also be a local path or a git bundle (useful when the server cannot reach GitHub).
set -uo pipefail
W=${1:?usage: verify_thm48_independent.sh <workdir>}
REPO_URL=${REPO_URL:-https://github.com/qch7/union-closed-lean.git}
# default: the commit of the 2026-12-04 run (recorded then as 91b788f0; same tree 3bc3d4aa after the
# author-metadata rewrite of the history)
COMMIT=${COMMIT:-9733211a88d6276fc67aafc3920d93f5173f3634}
# sha256 of every reviewed version of Statements.lean; the versions differ only in comments
#   27b16a50...  first public commit (used by the 2026-12-04 run)
#   80d75823...  stale proof-status comments updated (2026-12-04)
#   1d7f03d6...  ported to Lean's module system for Palomar: the only change is the file header
#                (`import Mathlib` -> `module`, `public import Mathlib`, `@[expose] public section`);
#                the definitions and `Thm48Claim` are byte-for-byte unchanged (git diff against 80d75823...)
STMT_SHAS="27b16a50df616de8ee2c3346253fe2038cb1e812a55636256891b1b880743f91
80d7582341b9d445f4e5182b3bd87f55f8e3f9b672e0bb96d54a8f5fbd41cc7b
1d7f03d68562a206fb0c6f9387552133db9ef3eb7000208fdba14c2a43c20ff3"
EV=$W/evidence; AUD=$W/audit; REPO=$W/union-closed-lean; L=$REPO/lean
mkdir -p "$EV" "$AUD"
export PATH=$HOME/.elan/bin:$PATH
# leantar decompresses thousands of files in parallel; the default soft limit (1024) gives EMFILE
ulimit -Sn 65536 2>/dev/null || ulimit -Sn "$(ulimit -Hn)"
START=$(date +%s)
stamp() { echo "[$(date '+%F %T')] [+$(( $(date +%s) - START ))s] $*" | tee -a "$EV/progress.log"; }
finish() { echo "$1" > "$EV/STATUS"; stamp "STATUS=$1"; kill "$MONPID" 2>/dev/null; exit "${2:-0}"; }
avail_gb() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
our_leans() {  # lean processes of this user whose working directory is inside our checkout
  local p
  for p in $(pgrep -u "$(id -u)" -x lean); do
    case "$(readlink /proc/$p/cwd 2>/dev/null)" in "$REPO"*) echo "$p";; esac
  done
}

# memory monitor + low-memory guard (kills only this run's lean processes, to protect other users)
(
  while :; do
    a=$(avail_gb); pids=$(our_leans); n=$(echo $pids | wc -w)
    rss=0; for p in $pids; do r=$(awk '/VmRSS/{print $2}' /proc/$p/status 2>/dev/null); rss=$((rss + ${r:-0})); done
    echo "$(date +%T) avail=${a}GB load=$(cut -d' ' -f1 /proc/loadavg) our_lean=$n our_rss=$((rss/1048576))GB" >> "$EV/mem.log"
    if [ "$a" -lt 8 ] && [ "$n" -gt 0 ]; then
      echo "$(date +%T) LOW MEMORY ($a GB): killing our lean processes" | tee -a "$EV/progress.log" >> "$EV/mem.log"
      touch "$EV/LOWMEM_ABORT"; kill $pids
    fi
    sleep 20
  done
) & MONPID=$!
rm -f "$EV/STATUS"

wait_mem() {  # wait until at least $1 GB available
  local need=$1 waited=0
  while [ "$(avail_gb)" -lt "$need" ]; do
    [ $waited -eq 0 ] && stamp "waiting for ${need} GB free (now $(avail_gb) GB)"
    sleep 30; waited=$((waited + 30))
  done
}

batch_build() {  # label jobs need_gb modules...
  local label=$1 jobs=$2 need=$3; shift 3
  local total=$# done_n=0 batch
  stamp "$label: $total modules, JOBS=$jobs"
  while [ $# -gt 0 ]; do
    batch=""
    for _ in $(seq 1 "$jobs"); do [ $# -gt 0 ] && { batch="$batch $1"; shift; }; done
    wait_mem "$need"
    if ! (cd "$L" && lake build $batch) >> "$EV/build_$label.log" 2>&1; then
      [ -f "$EV/LOWMEM_ABORT" ] && finish "FAIL_LOWMEM_$label" 2
      stamp "$label FAILED in batch:$batch"; finish "FAIL_$label" 1
    fi
    done_n=$(( done_n + $(echo $batch | wc -w) ))
    stamp "$label: $done_n / $total done"
  done
}

single_build() {  # label target...
  local label=$1; shift
  stamp "$label: lake build $*"
  if ! (cd "$L" && lake build "$@") >> "$EV/build_$label.log" 2>&1; then
    [ -f "$EV/LOWMEM_ABORT" ] && finish "FAIL_LOWMEM_$label" 2
    stamp "$label FAILED"; finish "FAIL_$label" 1
  fi
  stamp "$label: ok"
}

mods() { (cd "$L" && ls UCFormal/$1_*.lean | sort | sed 's|UCFormal/\(.*\)\.lean|UCFormal.\1|'); }

# ---------- A. prepare ----------
stamp "host $(hostname); nproc $(nproc); avail $(avail_gb) GB; disk $(df -h "$W" | awk 'NR==2{print $4}') free"
if [ ! -d "$REPO/.git" ]; then
  git clone -q "$REPO_URL" "$REPO" || finish FAIL_CLONE 1
fi
cd "$REPO" && git checkout -q --detach "$COMMIT" || finish FAIL_CHECKOUT 1
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || finish FAIL_COMMIT 1
sha256sum lean/UCFormal/Statements.lean lean/UCFormal/Thm48.lean lean/lean-toolchain lean/lake-manifest.json lean/lakefile.toml > "$EV/hashes_before.txt"
echo "$STMT_SHAS" | grep -qx "$(sha256sum lean/UCFormal/Statements.lean | cut -d' ' -f1)" || finish FAIL_STATEMENT_SHA 1
grep -q '^theorem thm48 : Thm48Claim :=' lean/UCFormal/Thm48.lean || finish FAIL_THM48_TYPE 1
git status --porcelain > "$EV/git_status_before.txt"
# keyword scan: code lines only (lines that are not inside comments are hard to isolate in bash, so we
# record every hit; expected: 'sorry' only in comments/docstrings, nothing else)
grep -nE '\bsorry\b|^\s*axiom\b|native_decide|implemented_by|@\[extern|\bunsafe\b|ofReduceBool|trustCompiler|skipKernelTC|run_cmd|run_elab|^import Lean' lean/UCFormal/*.lean > "$EV/keyword_scan.txt"
stamp "keyword scan: $(wc -l < "$EV/keyword_scan.txt") hits (review evidence/keyword_scan.txt)"
cd "$L"
{ elan --version; lean --version; lake --version; } > "$EV/versions.txt" 2>&1
stamp "versions: $(lean --version)"
stamp "lake exe cache get"
lake exe cache get > "$EV/cache_get.log" 2>&1 || finish FAIL_CACHE 1
stamp "cache ok; .lake $(du -sh .lake | cut -f1)"

# ---------- C1. light part ----------
batch_build dualc ${DUALC_JOBS:-16} 36 $(mods DualC)
single_build default            # default target UCFormal

# ---------- C2. F42Nonneg ----------
batch_build f42 ${F42_JOBS:-10} 40 $(mods F42Run)
single_build f42final UCFormal.F42Final

# ---------- C3. interior cells ----------
batch_build pc ${PC_JOBS:-6} 44 $(mods PcRun)
single_build pcfinal UCFormal.PcFinal

# ---------- C4. boundary cells ----------
batch_build pb ${PB_JOBS:-8} 40 $(mods PbRun)
single_build pball UCFormal.PbAll
single_build pbfinal UCFormal.PbFinal

# ---------- C5. final theorem ----------
single_build thm48 UCFormal.Thm48

# ---------- D. own axiom audit ----------
cat > "$AUD/AuditTerm.lean" <<'EOF'
import UCFormal.Thm48

/-- Restated from scratch, without UnionClosed / freq / Thm48Claim. -/
theorem indep_thm48 :
    ∀ (n : ℕ) (F : Finset (Finset (Fin n))),
      (∀ A ∈ F, ∀ B ∈ F, A ∪ B ∈ F) → 2 ≤ F.card →
      ∃ i : Fin n, (383180000 / 1000000000 : ℝ) ≤ ((F.filter (fun A => i ∈ A)).card : ℝ) / F.card :=
  UCFormal.thm48

example : (383180000 / 1000000000 : ℝ) = 0.38318 := by norm_num

#print axioms indep_thm48
#print axioms UCFormal.thm48
#print axioms UCFormal.thm48_of_arb
#print axioms UCFormal.thm48_of_pointwise
#print axioms UCFormal.FC.F42Nonneg_proof
#print axioms UCFormal.PCC.interior_all
#print axioms UCFormal.PCC.pointwise_of_interior
EOF
cat > "$AUD/AuditTactic.lean" <<'EOF'
import UCFormal.Thm48

theorem indep_thm48' :
    ∀ (n : ℕ) (F : Finset (Finset (Fin n))),
      (∀ A ∈ F, ∀ B ∈ F, A ∪ B ∈ F) → 2 ≤ F.card →
      ∃ i : Fin n, (0.38318 : ℝ) ≤ ((F.filter (fun A => i ∈ A)).card : ℝ) / F.card := by
  intro n F h1 h2
  obtain ⟨i, hi⟩ := UCFormal.thm48 n F h1 h2
  refine ⟨i, ?_⟩
  have e : (383180000 / 1000000000 : ℝ) = 0.38318 := by norm_num
  rw [← e]; exact hi

#print axioms indep_thm48'
EOF
STD='depends on axioms: \[propext, Classical.choice, Quot.sound\]'
stamp "audit: AuditTerm.lean"
(cd "$L" && lake env lean "$AUD/AuditTerm.lean") > "$EV/audit_term.out" 2>&1; rc1=$?
stamp "audit: AuditTactic.lean"
(cd "$L" && lake env lean "$AUD/AuditTactic.lean") > "$EV/audit_tactic.out" 2>&1; rc2=$?
cat "$EV/audit_term.out" "$EV/audit_tactic.out" | tee -a "$EV/progress.log"

ok_term=0; ok_tac=0
[ $rc1 -eq 0 ] && ! grep -q 'error' "$EV/audit_term.out" \
  && grep -q "'indep_thm48' $STD" "$EV/audit_term.out" \
  && grep -q "'UCFormal.thm48' $STD" "$EV/audit_term.out" && ok_term=1
[ $rc2 -eq 0 ] && ! grep -q 'error' "$EV/audit_tactic.out" \
  && grep -q "'indep_thm48'' $STD" "$EV/audit_tactic.out" && ok_tac=1
# any non-standard axiom anywhere in the audit output is a failure
if grep -E 'sorryAx|ofReduceBool|trustCompiler' "$EV/audit_term.out" "$EV/audit_tactic.out"; then finish FAIL_AXIOMS 1; fi
grep 'depends on axioms' "$EV/audit_term.out" "$EV/audit_tactic.out" | grep -v "$STD" && finish FAIL_NONSTANDARD_AXIOMS 1

# ---------- Palomar: Comparator (Challenge.lean against Solution.lean, see comparator.json) ----------
# Needs `landrun` and `lean4export` on PATH (Linux). Skipped, and recorded as such, when they are missing.
if command -v landrun >/dev/null 2>&1 && command -v lean4export >/dev/null 2>&1; then
  stamp "comparator"
  (cd "$L" && lake build Challenge Solution && lake comparator --config comparator.json) > "$EV/comparator.out" 2>&1 \
    || finish FAIL_COMPARATOR 1
  tail -3 "$EV/comparator.out" | tee -a "$EV/progress.log"
else
  stamp "comparator SKIPPED: landrun / lean4export not on PATH"
  echo "SKIPPED: landrun / lean4export not on PATH" > "$EV/comparator.out"
fi

# ---------- post checks ----------
cd "$REPO"
sha256sum lean/UCFormal/Statements.lean lean/UCFormal/Thm48.lean lean/lean-toolchain lean/lake-manifest.json lean/lakefile.toml > "$EV/hashes_after.txt"
diff -q "$EV/hashes_before.txt" "$EV/hashes_after.txt" >/dev/null || finish FAIL_FILES_CHANGED 1
git status --porcelain > "$EV/git_status_after.txt"
[ -s "$EV/git_status_after.txt" ] && { stamp "git status not clean"; finish FAIL_GIT_DIRTY 1; }
grep -l 'error:' "$EV"/build_*.log && finish FAIL_ERROR_IN_LOG 1

stamp "audit result: term-restatement=$ok_term tactic-restatement=$ok_tac"
if [ $ok_term -eq 1 ] || [ $ok_tac -eq 1 ]; then
  finish PASS 0
else
  finish FAIL_AUDIT 1
fi
