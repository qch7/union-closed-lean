#!/usr/bin/env bash
# Kernel-check Lemma L1.4 (F42Nonneg) and assemble Theorem 48 on a Linux server.
#
#   tar xzf f42_lean_project.tgz && cd lean && JOBS=8 scripts/run_f42_server.sh
#
# * The heavy part is 5673 `decide +kernel` theorems in UCFormal/F42Run_*.lean (77 files, ~190k box
#   evaluations, ~4 CPU-hours total, ~3 min per file).  Each Lean process peaks at ~3.5 GB, so JOBS
#   defaults to min(cores, RAM_GB / 4).  Files are built in batches of JOBS modules so that memory
#   stays bounded (Lake itself has no job limit).
# * Re-running is safe: finished modules are not rebuilt.
# * Needs: elan (https://elan.lean-lang.org), git, network for the Mathlib cache.
set -uo pipefail
cd "$(dirname "$0")/.."
command -v lake >/dev/null || { echo "lake not found: install elan first"; exit 1; }

if [ -z "${JOBS:-}" ]; then
  mem=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
  cores=$(nproc)
  JOBS=$(( mem / 4 )); [ "$JOBS" -gt "$cores" ] && JOBS=$cores; [ "$JOBS" -lt 1 ] && JOBS=1
fi
LOG=f42_server_build.log
echo "JOBS=$JOBS  (log: $LOG)" | tee -a "$LOG"
start=$(date +%s)
stamp() { echo "[$(( $(date +%s) - start ))s] $*" | tee -a "$LOG"; }

stamp "fetching Mathlib cache"
lake exe cache get >>"$LOG" 2>&1 || { stamp "cache get FAILED"; exit 1; }

stamp "building soundness files (Mathlib-based, light)"
lake build UCFormal.F42Comp UCFormal.F42Sound3 UCFormal.DualFinal >>"$LOG" 2>&1 \
  || { stamp "soundness build FAILED (see $LOG)"; exit 1; }

set -- $(ls UCFormal/F42Run_*.lean | sort | sed 's|UCFormal/\(.*\)\.lean|UCFormal.\1|')
total=$#; done_n=0
while [ $# -gt 0 ]; do
  batch=""
  for _ in $(seq 1 "$JOBS"); do [ $# -gt 0 ] && { batch="$batch $1"; shift; }; done
  if ! lake build $batch >>"$LOG" 2>&1; then
    stamp "kernel check FAILED in batch:$batch (see $LOG)"; exit 1
  fi
  done_n=$(( done_n + $(echo $batch | wc -w) ))
  stamp "kernel checks: $done_n / $total files done"
done

stamp "assembling (F42Tree, F42Final)"
lake build UCFormal.F42Final >>"$LOG" 2>&1 || { stamp "assembly FAILED (see $LOG)"; exit 1; }

cat > /tmp/f42_axioms.lean <<'EOF'
import UCFormal.F42Final
#print axioms UCFormal.FC.F42Nonneg_proof
#print axioms UCFormal.thm48_of_pointwise
EOF
stamp "axiom audit (expected: propext, Classical.choice, Quot.sound)"
lake env lean /tmp/f42_axioms.lean 2>&1 | tee -a "$LOG" | tee /tmp/f42_axioms.out
if grep -q "sorryAx" /tmp/f42_axioms.out || ! grep -q "F42Nonneg_proof' depends on axioms: \[propext, Classical.choice, Quot.sound\]" /tmp/f42_axioms.out; then
  stamp "AXIOM AUDIT FAILED"; exit 1
fi
stamp "DONE: F42Nonneg is kernel-checked"
