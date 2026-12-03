#!/usr/bin/env bash
# Kernel-check the interior pointwise inequalities (cells 1..42 of PointwiseCerts) on a Linux server.
#
#   tar xzf <project>.tgz && cd lean && JOBS=8 scripts/run_pc_server.sh
#
# * The heavy part is the `decide +kernel` theorems in UCFormal/PcRun_*.lean (written by
#   pc_proto/gen_pc_tasks.py): <= 50 box evaluations per theorem, ~200 per file (95 files), ~14k in
#   total, ~0.55 s per box, ~2.2 CPU-hours in total, ~2 min per file.
# * Memory (measured on Windows): importing Mathlib alone ~3 GB working set; a run file peaks at ~7 GB,
#   almost independent of the file size (the per-theorem cap is what matters).  JOBS therefore defaults
#   to min(cores, RAM_GB / 8).  Files are built in batches of JOBS modules so memory stays bounded.
# * Re-running is safe: finished modules are not rebuilt.
# * Needs: elan (https://elan.lean-lang.org), git, network for the Mathlib cache.
set -uo pipefail
cd "$(dirname "$0")/.."
command -v lake >/dev/null || { echo "lake not found: install elan first"; exit 1; }

if [ -z "${JOBS:-}" ]; then
  mem=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
  cores=$(nproc)
  JOBS=$(( mem / 8 )); [ "$JOBS" -gt "$cores" ] && JOBS=$cores; [ "$JOBS" -lt 1 ] && JOBS=1
fi
LOG=pc_server_build.log
echo "JOBS=$JOBS  (log: $LOG)" | tee -a "$LOG"
start=$(date +%s)
stamp() { echo "[$(( $(date +%s) - start ))s] $*" | tee -a "$LOG"; }

if grep -q "sorry" UCFormal/PcRun_000.lean; then
  stamp "PcRun files are DRY stubs (sorry): regenerate with gen_pc_tasks.py without PC_DRY"; exit 1
fi

stamp "fetching Mathlib cache"
lake exe cache get >>"$LOG" 2>&1 || { stamp "cache get FAILED"; exit 1; }

stamp "building soundness files (Mathlib-based, light)"
lake build UCFormal.PcSplit >>"$LOG" 2>&1 || { stamp "soundness build FAILED (see $LOG)"; exit 1; }

set -- $(ls UCFormal/PcRun_*.lean | sort | sed 's|UCFormal/\(.*\)\.lean|UCFormal.\1|')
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

stamp "assembling (PcTree, PcFinal)"
lake build UCFormal.PcFinal >>"$LOG" 2>&1 || { stamp "assembly FAILED (see $LOG)"; exit 1; }

cat > /tmp/pc_axioms.lean <<'EOF'
import UCFormal.PcFinal
#print axioms UCFormal.PCC.interior_all
EOF
stamp "axiom audit (expected: propext, Classical.choice, Quot.sound)"
lake env lean /tmp/pc_axioms.lean 2>&1 | tee -a "$LOG" | tee /tmp/pc_axioms.out
if grep -q "sorryAx" /tmp/pc_axioms.out || ! grep -q "interior_all' depends on axioms: \[propext, Classical.choice, Quot.sound\]" /tmp/pc_axioms.out; then
  stamp "AXIOM AUDIT FAILED"; exit 1
fi
stamp "DONE: the interior pointwise inequalities are kernel-checked"
