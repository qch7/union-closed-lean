#!/usr/bin/env bash
# Full kernel check of Theorem 48 on a Linux server:
#   F42Nonneg (run_f42_server.sh) -> interior PointwiseCerts (run_pc_server.sh)
#   -> boundary PointwiseCerts (run_pb_local.sh) -> UCFormal.Thm48 + axiom audit.
#
#   tar xzf lean_server_project.tgz && cd lean && scripts/run_thm48_server.sh
#
# Each stage is re-runnable (finished modules are not rebuilt).  JOBS may be set to override the
# per-stage defaults (F42: RAM_GB/4, PC: RAM_GB/8; boundary: RAM_GB/8).
set -uo pipefail
cd "$(dirname "$0")/.."
chmod +x scripts/*.sh
LOG=thm48_server_build.log
start=$(date +%s)
stamp() { echo "[$(( $(date +%s) - start ))s] $*" | tee -a "$LOG"; }

stamp "stage 1/4: F42Nonneg"
scripts/run_f42_server.sh || { stamp "F42 stage FAILED"; exit 1; }
stamp "stage 2/4: interior pointwise inequalities"
scripts/run_pc_server.sh || { stamp "PC stage FAILED"; exit 1; }

stamp "stage 3/4: boundary pointwise inequalities"
if [ -z "${JOBS:-}" ]; then
  mem=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
  cores=$(nproc)
  PBJ=$(( mem / 8 )); [ "$PBJ" -gt "$cores" ] && PBJ=$cores; [ "$PBJ" -lt 1 ] && PBJ=1
else
  PBJ=$JOBS
fi
JOBS=$PBJ scripts/run_pb_local.sh || { stamp "boundary stage FAILED"; exit 1; }
lake build UCFormal.PbFinal >>"$LOG" 2>&1 || { stamp "PbFinal FAILED (see $LOG)"; exit 1; }

stamp "stage 4/4: Theorem 48"
lake build UCFormal.Thm48 2>&1 | tee -a "$LOG" | tee /tmp/thm48.out
if grep -q "sorryAx" /tmp/thm48.out || ! grep -q "thm48' depends on axioms: \[propext, Classical.choice, Quot.sound\]" /tmp/thm48.out; then
  stamp "THM48 BUILD OR AXIOM AUDIT FAILED (see $LOG)"; exit 1
fi
stamp "DONE: UCFormal.thm48 is kernel-checked (axioms: propext, Classical.choice, Quot.sound)"
