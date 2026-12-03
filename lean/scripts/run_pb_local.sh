#!/usr/bin/env bash
# kernel-check the boundary tasks (PbRun_*.lean), JOBS modules at a time, then PbTree / PbAll
cd "$(dirname "$0")/.."
JOBS=${JOBS:-2}
LOG=pb_build.log
start=$(date +%s)
stamp() { echo "[$(( $(date +%s) - start ))s] $*" | tee -a "$LOG"; }
set -- $(ls UCFormal/PbRun_*.lean | sort | sed 's|UCFormal/\(.*\)\.lean|UCFormal.\1|')
total=$#; done_n=0
while [ $# -gt 0 ]; do
  batch=""
  for _ in $(seq 1 "$JOBS"); do [ $# -gt 0 ] && { batch="$batch $1"; shift; }; done
  if ! lake build $batch >>"$LOG" 2>&1; then stamp "FAILED in batch:$batch"; exit 1; fi
  done_n=$(( done_n + $(echo $batch | wc -w) ))
  stamp "kernel checks: $done_n / $total files done"
done
lake build UCFormal.PbAll >>"$LOG" 2>&1 || { stamp "PbAll FAILED"; exit 1; }
stamp "DONE: all boundary kernel checks"
