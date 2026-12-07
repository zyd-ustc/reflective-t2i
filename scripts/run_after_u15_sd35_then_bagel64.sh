#!/usr/bin/env bash
# Safe, self-contained 64-NPU serial queue supervisor:
#   1. Wait for currently running SenseNova-U1.5 pipeline to finish & all 64 NPUs idle.
#   2. Resume SD3.5-Large v4.1 pipeline from Stage 2 Phase 5 (gen_r2) through Stage 5 (27B judge).
#   3. Run full BAGEL-7B-MoT Mode A v4.1 pipeline (Stage 0 pre-encode -> Stage 5 27B judge).
#
# Wrapped in `{ ...; exit ...; }` so bash parses the entire script into memory before
# executing line 1 (immune to later edits on disk).
{
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
: "${VC_WORKER_HOSTS:?Set VC_WORKER_HOSTS to 4 comma-separated worker hostnames}"

CODE="${REFLECTIVE_CODE:-/data/zyd_workspace/bagel-LatentCoT/code/bagel-loop-layer-NPU}"
OUT_ROOT="${OUT_ROOT:-/data/zyd_workspace/outputs}"
UPSTREAM_PID="${UPSTREAM_PID:-}"
STRICT_UPSTREAM_DONE="${STRICT_UPSTREAM_DONE:-0}"

U15_DONE_MARKER="${OUT_ROOT}/U15_V41_MODEA_ALL_DONE.json"
SD35_DONE_MARKER="${OUT_ROOT}/SD35_V41_ALL_DONE.json"
BAGEL_DONE_MARKER="${OUT_ROOT}/BAGEL_V41_MODEA_ALL_DONE.json"
STATUS_JSON="${OUT_ROOT}/SERIAL_QUEUE_U15_SD35_BAGEL_20261207.json"

SD35_LOG="${OUT_ROOT}/sd35_v41_pipeline_resume_20261207.log"
BAGEL_LOG="${OUT_ROOT}/bagel_v41_modeA_pipeline_resume_20261207.log"

IFS="," read -ra HOSTS <<< "$VC_WORKER_HOSTS"

wait_all_idle() {
  local timeout_s="${1:-900}"
  local deadline=$(( $(date +%s) + timeout_s ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    local ok=1
    for i in 0 1 2 3; do
      local h="${HOSTS[$i]}"
      local idle="0"
      if [ "$i" -eq 0 ]; then
        idle=$(npu-smi info | grep -c "No running processes found in NPU " || true)
      else
        idle=$(ssh -p 2222 -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@"$h" 'npu-smi info | grep -c "No running processes found in NPU "' 2>/dev/null || echo 0)
      fi
      if [ "$idle" != "8" ]; then
        ok=0
        echo "[$(date '+%F %T')] [Queue] Waiting for node${i} idle (${idle}/8)..."
        break
      fi
    done
    if [ "$ok" -eq 1 ]; then
      echo "[$(date '+%F %T')] [Queue] All 4 nodes 8/8 NPU packages idle."
      return 0
    fi
    sleep 15
  done
  echo "[$(date '+%F %T')] [Queue] ERROR: Timed out waiting for all 4 nodes to become idle." >&2
  return 1
}

is_u15_running() {
  if [ -n "$UPSTREAM_PID" ] && kill -0 "$UPSTREAM_PID" 2>/dev/null; then
    return 0
  fi
  if pgrep -f "[r]un_u15_v41_full_pipeline64.sh" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

write_status() {
  local phase="$1"
  local u15_done="$2"
  local sd35_rc="$3"
  local sd35_done="$4"
  local bagel_rc="$5"
  local bagel_done="$6"
  cat > "$STATUS_JSON" <<EOF
{
  "updated_at": "$(date '+%F %T')",
  "phase": "${phase}",
  "code": "${CODE}",
  "u15_done": ${u15_done},
  "sd35_rc": ${sd35_rc},
  "sd35_done": ${sd35_done},
  "sd35_log": "${SD35_LOG}",
  "bagel_rc": ${bagel_rc},
  "bagel_done": ${bagel_done},
  "bagel_log": "${BAGEL_LOG}"
}
EOF
}

echo "[$(date '+%F %T')] ============================================================"
echo "[$(date '+%F %T')] START SAFE SERIAL QUEUE: Wait(U1.5) -> SD3.5(resume) -> BAGEL"
echo "[$(date '+%F %T')] CODE=${CODE} UPSTREAM_PID=${UPSTREAM_PID:-auto}"
echo "[$(date '+%F %T')] ============================================================"
write_status "waiting_u15" "false" "null" "false" "null" "false"

# ------------------------------------------------------------------
# 1. Wait for active U1.5 pipeline to finish completely
# ------------------------------------------------------------------
tick=0
while is_u15_running; do
  if [ $(( tick % 10 )) -eq 0 ]; then
    echo "[$(date '+%F %T')] [Queue] U1.5 pipeline still running (tick=${tick}, sleeping 60s)..."
  fi
  tick=$(( tick + 1 ))
  sleep 60
done

u15_done="false"
if [ -f "$U15_DONE_MARKER" ]; then
  u15_done="true"
  echo "[$(date '+%F %T')] [Queue] U1.5 completion marker detected: ${U15_DONE_MARKER}"
else
  echo "[$(date '+%F %T')] [Queue] WARNING: U1.5 pipeline exited without ${U15_DONE_MARKER}!"
  if [ "$STRICT_UPSTREAM_DONE" = "1" ]; then
    write_status "aborted_u15_incomplete" "false" "null" "false" "null" "false"
    exit 1
  fi
fi

wait_all_idle 900
write_status "running_sd35" "$u15_done" "null" "false" "null" "false"

# ------------------------------------------------------------------
# 2. Resume SD3.5-Large v4.1 (Stage 0/1/2p1-4 auto-skip -> gen_r2..Stage 5)
# ------------------------------------------------------------------
echo "[$(date '+%F %T')] [Queue] Starting SD3.5 resume -> ${SD35_LOG}"
set +e
REFLECTIVE_CODE="$CODE" bash "${CODE}/scripts/run_sd35_v41_full_pipeline64.sh" > "$SD35_LOG" 2>&1
sd35_rc=$?
set -e

sd35_done="false"
if [ -f "$SD35_DONE_MARKER" ]; then
  sd35_done="true"
fi
echo "[$(date '+%F %T')] [Queue] SD3.5 finished: rc=${sd35_rc} done_marker=${sd35_done}"
write_status "sd35_finished" "$u15_done" "$sd35_rc" "$sd35_done" "null" "false"

if [ "$sd35_rc" -ne 0 ] && [ "$STRICT_UPSTREAM_DONE" = "1" ]; then
  echo "[$(date '+%F %T')] [Queue] STRICT_UPSTREAM_DONE=1 and SD3.5 failed (rc=${sd35_rc}); stopping before BAGEL." >&2
  exit "$sd35_rc"
fi

wait_all_idle 900
write_status "running_bagel" "$u15_done" "$sd35_rc" "$sd35_done" "null" "false"

# ------------------------------------------------------------------
# 3. Run full BAGEL-7B-MoT Mode A v4.1 (Stage 0 -> Stage 5)
# ------------------------------------------------------------------
echo "[$(date '+%F %T')] [Queue] Starting BAGEL Mode A full pipeline -> ${BAGEL_LOG}"
set +e
REFLECTIVE_CODE="$CODE" WAIT_FOR_SD35=0 SYNC_FROM_DIR="" bash "${CODE}/scripts/run_bagel_v41_full_pipeline64.sh" > "$BAGEL_LOG" 2>&1
bagel_rc=$?
set -e

bagel_done="false"
if [ -f "$BAGEL_DONE_MARKER" ]; then
  bagel_done="true"
fi
echo "[$(date '+%F %T')] [Queue] BAGEL finished: rc=${bagel_rc} done_marker=${bagel_done}"
write_status "all_finished" "$u15_done" "$sd35_rc" "$sd35_done" "$bagel_rc" "$bagel_done"

echo "[$(date '+%F %T')] ============================================================"
echo "[$(date '+%F %T')] SERIAL QUEUE FINISHED: u15_done=${u15_done} sd35_rc=${sd35_rc} bagel_rc=${bagel_rc}"
echo "[$(date '+%F %T')] Status JSON: ${STATUS_JSON}"
echo "[$(date '+%F %T')] ============================================================"

if [ "$sd35_rc" -ne 0 ] || [ "$bagel_rc" -ne 0 ]; then
  exit 1
fi
exit 0
}
