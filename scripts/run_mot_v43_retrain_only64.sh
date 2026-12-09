#!/usr/bin/env bash
# Unattended 64-NPU MoT v4.3 Final Retrain Queue (Training-Only — ready for unified 4-model mmdet 1/2/3/4-round eval):
#   Phase 0: Wait for all 4 nodes / 64 NPUs idle, verify code & run pytest.
#   Phase 1: BAGEL-7B-MoT v4.3 ([0.04, 0.16], 12-step bridge + 31-step frozen tail, no_tail4,
#            GEN-LoRA r=96/a=32 + Switchable Text-KV r=64/a=16, rollout=0.30/4-step, dropout=0.15,
#            1.5 Epoch = 7,500 steps, lr=1e-4 -> 1e-5, reuses cached preencoded_bagel_512).
#   Phase 2: SenseNova-U1.5-8B-MoT v4.3 ([0.04, 0.16], 12-step bridge + 32-step frozen tail, no_tail4,
#            GEN-LoRA r=96/a=24 + Switchable Text-KV r=32/a=8, rollout=0.30/4-step, dropout=0.15,
#            1.5 Epoch = 7,500 steps, lr=1e-4 -> 1e-5, pixel-space streaming).
{
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
: "${VC_WORKER_HOSTS:?Set VC_WORKER_HOSTS to 4 comma-separated worker hostnames}"

CODE="${REFLECTIVE_CODE:-/data/zyd_workspace/bagel-LatentCoT/code/bagel-loop-layer-NPU}"
RUN_BAGEL_V43="${RUN_BAGEL_V43:-1}"
RUN_U15_V43="${RUN_U15_V43:-1}"

U15_PY="${REFLECTIVE_PY:-/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python}"
ZIMAGE_CORE_SRC="${ZIMAGE_CORE_SRC:-/data/zyd_workspace/zimage-isochronic-correction/src}"
SD35_DEPS="${SD35_DEPS_PATH:-/data/zyd_workspace/bagel-LatentCoT/venvs/sd35-deps}"
PYPATH="${CODE}:${ZIMAGE_CORE_SRC}:${SD35_DEPS}"

OUT_ROOT="/data/zyd_workspace/outputs"
PREENCODED_BAGEL="/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206/preencoded_bagel_512"

IFS="," read -ra HOSTS <<< "$VC_WORKER_HOSTS"

wait_all_idle() {
  local timeout_s="${1:-600}"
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
        echo "[$(date '+%F %T')] Waiting for node${i} idle (${idle}/8)..."
        break
      fi
    done
    if [ "$ok" -eq 1 ]; then
      echo "[$(date '+%F %T')] All 4 nodes 8/8 NPU packages idle."
      return 0
    fi
    sleep 15
  done
  echo "ERROR: Timed out waiting for all 4 nodes to become idle." >&2
  exit 1
}

train_one_v43() {
  local TAG="$1"
  local CFG="$2"
  local PREENC="$3"
  local TRAIN_OUT="$4"
  local DONE_MARKER="$5"

  read -r MAX_STEPS P_REW P_STOP SCOPE RANK ALPHA KV_R KV_A <<< "$("$U15_PY" -c "
import json, sys
c = json.load(open(sys.argv[1]))
r, cr, t = c['reflection'], c['corrector'], c['training']
print(t['max_steps'], r['rewind_progress'], r['stop_progress'], cr['layer_scope'], cr['rank'], cr['alpha'], cr.get('text_kv_rank', 0), cr.get('text_kv_alpha', 0))
" "$CFG")"
  local STEP_DIR
  STEP_DIR=$(printf "step_%06d" "$MAX_STEPS")
  local CKPT="${TRAIN_OUT}/${STEP_DIR}/corrector_ema.pt"

  echo "[$(date '+%F %T')] ============================================================"
  echo "[$(date '+%F %T')] START ${TAG^^} v4.3 TRAIN (steps=${MAX_STEPS}, win=[${P_REW}, ${P_STOP}], scope=${SCOPE}, lora=r${RANK}/a${ALPHA}, kv=r${KV_R}/a${KV_A})"
  echo "[$(date '+%F %T')] ============================================================"

  if [ ! -f "${TRAIN_OUT}/complete.json" ]; then
    wait_all_idle
    local RESUME_ARGS=()
    if [ -d "$TRAIN_OUT" ]; then
      local LATEST_STEP="$(ls -1d "${TRAIN_OUT}"/step_* 2>/dev/null | sort | tail -n 1 || true)"
      if [ -n "$LATEST_STEP" ]; then
        echo "[$(date '+%F %T')] Resuming from existing checkpoint: ${LATEST_STEP}"
        RESUME_ARGS=(--resume "$LATEST_STEP")
      else
        rm -rf "$TRAIN_OUT"
      fi
    fi
    local PRE_ARGS=()
    if [ -n "$PREENC" ]; then
      PRE_ARGS=(--preencoded-dir "$PREENC")
    fi
    PYTHONPATH="${PYPATH}" "$U15_PY" -u "${CODE}/scripts/launch_reflective64.py" \
      --config "$CFG" \
      --output "$TRAIN_OUT" \
      ${PRE_ARGS[@]+"${PRE_ARGS[@]}"} \
      ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
      --wait
    wait_all_idle
  else
    echo "[$(date '+%F %T')] [${TAG^^} v4.3] Training already complete, skipping."
  fi

  if [ ! -f "$CKPT" ]; then
    echo "ERROR: Expected trained checkpoint missing: ${CKPT}" >&2
    exit 1
  fi

  "$U15_PY" -c "
import json, pathlib, time
payload = {
    'tag': '${TAG}_v43',
    'completed_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    'config': '${CFG}',
    'train_out': '${TRAIN_OUT}',
    'checkpoint_final': '${CKPT}',
    'checkpoint_1ep': '${TRAIN_OUT}/step_005000/corrector_ema.pt',
    'max_steps': int('${MAX_STEPS}'),
}
pathlib.Path('${DONE_MARKER}').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
print(json.dumps(payload, indent=2))
"
  echo "[$(date '+%F %T')] DONE ${TAG^^} v4.3 TRAINING -> ${CKPT}"
}

echo "[$(date '+%F %T')] ============================================================"
echo "[$(date '+%F %T')] MoT v4.3 FINAL RETRAIN QUEUE (64-NPU Training Only)"
echo "[$(date '+%F %T')] ============================================================"

wait_all_idle 600

echo "[$(date '+%F %T')] [Pre-Flight] Running unit tests on ${CODE}..."
PYTHONPATH="${PYPATH}" "$U15_PY" -m pytest -q "${CODE}/tests/test_reflective_t2i.py"

if [ "$RUN_BAGEL_V43" = "1" ]; then
  if [ ! -d "$PREENCODED_BAGEL" ]; then
    echo "ERROR: Missing cached BAGEL preencoded latents: ${PREENCODED_BAGEL}" >&2
    exit 1
  fi
  train_one_v43 \
    "bagel" \
    "${CODE}/configs/reflective_t2i/bagel.json" \
    "$PREENCODED_BAGEL" \
    "${OUT_ROOT}/bagel_v43_kv_win0416_notail4_20261209" \
    "${OUT_ROOT}/BAGEL_V43_TRAIN_DONE.json"
fi

if [ "$RUN_U15_V43" = "1" ]; then
  train_one_v43 \
    "u15" \
    "${CODE}/configs/reflective_t2i/sensenova_u15.json" \
    "" \
    "${OUT_ROOT}/u15_v43_kv_win0416_notail4_20261209" \
    "${OUT_ROOT}/U15_V43_TRAIN_DONE.json"
fi

echo "[$(date '+%F %T')] ALL MoT v4.3 RETRAINING JOBS COMPLETE!"
exit 0
}
