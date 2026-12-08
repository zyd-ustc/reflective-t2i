#!/usr/bin/env bash
# Unattended end-to-end 64-NPU MoT v4.2 (Switchable Text-KV Adapter + SNR-Matched Bridge Windows + Fixed Self-Observers) Queue:
#   Pre-Stage: Wait for active Qwen3-VL-8B control (`ctrl_qwen8b_20261208`) to finish & all 64 NPUs idle,
#              sync verified v4.2 code from SYNC_FROM_DIR into REFLECTIVE_CODE, and run pytest.
#   Phase 0 (Optional, RUN_BAGEL_NULL_SWEEP=1):
#              Zero-retrain 200-case BAGEL (`position + counting`) inference sweep
#              (`base_anchor 1.45` vs `null_cond 1.45 / 1.75 / 2.0`) on existing v4.1 step_005000 weights.
#   Phase 1:   BAGEL-7B-MoT v4.2 ([0.04, 0.20] + Text-KV r=64 + fixed BagelSelf + fixed _preview_nodes)
#              - Reuses existing preencoded_bagel_512 latents (skips Stage 0!)
#              - 5,000-step 64-NPU DDP train -> Bench ef=1.0 -> Bench ef=0.6 -> Ablations/Preservation -> Fair B + 27B Judge
#   Phase 2:   SenseNova-U1.5-8B-MoT v4.2 ([0.04, 0.24] + Text-KV r=64 + fixed U15Self + probed read_progress)
#              - Pixel-space manifest streaming (no VAE pre-encoding)
#              - 5,000-step 64-NPU DDP train -> Bench ef=1.0 -> Bench ef=0.6 -> Ablations/Preservation -> Fair B + 27B Judge
{
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
: "${VC_WORKER_HOSTS:?Set VC_WORKER_HOSTS to 4 comma-separated worker hostnames}"

CODE="${REFLECTIVE_CODE:-/data/zyd_workspace/bagel-LatentCoT/code/bagel-loop-layer-NPU}"
SYNC_FROM_DIR="${SYNC_FROM_DIR:-}"
WAIT_FOR_CTRL="${WAIT_FOR_CTRL:-1}"
RUN_BAGEL_NULL_SWEEP="${RUN_BAGEL_NULL_SWEEP:-1}"
RUN_BAGEL_V42="${RUN_BAGEL_V42:-1}"
RUN_U15_V42="${RUN_U15_V42:-1}"

U15_PY="${REFLECTIVE_PY:-/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python}"
SCORE_PY="${REFLECTIVE_SCORE_PY:-/data/zyd_workspace/bagel-LatentCoT/envs/qwen3vl-score/bin/python}"
ZIMAGE_CORE_SRC="${ZIMAGE_CORE_SRC:-/data/zyd_workspace/zimage-isochronic-correction/src}"
SD35_DEPS="${SD35_DEPS_PATH:-/data/zyd_workspace/bagel-LatentCoT/venvs/sd35-deps}"
PYPATH="${CODE}:${ZIMAGE_CORE_SRC}:${SD35_DEPS}"

OUT_ROOT="/data/zyd_workspace/outputs"
PREENCODED_BAGEL="/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206/preencoded_bagel_512"
MODEL_27B="/data/ltj/modelscope/Qwen3.8-27B"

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

run_all_64() {
  local log_dir="$1"; shift
  local phase="$1"; shift
  local pybin="$1"; shift
  mkdir -p "$log_dir"
  local npids=()
  for nidx in 0 1 2 3; do
    local host="${HOSTS[$nidx]}"
    local cmd_str="source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true; export PYTHONPATH=\"${PYPATH}:\${PYTHONPATH:-}\" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True; pids=(); for l in \$(seq 0 15); do rank=\$(( ${nidx} * 16 + l )); ASCEND_RT_VISIBLE_DEVICES=\$l $pybin $(printf '%q ' "$@") --rank \$rank --world 64 --device npu:0 > \"${log_dir}/${phase}_r\$(printf '%02d' \$rank).log\" 2>&1 & pids+=(\$!); done; ec=0; for p in \"\${pids[@]}\"; do wait \"\$p\" || ec=1; done; exit \$ec"
    if [ "$nidx" -eq 0 ]; then
      bash -c "$cmd_str" &
    else
      ssh -p 2222 -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@"$host" "$cmd_str" &
    fi
    npids+=($!)
  done
  local ec=0
  for p in "${npids[@]}"; do wait "$p" || ec=1; done
  if [ "$ec" -ne 0 ]; then
    echo "ERROR: Phase ${phase} failed! Check ${log_dir}/${phase}_r*.log" >&2
    exit 1
  fi
}

run_mot_model_v42() {
  local TAG="$1"          # e.g. bagel or u15
  local CFG="$2"
  local PREENC="$3"       # path or ""
  local TRAIN_OUT="$4"
  local BENCH_EF10="$5"
  local BENCH_EF06="$6"
  local ABL_OUT="$7"
  local PART2_OUT="$8"
  local DONE_MARKER="$9"
  local CKPT="${TRAIN_OUT}/step_005000/corrector_ema.pt"

  read -r P_READ P_REW P_STOP OBS_BACKEND <<< "$("$U15_PY" -c "
import json, sys
c = json.load(open(sys.argv[1]))
r = c['reflection']
print(r['read_progress'], r['rewind_progress'], r['stop_progress'], c.get('observer', {}).get('backend', ''))
" "$CFG")"
  local REFLECT_PY="$SCORE_PY"
  if [ "$OBS_BACKEND" = "bagel_self" ] || [ "$OBS_BACKEND" = "u15_self" ]; then
    REFLECT_PY="$U15_PY"
  fi

  echo "[$(date '+%F %T')] ============================================================"
  echo "[$(date '+%F %T')] START ${TAG^^} v4.2 PIPELINE (read=${P_READ}, win=[${P_REW}, ${P_STOP}], obs=${OBS_BACKEND})"
  echo "[$(date '+%F %T')] ============================================================"

  # Stage 1: 64-NPU DDP Training (5,000 steps)
  if [ ! -f "${TRAIN_OUT}/complete.json" ]; then
    wait_all_idle
    echo "[$(date '+%F %T')] [${TAG^^} Stage 1/5] 64-NPU DDP Training -> ${TRAIN_OUT}"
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
    echo "[$(date '+%F %T')] [${TAG^^} Stage 1/5] Training already complete, skipping."
  fi

  if [ ! -f "$CKPT" ]; then
    echo "ERROR: Expected trained checkpoint missing: ${CKPT}" >&2
    exit 1
  fi

  # Stage 2: Full 3-Bench Suite (ef=1.0)
  if [ ! -f "${BENCH_EF10}/BENCH_DONE" ]; then
    wait_all_idle
    echo "[$(date '+%F %T')] [${TAG^^} Stage 2/5] Full 3-Bench Suite (ef=1.0) -> ${BENCH_EF10}"
    RUN_KEEP_BEST=1 bash "${CODE}/scripts/run_bench_reflective64.sh" \
      "$CFG" "$CKPT" "$BENCH_EF10"
    wait_all_idle
  else
    echo "[$(date '+%F %T')] [${TAG^^} Stage 2/5] Bench ef=1.0 already complete, skipping."
  fi

  # Stage 3: Low-Blur Operating-Point Suite (ef=0.6)
  if [ ! -f "${BENCH_EF06}/BENCH_DONE" ]; then
    wait_all_idle
    echo "[$(date '+%F %T')] [${TAG^^} Stage 3/5] Low-Blur Suite (ef=0.6) -> ${BENCH_EF06}"
    RUN_KEEP_BEST=1 bash "${CODE}/scripts/run_bench_reflective64.sh" \
      "$CFG" "$CKPT" "$BENCH_EF06" "$BENCH_EF10" --edit-cfg-early-frac 0.6
    wait_all_idle
  else
    echo "[$(date '+%F %T')] [${TAG^^} Stage 3/5] Bench ef=0.6 already complete, skipping."
  fi

  # Stage 4: Causal Ablations + Preservation
  if [ ! -f "${ABL_OUT}/ABL_DONE" ]; then
    wait_all_idle
    mkdir -p "${ABL_OUT}/logs"
    echo "[$(date '+%F %T')] [${TAG^^} Stage 4/5] Causal Ablations (read=${P_READ}, rew=${P_REW}, stop=${P_STOP})..."
    run_all_64 "${ABL_OUT}/logs" "abl_gen" "$U15_PY" "${CODE}/scripts/run_rebuttal_ablations64.py" gen-ablations \
      --config "$CFG" --checkpoint "$CKPT" --reuse-baseline-dir "$BENCH_EF10" --out "$ABL_OUT" \
      --read-progress "$P_READ" --rewind-progress "$P_REW" --stop-progress "$P_STOP" \
      --edit-cfg-scale 1.45 --edit-cfg-mode base_anchor --edit-cfg-early-frac 1.0
    wait_all_idle

    echo "[$(date '+%F %T')] [${TAG^^} Stage 4/5] Scoring Causal Ablations with Qwen3-VL-8B..."
    run_all_64 "${ABL_OUT}/logs" "abl_score8b" "$SCORE_PY" "${CODE}/scripts/run_rebuttal_ablations64.py" score-8b \
      --reuse-baseline-dir "$BENCH_EF10" --out "$ABL_OUT"
    PYTHONPATH="${PYPATH}" "$U15_PY" -u "${CODE}/scripts/run_rebuttal_ablations64.py" merge-8b --out "$ABL_OUT"
    wait_all_idle

    echo "[$(date '+%F %T')] [${TAG^^} Stage 4/5] DINOv3 / SSIM / Layout16 Preservation vs A_native..."
    ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH="${PYPATH}" "$U15_PY" -u "${CODE}/scripts/run_rebuttal_ablations64.py" preserve \
      --reuse-baseline-dir "$BENCH_EF10" \
      --arm-spec "B_R1=${BENCH_EF10}:B_R1" \
      --arm-spec "B_R2=${BENCH_EF10}:B_R2" \
      --arm-spec "C_noLoRA_rew06=${ABL_OUT}:C_noLoRA_rew06" \
      --arm-spec "C_v4_noRewriteTail=${ABL_OUT}:C_v4_noRewriteTail" \
      --arm-spec "E_shuffled_edit=${ABL_OUT}:E_shuffled_edit" \
      --arm-spec "v42_C_R1=${BENCH_EF10}:C_R1" \
      --arm-spec "v42_C_R2=${BENCH_EF10}:C_R2" \
      --arm-spec "v42_C_R2_kb_r2=${BENCH_EF10}:C_R2_kb_r2" \
      --arm-spec "v42_ef06_C_R1=${BENCH_EF06}:C_R1" \
      --arm-spec "v42_ef06_C_R2=${BENCH_EF06}:C_R2" \
      --arm-spec "v42_ef06_C_R2_kb_r2=${BENCH_EF06}:C_R2_kb_r2" \
      --out "${ABL_OUT}/preservation_metrics.json" --device npu:0
    touch "${ABL_OUT}/ABL_DONE"
    wait_all_idle
  else
    echo "[$(date '+%F %T')] [${TAG^^} Stage 4/5] Ablations & preservation already complete, skipping."
  fi

  # Stage 5: Fair B_posthoc + B_R2_kb_r2 + Independent Qwen3.8-27B Judge
  if [ ! -f "${PART2_OUT}/PART2_DONE" ]; then
    wait_all_idle
    mkdir -p "${PART2_OUT}/logs"
    echo "[$(date '+%F %T')] [${TAG^^} Stage 5/5] Part 5A: B_posthoc + B_R2_kb_r2 (observer=${OBS_BACKEND})..."
    run_all_64 "${PART2_OUT}/logs" "bpost_ref1" "$REFLECT_PY" "${CODE}/scripts/run_rebuttal_part2_judge27b.py" b-posthoc-ref1 \
      --config "$CFG" --reuse-baseline-dir "$BENCH_EF10" --out "$PART2_OUT"
    run_all_64 "${PART2_OUT}/logs" "bpost_gen1" "$U15_PY" "${CODE}/scripts/run_rebuttal_part2_judge27b.py" b-posthoc-gen1 \
      --config "$CFG" --reuse-baseline-dir "$BENCH_EF10" --out "$PART2_OUT"
    run_all_64 "${PART2_OUT}/logs" "bpost_ref2" "$REFLECT_PY" "${CODE}/scripts/run_rebuttal_part2_judge27b.py" b-posthoc-ref2 \
      --config "$CFG" --reuse-baseline-dir "$BENCH_EF10" --out "$PART2_OUT"
    run_all_64 "${PART2_OUT}/logs" "bpost_gen2" "$U15_PY" "${CODE}/scripts/run_rebuttal_part2_judge27b.py" b-posthoc-gen2 \
      --config "$CFG" --reuse-baseline-dir "$BENCH_EF10" --out "$PART2_OUT"
    run_all_64 "${PART2_OUT}/logs" "b_kb" "$REFLECT_PY" "${CODE}/scripts/run_rebuttal_part2_judge27b.py" b-keep-best \
      --config "$CFG" --reuse-baseline-dir "$BENCH_EF10" --out "$PART2_OUT"
    wait_all_idle

    echo "[$(date '+%F %T')] [${TAG^^} Stage 5/5] Part 5B: 32-Worker Native-HF Qwen3.8-27B Judge across 64 NPUs..."
    local ARM_ARGS=(
      --arm-spec "B_R1=${BENCH_EF10}:B_R1"
      --arm-spec "B_R2=${BENCH_EF10}:B_R2"
      --arm-spec "B_R2_kb_r2=${PART2_OUT}:B_R2_kb_r2"
      --arm-spec "B_posthoc_R1=${PART2_OUT}:B_posthoc_R1"
      --arm-spec "B_posthoc_R2=${PART2_OUT}:B_posthoc_R2"
      --arm-spec "B_posthoc_kb_r2=${PART2_OUT}:B_posthoc_kb_r2"
      --arm-spec "C_noLoRA_rew06=${ABL_OUT}:C_noLoRA_rew06"
      --arm-spec "C_v4_noRewriteTail=${ABL_OUT}:C_v4_noRewriteTail"
      --arm-spec "E_shuffled_edit=${ABL_OUT}:E_shuffled_edit"
      --arm-spec "v42_C_R1=${BENCH_EF10}:C_R1"
      --arm-spec "v42_C_R2=${BENCH_EF10}:C_R2"
      --arm-spec "v42_C_R2_kb_r2=${BENCH_EF10}:C_R2_kb_r2"
      --arm-spec "v42_C_R2_kb_both=${BENCH_EF10}:C_R2_kb_both"
      --arm-spec "v42_ef06_C_R1=${BENCH_EF06}:C_R1"
      --arm-spec "v42_ef06_C_R2=${BENCH_EF06}:C_R2"
      --arm-spec "v42_ef06_C_R2_kb_r2=${BENCH_EF06}:C_R2_kb_r2"
      --arm-spec "v42_ef06_C_R2_kb_both=${BENCH_EF06}:C_R2_kb_both"
    )
    local ARM_ARGS_Q="$(printf '%q ' "${ARM_ARGS[@]}")"

    cat > "${PART2_OUT}/run_node_27b.sh" <<'NODE_EOF'
#!/usr/bin/env bash
set -eo pipefail
NIDX="$1"
PART2_OUT="$2"
MODEL_27B="$3"
CODE="$4"
BASE="$5"
PYPATH="$6"
shift 6
ARM_ARGS=("$@")

source /data/zyd_workspace/omni_serve/qwen21_runtime/env.sh
export PYTHONPATH="${PYPATH}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

pids=()
for slot in 0 1 2 3 4 5 6 7; do
  d0=$(( slot * 2 ))
  d1=$(( slot * 2 + 1 ))
  srank=$(( NIDX * 8 + slot ))
  ASCEND_RT_VISIBLE_DEVICES="${d0},${d1}" python -u "$CODE/scripts/run_rebuttal_part2_judge27b.py" score-27b-hf \
    --reuse-baseline-dir "$BASE" \
    --out "$PART2_OUT" \
    --model-path "$MODEL_27B" \
    --rank "$srank" --world 32 --batch-size 6 \
    "${ARM_ARGS[@]}" \
    > "$PART2_OUT/logs/score27b_s$(printf '%02d' "$srank").log" 2>&1 &
  pids+=($!)
  sleep 2
done

ec=0
for p in "${pids[@]}"; do wait "$p" || ec=1; done
exit "$ec"
NODE_EOF
    chmod +x "${PART2_OUT}/run_node_27b.sh"

    local npids=()
    for nidx in 0 1 2 3; do
      local host="${HOSTS[$nidx]}"
      local cmd="bash $(printf '%q' "${PART2_OUT}/run_node_27b.sh") ${nidx} $(printf '%q' "$PART2_OUT") $(printf '%q' "$MODEL_27B") $(printf '%q' "$CODE") $(printf '%q' "$BENCH_EF10") $(printf '%q' "$PYPATH") ${ARM_ARGS_Q}"
      if [ "$nidx" -eq 0 ]; then
        bash -c "$cmd" &
      else
        ssh -p 2222 -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@"$host" "$cmd" &
      fi
      npids+=($!)
    done
    local ec=0
    for p in "${npids[@]}"; do wait "$p" || ec=1; done
    if [ "$ec" -ne 0 ]; then
      echo "ERROR: Qwen3.8-27B 64-NPU scoring failed! Check ${PART2_OUT}/logs/" >&2
      exit 1
    fi

    PYTHONPATH="${PYPATH}" "$U15_PY" -u "${CODE}/scripts/run_rebuttal_part2_judge27b.py" merge-27b \
      --out "$PART2_OUT" --vlm-model "Qwen3.8-27B"
    touch "${PART2_OUT}/PART2_DONE"
    wait_all_idle
  else
    echo "[$(date '+%F %T')] [${TAG^^} Stage 5/5] Independent 27B judge already complete, skipping."
  fi

  cat > "$DONE_MARKER" <<EOF
{
  "completed_at": "$(date '+%F %T')",
  "config": "${CFG}",
  "train_out": "${TRAIN_OUT}",
  "checkpoint": "${CKPT}",
  "bench_ef10": "${BENCH_EF10}/summary.md",
  "bench_ef06": "${BENCH_EF06}/summary.md",
  "ablations_8b": "${ABL_OUT}/ablations_8b_summary.json",
  "preservation": "${ABL_OUT}/preservation_metrics.json",
  "judge_27b": "${PART2_OUT}/summary_27b.md"
}
EOF
  echo "[$(date '+%F %T')] ${TAG^^} v4.2 PIPELINE COMPLETE! Marker: ${DONE_MARKER}"
}

echo "[$(date '+%F %T')] ============================================================"
echo "[$(date '+%F %T')] START UNATTENDED 64-NPU MoT v4.2 RETRAIN + EVAL QUEUE"
echo "[$(date '+%F %T')] ============================================================"

# ------------------------------------------------------------------
# Pre-Stage: Wait for active Qwen8B control & sync v4.2 code
# ------------------------------------------------------------------
if [ "$WAIT_FOR_CTRL" = "1" ]; then
  echo "[$(date '+%F %T')] [Pre-Stage] Waiting for active ctrl_qwen8b_20261208 to finish..."
  tick=0
  while pgrep -f "[c]trl_qwen8b_20261208" >/dev/null 2>&1; do
    if [ $(( tick % 5 )) -eq 0 ]; then
      echo "[$(date '+%F %T')] [Pre-Stage] ctrl_qwen8b still running (tick=${tick}, sleeping 30s)..."
    fi
    tick=$(( tick + 1 ))
    sleep 30
  done
  wait_all_idle 900
fi

if [ -n "$SYNC_FROM_DIR" ] && [ "$(readlink -f "$SYNC_FROM_DIR")" != "$(readlink -f "$CODE")" ]; then
  echo "[$(date '+%F %T')] [Pre-Stage] Syncing verified v4.2 code: ${SYNC_FROM_DIR} -> ${CODE}"
  tar -cf - \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='.pytest_cache' \
    --exclude='*.pyc' \
    -C "${SYNC_FROM_DIR}" qwen_latent_cot configs scripts tests pyproject.toml requirements.txt \
  | tar -xf - -C "${CODE}"
  echo "[$(date '+%F %T')] [Pre-Stage] Running post-sync pytest in ${CODE}..."
  ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH="${PYPATH}" "$U15_PY" -m pytest -q "${CODE}/tests/test_reflective_t2i.py"
fi

# ------------------------------------------------------------------
# Phase 0: Zero-Retrain 200-Case BAGEL null_cond / scale Sweep
# ------------------------------------------------------------------
if [ "$RUN_BAGEL_NULL_SWEEP" = "1" ]; then
  SWEEP_OUT="${OUT_ROOT}/probe_bagel_null_cond200_20261208"
  BAGEL_V41_CKPT="${OUT_ROOT}/bagel_v41_modeA_win0616_20261207/step_005000/corrector_ema.pt"
  BAGEL_CTRL_BASE="${OUT_ROOT}/bench_bagel_v41_qwen8b_ctrl_ef10_20261208"
  if [ ! -f "${SWEEP_OUT}/SWEEP_DONE" ] && [ -f "$BAGEL_V41_CKPT" ] && [ -f "${BAGEL_CTRL_BASE}/cases.json" ]; then
    wait_all_idle
    echo "[$(date '+%F %T')] [Phase 0] Running Zero-Retrain 200-Case BAGEL null_cond/scale Sweep -> ${SWEEP_OUT}"
    PYTHONPATH="${PYPATH}" "$U15_PY" -u "${CODE}/scripts/probe_bagel_null_cond200.py" init \
      --base-dir "$BAGEL_CTRL_BASE" --out "$SWEEP_OUT" --num-cases 200
    run_all_64 "${SWEEP_OUT}/logs" "sweep_gen" "$U15_PY" "${CODE}/scripts/probe_bagel_null_cond200.py" gen \
      --config "${CODE}/configs/reflective_t2i/bagel.json" \
      --checkpoint "$BAGEL_V41_CKPT" \
      --base-dir "$BAGEL_CTRL_BASE" \
      --out "$SWEEP_OUT" \
      --no-text-kv-adapter --rewind-progress 0.06 --stop-progress 0.16
    wait_all_idle
    run_all_64 "${SWEEP_OUT}/logs" "sweep_score" "$SCORE_PY" "${CODE}/scripts/probe_bagel_null_cond200.py" score \
      --out "$SWEEP_OUT"
    PYTHONPATH="${PYPATH}" "$U15_PY" -u "${CODE}/scripts/probe_bagel_null_cond200.py" merge \
      --out "$SWEEP_OUT"
    touch "${SWEEP_OUT}/SWEEP_DONE"
    wait_all_idle
  else
    echo "[$(date '+%F %T')] [Phase 0] BAGEL 200-case null_cond sweep already done or prerequisites absent, skipping."
  fi
fi

# ------------------------------------------------------------------
# Phase 1: BAGEL-7B-MoT v4.2 ([0.04, 0.20] + Text-KV r=64)
# ------------------------------------------------------------------
if [ "$RUN_BAGEL_V42" = "1" ]; then
  run_mot_model_v42 \
    "bagel" \
    "${CODE}/configs/reflective_t2i/bagel.json" \
    "$PREENCODED_BAGEL" \
    "${OUT_ROOT}/bagel_v42_kv_win0420_20261208" \
    "${OUT_ROOT}/bench_bagel_v42_kv_cfg145ba_20261208" \
    "${OUT_ROOT}/bench_bagel_v42_kv_cfg145ba_ef06_20261208" \
    "${OUT_ROOT}/rebuttal_ablations_bagel_v42_kv_20261208" \
    "${OUT_ROOT}/rebuttal_part2_bagel_v42_kv_27b_20261208" \
    "${OUT_ROOT}/BAGEL_V42_KV_ALL_DONE.json"
fi

# ------------------------------------------------------------------
# Phase 2: SenseNova-U1.5-8B-MoT v4.2 ([0.04, 0.24] + Text-KV r=64)
# ------------------------------------------------------------------
if [ "$RUN_U15_V42" = "1" ]; then
  run_mot_model_v42 \
    "u15" \
    "${CODE}/configs/reflective_t2i/sensenova_u15.json" \
    "" \
    "${OUT_ROOT}/u15_v42_kv_win0424_20261208" \
    "${OUT_ROOT}/bench_u15_v42_kv_cfg145ba_20261208" \
    "${OUT_ROOT}/bench_u15_v42_kv_cfg145ba_ef06_20261208" \
    "${OUT_ROOT}/rebuttal_ablations_u15_v42_kv_20261208" \
    "${OUT_ROOT}/rebuttal_part2_u15_v42_kv_27b_20261208" \
    "${OUT_ROOT}/U15_V42_KV_ALL_DONE.json"
fi

echo "[$(date '+%F %T')] ============================================================"
echo "[$(date '+%F %T')] ALL MoT v4.2 QUEUE TASKS COMPLETE!"
echo "[$(date '+%F %T')] ============================================================"
exit 0
}
