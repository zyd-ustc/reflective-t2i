#!/usr/bin/env bash
# Unattended end-to-end 64-NPU BAGEL-7B-MoT Mode A v4.1 Pipeline:
#   Optional Pre-Stage (WAIT_FOR_SD35=1):
#     Wait for SD3.5 full pipeline to finish & all 64 NPUs idle, then sync verified
#     Mode A code from SYNC_FROM_DIR into REFLECTIVE_CODE (if provided).
#   Stage 0: 64-NPU offline BAGEL FLUX-VAE latent pre-encoding (1.2M pairs -> bf16 16x64x64)
#   Stage 1: 64-NPU 1-Epoch DDP training (5,000 steps, global_batch=256, [0.06, 0.16], GEN-MoT LoRA)
#   Stage 2: 64-NPU Full 3-Bench Suite (GenEval 553 + GenEval++ 280 + GenEval2 800, BagelSelfObserver) + 8B Audit + HW Cal (ef=1.0)
#   Stage 3: 64-NPU Low-Blur Operating Point Suite (ef=0.6, reusing deterministic A/B/R1 cache)
#   Stage 4: 64-NPU Causal Ablations (C_noLoRA_rew06, C_v4_noRewriteTail, E_shuffled_edit) + DINOv3/SSIM Preservation
#   Stage 5: 64-NPU Fair B_posthoc + B_R2_kb_r2 (BagelSelfObserver) + Independent Qwen3.8-27B Judge across ALL BAGEL arms
{
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
: "${VC_WORKER_HOSTS:?Set VC_WORKER_HOSTS to 4 comma-separated worker hostnames}"

CODE="${REFLECTIVE_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SYNC_FROM_DIR="${SYNC_FROM_DIR:-}"
WAIT_FOR_SD35="${WAIT_FOR_SD35:-0}"
SD35_DONE_MARKER="${SD35_DONE_MARKER:-/data/zyd_workspace/outputs/SD35_V41_ALL_DONE.json}"

U15_PY="${REFLECTIVE_PY:-/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python}"
SCORE_PY="${REFLECTIVE_SCORE_PY:-/data/zyd_workspace/bagel-LatentCoT/envs/qwen3vl-score/bin/python}"
ZIMAGE_CORE_SRC="${ZIMAGE_CORE_SRC:-/data/zyd_workspace/zimage-isochronic-correction/src}"
SD35_DEPS="${SD35_DEPS_PATH:-/data/zyd_workspace/bagel-LatentCoT/venvs/sd35-deps}"
PYPATH="${CODE}:${ZIMAGE_CORE_SRC}:${SD35_DEPS}"

CFG="${CODE}/configs/reflective_t2i/bagel.json"
MANIFEST_DIR="/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206/final_manifests"
PREENCODED_DIR="/data/zyd_workspace/isochronic_data_20261107/planA_clean1m_phase2_20261206/preencoded_bagel_512"

OUT_ROOT="/data/zyd_workspace/outputs"
TRAIN_OUT="${OUT_ROOT}/bagel_v41_modeA_win0616_20261207"
CKPT="${TRAIN_OUT}/step_005000/corrector_ema.pt"
BENCH_EF10="${OUT_ROOT}/bench_bagel_v41_modeA_cfg145ba_20261207"
BENCH_EF06="${OUT_ROOT}/bench_bagel_v41_modeA_cfg145ba_ef06_20261207"
ABL_OUT="${OUT_ROOT}/rebuttal_ablations_bagel_v41_modeA_20261207"
PART2_OUT="${OUT_ROOT}/rebuttal_part2_bagel_modeA_27b_20261207"
MODEL_27B="/data/ltj/modelscope/Qwen3.8-27B"
DONE_MARKER="${OUT_ROOT}/BAGEL_V41_MODEA_ALL_DONE.json"

IFS="," read -ra HOSTS <<< "$VC_WORKER_HOSTS"

wait_all_idle() {
  local timeout_s="${1:-300}"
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

echo "[$(date '+%F %T')] ============================================================"
echo "[$(date '+%F %T')] START UNATTENDED 64-NPU BAGEL-7B-MoT MODE A v4.1 FULL PIPELINE"
echo "[$(date '+%F %T')] ============================================================"

# ------------------------------------------------------------------
# Optional Pre-Stage: Wait for SD3.5 pipeline completion & sync code
# ------------------------------------------------------------------
if [ "$WAIT_FOR_SD35" = "1" ]; then
  echo "[$(date '+%F %T')] [Pre-Stage] Waiting for active SD3.5 pipeline (run_sd35_v41_full_pipeline64.sh) to finish..."
  tick=0
  while pgrep -f "[r]un_sd35_v41_full_pipeline64.sh" >/dev/null 2>&1; do
    if [ $(( tick % 10 )) -eq 0 ]; then
      echo "[$(date '+%F %T')] [Pre-Stage] SD3.5 pipeline still running (tick=${tick}, sleeping 60s)..."
    fi
    tick=$(( tick + 1 ))
    sleep 60
  done
  if [ -f "$SD35_DONE_MARKER" ]; then
    echo "[$(date '+%F %T')] [Pre-Stage] SD3.5 completion marker detected: ${SD35_DONE_MARKER}"
  else
    echo "[$(date '+%F %T')] [Pre-Stage] WARNING: SD3.5 runner exited without ${SD35_DONE_MARKER}; proceeding once all 64 NPUs are idle."
  fi
  wait_all_idle 900
fi

if [ -n "$SYNC_FROM_DIR" ] && [ "$(readlink -f "$SYNC_FROM_DIR")" != "$(readlink -f "$CODE")" ]; then
  echo "[$(date '+%F %T')] [Pre-Stage] Syncing verified Mode A code: ${SYNC_FROM_DIR} -> ${CODE}"
  tar -cf - \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='.pytest_cache' \
    --exclude='*.pyc' \
    -C "${SYNC_FROM_DIR}" . | tar -xf - -C "${CODE}"
  echo "[$(date '+%F %T')] [Pre-Stage] Running post-sync unit tests in ${CODE}..."
  PYTHONPATH="${PYPATH}" "$U15_PY" -m pytest -q "${CODE}/tests/test_reflective_t2i.py"
fi

if [ ! -f "$CFG" ]; then
  echo "ERROR: Missing BAGEL config after sync: ${CFG}" >&2
  exit 1
fi
if [ ! -f "/data/zyd_workspace/models/BAGEL-7B-MoT/ema.safetensors" ]; then
  echo "ERROR: Missing BAGEL weights: /data/zyd_workspace/models/BAGEL-7B-MoT/ema.safetensors" >&2
  exit 1
fi

# ------------------------------------------------------------------
# Stage 0: 64-NPU BAGEL FLUX-VAE Latent Pre-Encoding
# ------------------------------------------------------------------
if [ ! -f "${PREENCODED_DIR}/preencode_index.json" ]; then
  wait_all_idle
  echo "[$(date '+%F %T')] [Stage 0/5] Pre-encoding 1.2M BAGEL FLUX-VAE latents -> ${PREENCODED_DIR}"
  PYTHONPATH="${PYPATH}" "$U15_PY" -u "${CODE}/scripts/launch_preencode64.py" \
    --config "$CFG" \
    --manifest-dir "$MANIFEST_DIR" \
    --out-dir "$PREENCODED_DIR" \
    --split train --batch-size 16 --num-workers 4
  wait_all_idle
else
  echo "[$(date '+%F %T')] [Stage 0/5] Pre-encoded BAGEL latents already complete, skipping."
fi

# ------------------------------------------------------------------
# Stage 1: 64-NPU BAGEL Mode A v4.1 1-Epoch DDP Training (5,000 steps)
# ------------------------------------------------------------------
if [ ! -f "${TRAIN_OUT}/complete.json" ]; then
  wait_all_idle
  echo "[$(date '+%F %T')] [Stage 1/5] Launching 64-NPU BAGEL Mode A v4.1 1-Epoch DDP Training -> ${TRAIN_OUT}"
  RESUME_ARGS=()
  if [ -d "$TRAIN_OUT" ]; then
    LATEST_STEP="$(ls -1d "${TRAIN_OUT}"/step_* 2>/dev/null | sort | tail -n 1 || true)"
    if [ -n "$LATEST_STEP" ]; then
      echo "[$(date '+%F %T')] Resuming from existing checkpoint: ${LATEST_STEP}"
      RESUME_ARGS=(--resume "$LATEST_STEP")
    else
      rm -rf "$TRAIN_OUT"
    fi
  fi
  PYTHONPATH="${PYPATH}" "$U15_PY" -u "${CODE}/scripts/launch_reflective64.py" \
    --config "$CFG" \
    --output "$TRAIN_OUT" \
    --preencoded-dir "$PREENCODED_DIR" \
    ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
    --wait
  wait_all_idle
else
  echo "[$(date '+%F %T')] [Stage 1/5] BAGEL Mode A v4.1 training already complete, skipping."
fi

if [ ! -f "$CKPT" ]; then
  echo "ERROR: Expected trained checkpoint missing: ${CKPT}" >&2
  exit 1
fi

# ------------------------------------------------------------------
# Stage 2: 64-NPU Full 3-Bench Evaluation (ef = 1.0, BagelSelfObserver)
# ------------------------------------------------------------------
if [ ! -f "${BENCH_EF10}/BENCH_DONE" ]; then
  wait_all_idle
  echo "[$(date '+%F %T')] [Stage 2/5] Running Full 3-Bench Suite (ef=1.0, bagel_self) -> ${BENCH_EF10}"
  RUN_KEEP_BEST=1 bash "${CODE}/scripts/run_bench_reflective64.sh" \
    "$CFG" "$CKPT" "$BENCH_EF10"
  wait_all_idle
else
  echo "[$(date '+%F %T')] [Stage 2/5] Bench ef=1.0 already complete, skipping."
fi

# ------------------------------------------------------------------
# Stage 3: 64-NPU Low-Blur Operating-Point Evaluation (ef = 0.6)
# ------------------------------------------------------------------
if [ ! -f "${BENCH_EF06}/BENCH_DONE" ]; then
  wait_all_idle
  echo "[$(date '+%F %T')] [Stage 3/5] Running Low-Blur Suite (ef=0.6, bagel_self) -> ${BENCH_EF06}"
  RUN_KEEP_BEST=1 bash "${CODE}/scripts/run_bench_reflective64.sh" \
    "$CFG" "$CKPT" "$BENCH_EF06" "$BENCH_EF10" --edit-cfg-early-frac 0.6
  wait_all_idle
else
  echo "[$(date '+%F %T')] [Stage 3/5] Bench ef=0.6 already complete, skipping."
fi

# ------------------------------------------------------------------
# Stage 4: 64-NPU Causal Ablations + DINOv3/SSIM Preservation
# ------------------------------------------------------------------
if [ ! -f "${ABL_OUT}/ABL_DONE" ]; then
  wait_all_idle
  mkdir -p "${ABL_OUT}/logs"
  echo "[$(date '+%F %T')] [Stage 4/5] Running Causal Ablations (C_noLoRA_rew06, C_v4_noRewriteTail, E_shuffled_edit)..."
  run_all_64 "${ABL_OUT}/logs" "abl_gen" "$U15_PY" "${CODE}/scripts/run_rebuttal_ablations64.py" gen-ablations \
    --config "$CFG" --checkpoint "$CKPT" --reuse-baseline-dir "$BENCH_EF10" --out "$ABL_OUT" \
    --read-progress 0.24 --rewind-progress 0.06 --stop-progress 0.16 \
    --edit-cfg-scale 1.45 --edit-cfg-mode base_anchor --edit-cfg-early-frac 1.0
  wait_all_idle

  echo "[$(date '+%F %T')] [Stage 4/5] Scoring Causal Ablations with Qwen3-VL-8B..."
  run_all_64 "${ABL_OUT}/logs" "abl_score8b" "$SCORE_PY" "${CODE}/scripts/run_rebuttal_ablations64.py" score-8b \
    --reuse-baseline-dir "$BENCH_EF10" --out "$ABL_OUT"
  PYTHONPATH="${PYPATH}" "$U15_PY" -u "${CODE}/scripts/run_rebuttal_ablations64.py" merge-8b --out "$ABL_OUT"
  wait_all_idle

  echo "[$(date '+%F %T')] [Stage 4/5] Computing DINOv3 / SSIM / Layout16 Preservation vs A_native..."
  ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH="${PYPATH}" "$U15_PY" -u "${CODE}/scripts/run_rebuttal_ablations64.py" preserve \
    --reuse-baseline-dir "$BENCH_EF10" \
    --arm-spec "B_R1=${BENCH_EF10}:B_R1" \
    --arm-spec "B_R2=${BENCH_EF10}:B_R2" \
    --arm-spec "C_noLoRA_rew06=${ABL_OUT}:C_noLoRA_rew06" \
    --arm-spec "C_v4_noRewriteTail=${ABL_OUT}:C_v4_noRewriteTail" \
    --arm-spec "E_shuffled_edit=${ABL_OUT}:E_shuffled_edit" \
    --arm-spec "v41_C_R1=${BENCH_EF10}:C_R1" \
    --arm-spec "v41_C_R2=${BENCH_EF10}:C_R2" \
    --arm-spec "v41_C_R2_kb_r2=${BENCH_EF10}:C_R2_kb_r2" \
    --arm-spec "v41_ef06_C_R1=${BENCH_EF06}:C_R1" \
    --arm-spec "v41_ef06_C_R2=${BENCH_EF06}:C_R2" \
    --arm-spec "v41_ef06_C_R2_kb_r2=${BENCH_EF06}:C_R2_kb_r2" \
    --out "${ABL_OUT}/preservation_metrics.json" --device npu:0
  touch "${ABL_OUT}/ABL_DONE"
  wait_all_idle
else
  echo "[$(date '+%F %T')] [Stage 4/5] Causal ablations & preservation already complete, skipping."
fi

# ------------------------------------------------------------------
# Stage 5: Fair B_posthoc + B_R2_kb_r2 + Independent Qwen3.8-27B Judge
# ------------------------------------------------------------------
if [ ! -f "${PART2_OUT}/PART2_DONE" ]; then
  wait_all_idle
  mkdir -p "${PART2_OUT}/logs"
  OBS_BACKEND="$("$U15_PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('observer',{}).get('backend',''))" "$CFG" 2>/dev/null || echo "")"
  if [ "$OBS_BACKEND" = "bagel_self" ]; then
    REFLECT_PY="$U15_PY"
  else
    REFLECT_PY="$SCORE_PY"
  fi
  echo "[$(date '+%F %T')] [Stage 5/5] Part 5A: B_posthoc (clean A_native) + Fair B_R2_kb_r2 (observer=${OBS_BACKEND})..."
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

  echo "[$(date '+%F %T')] [Stage 5/5] Part 5B: 32-Worker Native-HF Qwen3.8-27B Independent Judge across 64 NPUs..."
  ARM_ARGS=(
    --arm-spec "B_R1=${BENCH_EF10}:B_R1"
    --arm-spec "B_R2=${BENCH_EF10}:B_R2"
    --arm-spec "B_R2_kb_r2=${PART2_OUT}:B_R2_kb_r2"
    --arm-spec "B_posthoc_R1=${PART2_OUT}:B_posthoc_R1"
    --arm-spec "B_posthoc_R2=${PART2_OUT}:B_posthoc_R2"
    --arm-spec "B_posthoc_kb_r2=${PART2_OUT}:B_posthoc_kb_r2"
    --arm-spec "C_noLoRA_rew06=${ABL_OUT}:C_noLoRA_rew06"
    --arm-spec "C_v4_noRewriteTail=${ABL_OUT}:C_v4_noRewriteTail"
    --arm-spec "E_shuffled_edit=${ABL_OUT}:E_shuffled_edit"
    --arm-spec "v41_C_R1=${BENCH_EF10}:C_R1"
    --arm-spec "v41_C_R2=${BENCH_EF10}:C_R2"
    --arm-spec "v41_C_R2_kb_r2=${BENCH_EF10}:C_R2_kb_r2"
    --arm-spec "v41_C_R2_kb_both=${BENCH_EF10}:C_R2_kb_both"
    --arm-spec "v41_ef06_C_R1=${BENCH_EF06}:C_R1"
    --arm-spec "v41_ef06_C_R2=${BENCH_EF06}:C_R2"
    --arm-spec "v41_ef06_C_R2_kb_r2=${BENCH_EF06}:C_R2_kb_r2"
    --arm-spec "v41_ef06_C_R2_kb_both=${BENCH_EF06}:C_R2_kb_both"
  )
  ARM_ARGS_Q="$(printf '%q ' "${ARM_ARGS[@]}")"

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

  npids=()
  for nidx in 0 1 2 3; do
    host="${HOSTS[$nidx]}"
    cmd="bash $(printf '%q' "${PART2_OUT}/run_node_27b.sh") ${nidx} $(printf '%q' "$PART2_OUT") $(printf '%q' "$MODEL_27B") $(printf '%q' "$CODE") $(printf '%q' "$BENCH_EF10") $(printf '%q' "$PYPATH") ${ARM_ARGS_Q}"
    if [ "$nidx" -eq 0 ]; then
      bash -c "$cmd" &
    else
      ssh -p 2222 -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@"$host" "$cmd" &
    fi
    npids+=($!)
  done
  ec=0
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
  echo "[$(date '+%F %T')] [Stage 5/5] Independent 27B judge suite already complete, skipping."
fi

cat > "$DONE_MARKER" <<EOF
{
  "completed_at": "$(date '+%F %T')",
  "config": "${CFG}",
  "preencoded_dir": "${PREENCODED_DIR}",
  "train_out": "${TRAIN_OUT}",
  "checkpoint": "${CKPT}",
  "bench_ef10": "${BENCH_EF10}/summary.md",
  "bench_ef06": "${BENCH_EF06}/summary.md",
  "ablations_8b": "${ABL_OUT}/ablations_8b_summary.json",
  "preservation": "${ABL_OUT}/preservation_metrics.json",
  "judge_27b": "${PART2_OUT}/summary_27b.md"
}
EOF
echo "[$(date '+%F %T')] ============================================================"
echo "[$(date '+%F %T')] BAGEL-7B-MoT MODE A v4.1 FULL PIPELINE COMPLETE! Marker: ${DONE_MARKER}"
echo "[$(date '+%F %T')] ============================================================"
exit 0
}
