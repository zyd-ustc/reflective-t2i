#!/usr/bin/env bash
set -eo pipefail

: "${VC_WORKER_HOSTS:?Set VC_WORKER_HOSTS to 4 comma-separated worker hostnames}"
CODE="${REFLECTIVE_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
U15_PY="${REFLECTIVE_PY:-/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python}"
SCORE_PY="${REFLECTIVE_SCORE_PY:-/data/zyd_workspace/bagel-LatentCoT/envs/qwen3vl-score/bin/python}"
PYPATH="${CODE}:${ZIMAGE_CORE_SRC:-/data/zyd_workspace/zimage-isochronic-correction/src}:${SD35_DEPS_PATH:-/data/zyd_workspace/bagel-LatentCoT/venvs/sd35-deps}"

BASE="/data/zyd_workspace/outputs/bench_zimage_v31_p1_cfg13ba_20261206"
V31_145="/data/zyd_workspace/outputs/bench_zimage_v31_p1_cfg145ba_20261206"
V4_145="/data/zyd_workspace/outputs/bench_zimage_v4_s20_win0616_cfg145ba_20261207"
V4_EF06="/data/zyd_workspace/outputs/bench_zimage_v4_s20_win0616_cfg145ba_ef06_20261207"
ABL_OUT="/data/zyd_workspace/outputs/rebuttal_ablations_v4_20261207"
CFG_V4="${V4_145}/v4_s20_win0616.json"
PART2_OUT="/data/zyd_workspace/outputs/rebuttal_part2_27b_20261207"
MODEL_27B="/data/ltj/modelscope/Qwen3.8-27B"

IFS="," read -ra HOSTS <<< "$VC_WORKER_HOSTS"
mkdir -p "$PART2_OUT/logs"

run_all_64() {
  local phase="$1"; shift
  local pybin="$1"; shift
  local npids=()
  for nidx in 0 1 2 3; do
    local host="${HOSTS[$nidx]}"
    local cmd_str="source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true; export PYTHONPATH=\"${PYPATH}:\${PYTHONPATH:-}\" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1; pids=(); for l in \$(seq 0 15); do rank=\$(( ${nidx} * 16 + l )); ASCEND_RT_VISIBLE_DEVICES=\$l $pybin $(printf '%q ' "$@") --rank \$rank --world 64 --device npu:0 > \"$PART2_OUT/logs/${phase}_r\$(printf '%02d' \$rank).log\" 2>&1 & pids+=(\$!); done; ec=0; for p in \"\${pids[@]}\"; do wait \"\$p\" || ec=1; done; exit \$ec"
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
    echo "ERROR: Phase $phase failed! Check $PART2_OUT/logs/${phase}_r*.log" >&2
    exit 1
  fi
}

if [ "${SKIP_2A:-0}" != "1" ]; then
echo "[$(date '+%F %T')] === PART 2A-1: Honest B_posthoc R1 reflection on CLEAN A_native.png (64 NPUs) ==="
run_all_64 "bpost_ref1" "$SCORE_PY" "$CODE/scripts/run_rebuttal_part2_judge27b.py" b-posthoc-ref1 \
  --config "$CFG_V4" --reuse-baseline-dir "$BASE" --out "$PART2_OUT"

echo "[$(date '+%F %T')] === PART 2A-2: Honest B_posthoc R1 resample generation (64 NPUs) ==="
run_all_64 "bpost_gen1" "$U15_PY" "$CODE/scripts/run_rebuttal_part2_judge27b.py" b-posthoc-gen1 \
  --config "$CFG_V4" --reuse-baseline-dir "$BASE" --out "$PART2_OUT"

echo "[$(date '+%F %T')] === PART 2A-3: Honest B_posthoc Stateful R2 reflection (64 NPUs) ==="
run_all_64 "bpost_ref2" "$SCORE_PY" "$CODE/scripts/run_rebuttal_part2_judge27b.py" b-posthoc-ref2 \
  --config "$CFG_V4" --reuse-baseline-dir "$BASE" --out "$PART2_OUT"

echo "[$(date '+%F %T')] === PART 2A-4: Honest B_posthoc R2 resample generation (64 NPUs) ==="
run_all_64 "bpost_gen2" "$U15_PY" "$CODE/scripts/run_rebuttal_part2_judge27b.py" b-posthoc-gen2 \
  --config "$CFG_V4" --reuse-baseline-dir "$BASE" --out "$PART2_OUT"

echo "[$(date '+%F %T')] === PART 2A-5: Fair Keep-Best for B_R2 and B_posthoc_R2 (64 NPUs) ==="
run_all_64 "b_kb" "$SCORE_PY" "$CODE/scripts/run_rebuttal_part2_judge27b.py" b-keep-best \
  --config "$CFG_V4" --reuse-baseline-dir "$BASE" --out "$PART2_OUT"
fi

echo "[$(date '+%F %T')] === PART 2B: Launching 32 Native-HF 2-NPU Qwen3.8-27B Independent Judge Workers across 64 NPUs ==="
ARM_ARGS=(
  --arm-spec "B_R1=${BASE}:B_R1"
  --arm-spec "B_R2=${BASE}:B_R2"
  --arm-spec "B_R2_kb_r2=${PART2_OUT}:B_R2_kb_r2"
  --arm-spec "B_posthoc_R1=${PART2_OUT}:B_posthoc_R1"
  --arm-spec "B_posthoc_R2=${PART2_OUT}:B_posthoc_R2"
  --arm-spec "B_posthoc_kb_r2=${PART2_OUT}:B_posthoc_kb_r2"
  --arm-spec "C_noLoRA_rew06=${ABL_OUT}:C_noLoRA_rew06"
  --arm-spec "C_v4_noRewriteTail=${ABL_OUT}:C_v4_noRewriteTail"
  --arm-spec "E_shuffled_edit=${ABL_OUT}:E_shuffled_edit"
  --arm-spec "v31_C_R1=${V31_145}:C_R1"
  --arm-spec "v31_C_R2_kb_r2=${V31_145}:C_R2_kb_r2"
  --arm-spec "v4_C_R1=${V4_145}:C_R1"
  --arm-spec "v4_C_R2=${V4_145}:C_R2"
  --arm-spec "v4_C_R2_kb_r2=${V4_145}:C_R2_kb_r2"
  --arm-spec "v4_C_R2_kb_both=${V4_145}:C_R2_kb_both"
  --arm-spec "v4_ef06_C_R1=${V4_EF06}:C_R1"
  --arm-spec "v4_ef06_C_R2=${V4_EF06}:C_R2"
  --arm-spec "v4_ef06_C_R2_kb_r2=${V4_EF06}:C_R2_kb_r2"
  --arm-spec "v4_ef06_C_R2_kb_both=${V4_EF06}:C_R2_kb_both"
)
ARM_ARGS_Q="$(printf '%q ' "${ARM_ARGS[@]}")"

cat > "$PART2_OUT/run_node_27b.sh" <<'NODE_EOF'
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
chmod +x "$PART2_OUT/run_node_27b.sh"

npids=()
for nidx in 0 1 2 3; do
  host="${HOSTS[$nidx]}"
  cmd="bash $(printf '%q' "$PART2_OUT/run_node_27b.sh") ${nidx} $(printf '%q' "$PART2_OUT") $(printf '%q' "$MODEL_27B") $(printf '%q' "$CODE") $(printf '%q' "$BASE") $(printf '%q' "$PYPATH") ${ARM_ARGS_Q}"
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
  echo "ERROR: Qwen3.8-27B 64-NPU scoring failed! Check $PART2_OUT/logs/" >&2
  exit 1
fi

echo "[$(date '+%F %T')] === PART 2C: Merging Qwen3.8-27B Independent Master Report ==="
PYTHONPATH="$PYPATH" "$U15_PY" "$CODE/scripts/run_rebuttal_part2_judge27b.py" merge-27b \
  --out "$PART2_OUT" --vlm-model "Qwen3.8-27B"
touch "$PART2_OUT/PART2_DONE"
echo "[$(date '+%F %T')] === PART 2 ALL DONE ==="
