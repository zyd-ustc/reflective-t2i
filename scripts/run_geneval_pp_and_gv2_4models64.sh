#!/usr/bin/env bash
# Unified 64-NPU Official GenEval++ (280 x 1) & GenEval 2 (800 x 1) 1/2/3/4-Round & UMM Baselines Suite.
#
# Matches the exact 4-model + UMM baseline + unified KB_R1=1 + synchronized speed/HBM protocol of
# `run_geneval_mmdet_4models64.sh`:
#   1. Z-Image Base 6B (v4.1):       A_native, C_kb_R1..R4, B_kb_R1..R4 (co-resident Qwen3-VL-8B)
#   2. SD3.5-Large 8B (v4.1):        A_native, C_kb_R1..R4, B_kb_R1..R4 (co-resident Qwen3-VL-8B)
#   3. BAGEL-7B-MoT (v4.3 + UMM):    A_native, C_kb_R1..R4, B_kb_R1..R4,
#                                    Native_Think, UiG_R0..R4, UMM_base_R0..R4, UMM_rl_R0..R4
#   4. SenseNova-U1.5-8B (v4.3+UMM): A_native, C_kb_R1..R4, B_kb_R1..R4,
#                                    Native_Think, UiG_R0..R4
#
# Official benchmark protocols & scoring:
#   - Part 1 (GenEval++, yejy53/Echo-4o): 280 prompts x 1 image/prompt (7 tags x 40),
#       scored with exact upstream `Eval-gpt-4.1-geneval++.py` SYSTEM_PROMPT + checklist via
#       32 parallel TP=2 `Qwen3.8-27B` workers across 64 NPUs (SHA256 image-deduped).
#   - Part 2 (GenEval 2, facebookresearch/GenEval2): 800 prompts x 1 image/prompt (atomicity 3..10),
#       scored with exact upstream Soft-TIFA (GM/AM/Per-Skill/Per-Atomicity/TIFA-Hard) via BOTH:
#         (a) Official `Qwen3-VL-8B-Instruct` (64 workers across 64 NPUs)
#         (b) Independent `Qwen3.8-27B` (32 TP=2 workers across 64 NPUs, observer-independent)
{
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
: "${VC_WORKER_HOSTS:?Set VC_WORKER_HOSTS to 4 comma-separated worker hostnames}"

CODE="${REFLECTIVE_CODE:-/data/zyd_workspace/bagel-LatentCoT/code/bagel-loop-layer-NPU}"
U15_PY="${REFLECTIVE_PY:-/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python}"
QWEN27B_ENV="${QWEN27B_ENV:-/data/zyd_workspace/omni_serve/qwen21_runtime/env.sh}"
ZIMAGE_CORE_SRC="${ZIMAGE_CORE_SRC:-/data/zyd_workspace/zimage-isochronic-correction/src}"
SD35_DEPS="${SD35_DEPS_PATH:-/data/zyd_workspace/bagel-LatentCoT/venvs/sd35-deps}"
PYPATH="${CODE}:${ZIMAGE_CORE_SRC}:${SD35_DEPS}"

OUT_ROOT="${OUT_ROOT:-/data/zyd_workspace/outputs}"
PP_BASE="${PP_BASE:-${OUT_ROOT}/geneval_pp_4models_4rounds_20261211}"
GV2_BASE="${GV2_BASE:-${OUT_ROOT}/geneval2_4models_4rounds_20261211}"

PP_METADATA="${PP_METADATA:-/data/zyd_workspace/bagel-LatentCoT/datasets/official_benchmarks/geneval_pp_data.jsonl}"
GV2_METADATA="${GV2_METADATA:-/data/zyd_workspace/bagel-LatentCoT/datasets/official_benchmarks/geneval2_data.jsonl}"

PP_NUM_SAMPLES="${PP_NUM_SAMPLES:-1}"
GV2_NUM_SAMPLES="${GV2_NUM_SAMPLES:-1}"
MAX_ROUNDS="${MAX_ROUNDS:-4}"
BASE_SEED="${BASE_SEED:-42}"
INCLUDE_B="${INCLUDE_B:-1}"
MAX_PROMPTS="${MAX_PROMPTS:-}"

# Trained checkpoints (exact same 4 checkpoints as official GenEval mmdet suite)
ZIMAGE_CKPT="${ZIMAGE_CKPT:-${OUT_ROOT}/zimage_v4_phase2_early14_20261206/step_005000/corrector_ema.pt}"
SD35_CKPT="${SD35_CKPT:-${OUT_ROOT}/sd35_v41_phase2_win0616_20261207/step_005000/corrector_ema.pt}"
BAGEL_CKPT="${BAGEL_CKPT:-${OUT_ROOT}/bagel_v43_kv_win0416_notail4_20261209/step_007500/corrector_ema.pt}"
U15_CKPT="${U15_CKPT:-${OUT_ROOT}/u15_v43_kv_win0416_notail4_20261209/step_007500/corrector_ema.pt}"
UMM_RL_DIR="${UMM_RL_DIR:-/data/zyd_workspace/models/UMM-Reflection-BAGEL-RL}"
QWEN8B_DIR="${QWEN8B_DIR:-/data/zyd_workspace/models/Qwen3-VL-8B-Instruct}"
QWEN27B_DIR="${QWEN27B_DIR:-/data/ltj/modelscope/Qwen3.8-27B}"

# Unified Keep-Best R1..R4 across all 4 models
ZIMAGE_KB_R1="${ZIMAGE_KB_R1:-1}"
SD35_KB_R1="${SD35_KB_R1:-1}"
BAGEL_KB_R1="${BAGEL_KB_R1:-1}"
U15_KB_R1="${U15_KB_R1:-1}"

# Benchmark & phase toggles
RUN_PP="${RUN_PP:-1}"
RUN_GV2="${RUN_GV2:-1}"
RUN_ZIMAGE="${RUN_ZIMAGE:-1}"
RUN_SD35="${RUN_SD35:-1}"
RUN_BAGEL="${RUN_BAGEL:-1}"
RUN_BAGEL_BASELINES="${RUN_BAGEL_BASELINES:-1}"
RUN_BAGEL_UMM_RL="${RUN_BAGEL_UMM_RL:-1}"
RUN_U15="${RUN_U15:-1}"
RUN_U15_BASELINES="${RUN_U15_BASELINES:-1}"
RUN_SCORE="${RUN_SCORE:-1}"
RUN_GV2_SCORE_8B="${RUN_GV2_SCORE_8B:-1}"
RUN_GV2_SCORE_27B="${RUN_GV2_SCORE_27B:-1}"

IFS="," read -ra HOSTS <<< "$VC_WORKER_HOSTS"
if [ "${#HOSTS[@]}" -ne 4 ]; then
  echo "ERROR: Expected 4 hostnames in VC_WORKER_HOSTS, got ${#HOSTS[@]}" >&2
  exit 1
fi

B_ARGS=()
if [ "$INCLUDE_B" = "1" ]; then
  B_ARGS=(--include-b)
fi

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
  local phase="$1"; shift
  local suite_dir="$1"; shift
  mkdir -p "$suite_dir/logs"
  local npids=()
  for nidx in 0 1 2 3; do
    local host="${HOSTS[$nidx]}"
    local cmd_str="source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true; export PYTHONPATH=\"${PYPATH}:\${PYTHONPATH:-}\" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1; pids=(); for l in \$(seq 0 15); do rank=\$(( ${nidx} * 16 + l )); ASCEND_RT_VISIBLE_DEVICES=\$l $U15_PY -u $(printf '%q ' "$@") --rank \$rank --world 64 --device npu:0 > \"$suite_dir/logs/${phase}_r\$(printf '%02d' \$rank).log\" 2>&1 & pids+=(\$!); done; ec=0; for p in \"\${pids[@]}\"; do wait \"\$p\" || ec=1; done; exit \$ec"
    if [ "$nidx" -eq 0 ]; then
      bash -c "$cmd_str" &
    else
      ssh -p 2222 -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@"$host" "$cmd_str" &
    fi
    npids+=($!)
  done
  local ec=0
  for p in "${npids[@]}"; do
    wait "$p" || ec=1
  done
  if [ "$ec" -ne 0 ]; then
    echo "ERROR: Phase ${phase} failed in ${suite_dir}! Check ${suite_dir}/logs/${phase}_r*.log" >&2
    exit "$ec"
  fi
}

run_tp2_32_27b() {
  local phase="$1"; shift
  local suite_dir="$1"; shift
  mkdir -p "$suite_dir/logs"
  local npids=()
  for nidx in 0 1 2 3; do
    local host="${HOSTS[$nidx]}"
    local cmd_str="source $(printf '%q' "$QWEN27B_ENV"); export PYTHONPATH=\"${PYPATH}:\${PYTHONPATH:-}\" TOKENIZERS_PARALLELISM=false PYTORCH_NPU_ALLOC_CONF=expandable_segments:True; pids=(); for slot in 0 1 2 3 4 5 6 7; do d0=\$(( slot * 2 )); d1=\$(( slot * 2 + 1 )); srank=\$(( ${nidx} * 8 + slot )); ASCEND_RT_VISIBLE_DEVICES=\"\${d0},\${d1}\" python -u $(printf '%q ' "$@") --rank \$srank --world 32 > \"$suite_dir/logs/${phase}_s\$(printf '%02d' \$srank).log\" 2>&1 & pids+=(\$!); sleep 1; done; ec=0; for p in \"\${pids[@]}\"; do wait \"\$p\" || ec=1; done; exit \$ec"
    if [ "$nidx" -eq 0 ]; then
      bash -c "$cmd_str" &
    else
      ssh -p 2222 -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@"$host" "$cmd_str" &
    fi
    npids+=($!)
  done
  local ec=0
  for p in "${npids[@]}"; do
    wait "$p" || ec=1
  done
  if [ "$ec" -ne 0 ]; then
    echo "ERROR: 27B scoring phase ${phase} failed in ${suite_dir}! Check ${suite_dir}/logs/${phase}_s*.log" >&2
    exit "$ec"
  fi
}

score_pp_suite() {
  local suite_name="$1"
  local suite_dir="$2"
  echo "[$(date '+%F %T')] [GenEval++/${suite_name}] Summarizing synchronized timings & HBM..."
  PYTHONPATH="$PYPATH" "$U15_PY" -u "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode summarize --out-dir "$suite_dir"

  echo "[$(date '+%F %T')] [GenEval++/${suite_name}] Scoring all arms with independent Qwen3.8-27B (32 TP=2 workers)..."
  run_tp2_32_27b "score_pp_27b" "$suite_dir" \
    "${CODE}/scripts/score_geneval_pp_judge64.py" \
    --suite-root "$suite_dir" \
    --benchmark-data "$PP_METADATA" \
    --model-path "$QWEN27B_DIR" \
    --tag 27b \
    --batch-size 6
  wait_all_idle 600

  echo "[$(date '+%F %T')] [GenEval++/${suite_name}] Merging Qwen3.8-27B shards -> summary_geneval_pp_27b.{json,md}..."
  PYTHONPATH="$PYPATH" "$U15_PY" -u "${CODE}/scripts/score_geneval_pp_judge64.py" \
    --suite-root "$suite_dir" \
    --benchmark-data "$PP_METADATA" \
    --model-path "$QWEN27B_DIR" \
    --tag 27b \
    --merge-only
}

score_gv2_suite() {
  local suite_name="$1"
  local suite_dir="$2"
  echo "[$(date '+%F %T')] [GenEval2/${suite_name}] Summarizing synchronized timings & HBM..."
  PYTHONPATH="$PYPATH" "$U15_PY" -u "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode summarize --out-dir "$suite_dir"

  if [ "$RUN_GV2_SCORE_8B" = "1" ]; then
    echo "[$(date '+%F %T')] [GenEval2/${suite_name}] Official Soft-TIFA scoring via Qwen3-VL-8B-Instruct (64 NPUs)..."
    run_all_64 "score_gv2_8b" "$suite_dir" \
      "${CODE}/scripts/score_geneval2_soft_tifa64.py" \
      --suite-root "$suite_dir" \
      --benchmark-data "$GV2_METADATA" \
      --judge-family qwen3vl_8b \
      --model-path "$QWEN8B_DIR" \
      --tag soft_tifa_8b \
      --batch-size 8
    wait_all_idle 600
    PYTHONPATH="$PYPATH" "$U15_PY" -u "${CODE}/scripts/score_geneval2_soft_tifa64.py" \
      --suite-root "$suite_dir" \
      --benchmark-data "$GV2_METADATA" \
      --judge-family qwen3vl_8b \
      --model-path "$QWEN8B_DIR" \
      --tag soft_tifa_8b \
      --merge-only
  fi

  if [ "$RUN_GV2_SCORE_27B" = "1" ]; then
    echo "[$(date '+%F %T')] [GenEval2/${suite_name}] Independent Soft-TIFA cross-check via Qwen3.8-27B (32 TP=2 workers)..."
    run_tp2_32_27b "score_gv2_27b" "$suite_dir" \
      "${CODE}/scripts/score_geneval2_soft_tifa64.py" \
      --suite-root "$suite_dir" \
      --benchmark-data "$GV2_METADATA" \
      --judge-family qwen38_27b \
      --model-path "$QWEN27B_DIR" \
      --tag soft_tifa_27b \
      --batch-size 8
    wait_all_idle 600
    PYTHONPATH="$PYPATH" "$U15_PY" -u "${CODE}/scripts/score_geneval2_soft_tifa64.py" \
      --suite-root "$suite_dir" \
      --benchmark-data "$GV2_METADATA" \
      --judge-family qwen38_27b \
      --model-path "$QWEN27B_DIR" \
      --tag soft_tifa_27b \
      --merge-only
  fi
}

aggregate_cross_model() {
  local base_dir="$1"
  local summary_stem="$2"
  local out_stem="$3"
  local title="$4"
  "$U15_PY" - "$base_dir" "$summary_stem" "$out_stem" "$title" <<'PYEOF'
import json, pathlib, sys
base, stem, out_stem, title = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
suites = ["z_image_v41", "sd35_v41", "bagel_v43", "u15_v43"]
combined = {}
lines = [f"# {title}", ""]
for s in suites:
    sdir = base / s
    jpath = sdir / f"{stem}.json"
    mpath = sdir / f"{stem}.md"
    tpath = sdir / "timing_summary.json"
    if not jpath.is_file():
        continue
    combined[s] = {
        "scores": json.loads(jpath.read_text(encoding="utf-8")),
        "timing": json.loads(tpath.read_text(encoding="utf-8")) if tpath.is_file() else {},
    }
    lines.append(f"## `{s}`")
    lines.append("")
    if mpath.is_file():
        body = mpath.read_text(encoding="utf-8").splitlines()
        lines.extend([ln for ln in body if not ln.startswith("# ")])
    lines.append("")
(base / f"{out_stem}.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
(base / f"{out_stem}.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
print(f"Wrote {base / (out_stem + '.md')}", flush=True)
PYEOF
}

run_benchmark_4models() {
  local bench_tag="$1"      # geneval_pp | geneval2
  local suite_base="$2"
  local metadata="$3"
  local num_samples="$4"

  echo "[$(date '+%F %T')] ============================================================"
  echo "[$(date '+%F %T')] STARTING ${bench_tag} (samples=${num_samples}, R1..R${MAX_ROUNDS})"
  echo "[$(date '+%F %T')] Metadata: ${metadata}"
  echo "[$(date '+%F %T')] Output Base: ${suite_base}"
  echo "[$(date '+%F %T')] ============================================================"
  mkdir -p "$suite_base"

  local common_args=(
    --metadata "$metadata"
    --num-samples "$num_samples"
    --max-rounds "$MAX_ROUNDS"
    --base-seed "$BASE_SEED"
  )
  if [ -n "$MAX_PROMPTS" ]; then
    common_args+=(--max-prompts "$MAX_PROMPTS")
  fi

  # 1/4 Z-Image Base 6B (v4.1)
  local z_suite="${suite_base}/z_image_v41"
  if [ "$RUN_ZIMAGE" = "1" ]; then
    echo "[$(date '+%F %T')] [${bench_tag} 1/4] Z-Image Base 6B v4.1..."
    local kb_arg=()
    [ "$ZIMAGE_KB_R1" = "1" ] && kb_arg=(--kb-r1)
    run_all_64 "zimage_reflective" "$z_suite" \
      "${CODE}/scripts/eval_geneval_4rounds.py" \
      --mode reflective \
      --config "${CODE}/configs/reflective_t2i/z_image.json" \
      --checkpoint "$ZIMAGE_CKPT" \
      --out-dir "$z_suite" \
      --observer-backend local_hf \
      --observer-model-path "$QWEN8B_DIR" \
      "${common_args[@]}" \
      ${B_ARGS[@]+"${B_ARGS[@]}"} \
      ${kb_arg[@]+"${kb_arg[@]}"}
    wait_all_idle 600
    if [ "$RUN_SCORE" = "1" ]; then
      [ "$bench_tag" = "geneval_pp" ] && score_pp_suite "z_image_v41" "$z_suite" || score_gv2_suite "z_image_v41" "$z_suite"
    fi
  fi

  # 2/4 SD3.5-Large 8B (v4.1)
  local s_suite="${suite_base}/sd35_v41"
  if [ "$RUN_SD35" = "1" ]; then
    echo "[$(date '+%F %T')] [${bench_tag} 2/4] SD3.5-Large 8B v4.1..."
    local kb_arg=()
    [ "$SD35_KB_R1" = "1" ] && kb_arg=(--kb-r1)
    run_all_64 "sd35_reflective" "$s_suite" \
      "${CODE}/scripts/eval_geneval_4rounds.py" \
      --mode reflective \
      --config "${CODE}/configs/reflective_t2i/sd35.json" \
      --checkpoint "$SD35_CKPT" \
      --out-dir "$s_suite" \
      --observer-backend local_hf \
      --observer-model-path "$QWEN8B_DIR" \
      "${common_args[@]}" \
      ${B_ARGS[@]+"${B_ARGS[@]}"} \
      ${kb_arg[@]+"${kb_arg[@]}"}
    wait_all_idle 600
    if [ "$RUN_SCORE" = "1" ]; then
      [ "$bench_tag" = "geneval_pp" ] && score_pp_suite "sd35_v41" "$s_suite" || score_gv2_suite "sd35_v41" "$s_suite"
    fi
  fi

  # 3/4 BAGEL-7B-MoT (v4.3 + UMM baselines)
  local b_suite="${suite_base}/bagel_v43"
  if [ "$RUN_BAGEL" = "1" ]; then
    echo "[$(date '+%F %T')] [${bench_tag} 3/4] BAGEL-7B-MoT v4.3 Self-Reflection..."
    local kb_arg=()
    [ "$BAGEL_KB_R1" = "1" ] && kb_arg=(--kb-r1)
    run_all_64 "bagel_reflective" "$b_suite" \
      "${CODE}/scripts/eval_geneval_4rounds.py" \
      --mode reflective \
      --config "${CODE}/configs/reflective_t2i/bagel.json" \
      --checkpoint "$BAGEL_CKPT" \
      --out-dir "$b_suite" \
      "${common_args[@]}" \
      ${B_ARGS[@]+"${B_ARGS[@]}"} \
      ${kb_arg[@]+"${kb_arg[@]}"}
    wait_all_idle 600
  fi

  if [ "$RUN_BAGEL_BASELINES" = "1" ]; then
    echo "[$(date '+%F %T')] [${bench_tag} 3/4 Baselines] BAGEL Native-Think..."
    run_all_64 "bagel_native_think" "$b_suite" \
      "${CODE}/scripts/eval_geneval_4rounds.py" \
      --mode native_think \
      --config "${CODE}/configs/reflective_t2i/bagel.json" \
      --out-dir "$b_suite" \
      "${common_args[@]}"
    wait_all_idle 600

    echo "[$(date '+%F %T')] [${bench_tag} 3/4 Baselines] BAGEL UiG (R0..R${MAX_ROUNDS})..."
    run_all_64 "bagel_uig" "$b_suite" \
      "${CODE}/scripts/eval_geneval_4rounds.py" \
      --mode uig \
      --config "${CODE}/configs/reflective_t2i/bagel.json" \
      --out-dir "$b_suite" \
      "${common_args[@]}"
    wait_all_idle 600

    echo "[$(date '+%F %T')] [${bench_tag} 3/4 Baselines] BAGEL UMM-Reflection base (R0..R${MAX_ROUNDS})..."
    run_all_64 "bagel_umm_base" "$b_suite" \
      "${CODE}/scripts/eval_geneval_4rounds.py" \
      --mode umm_reflection \
      --umm-arm base \
      --out-dir "$b_suite" \
      "${common_args[@]}"
    wait_all_idle 600

    if [ "$RUN_BAGEL_UMM_RL" = "1" ]; then
      echo "[$(date '+%F %T')] [${bench_tag} 3/4 Baselines] BAGEL UMM-Reflection-RL (R0..R${MAX_ROUNDS})..."
      run_all_64 "bagel_umm_rl" "$b_suite" \
        "${CODE}/scripts/eval_geneval_4rounds.py" \
        --mode umm_reflection \
        --umm-arm rl \
        --umm-model-dir "$UMM_RL_DIR" \
        --out-dir "$b_suite" \
        "${common_args[@]}"
      wait_all_idle 600
    fi
  fi

  if [ "$RUN_SCORE" = "1" ] && { [ "$RUN_BAGEL" = "1" ] || [ "$RUN_BAGEL_BASELINES" = "1" ]; }; then
    [ "$bench_tag" = "geneval_pp" ] && score_pp_suite "bagel_v43" "$b_suite" || score_gv2_suite "bagel_v43" "$b_suite"
  fi

  # 4/4 SenseNova-U1.5-8B-MoT (v4.3 + UMM baselines)
  local u_suite="${suite_base}/u15_v43"
  if [ "$RUN_U15" = "1" ]; then
    echo "[$(date '+%F %T')] [${bench_tag} 4/4] SenseNova-U1.5-8B-MoT v4.3 Self-Reflection..."
    local kb_arg=()
    [ "$U15_KB_R1" = "1" ] && kb_arg=(--kb-r1)
    run_all_64 "u15_reflective" "$u_suite" \
      "${CODE}/scripts/eval_geneval_4rounds.py" \
      --mode reflective \
      --config "${CODE}/configs/reflective_t2i/sensenova_u15.json" \
      --checkpoint "$U15_CKPT" \
      --out-dir "$u_suite" \
      "${common_args[@]}" \
      ${B_ARGS[@]+"${B_ARGS[@]}"} \
      ${kb_arg[@]+"${kb_arg[@]}"}
    wait_all_idle 600
  fi

  if [ "$RUN_U15_BASELINES" = "1" ]; then
    echo "[$(date '+%F %T')] [${bench_tag} 4/4 Baselines] SenseNova-U1.5 Native-Think..."
    run_all_64 "u15_native_think" "$u_suite" \
      "${CODE}/scripts/eval_geneval_4rounds.py" \
      --mode native_think \
      --config "${CODE}/configs/reflective_t2i/sensenova_u15.json" \
      --out-dir "$u_suite" \
      "${common_args[@]}"
    wait_all_idle 600

    echo "[$(date '+%F %T')] [${bench_tag} 4/4 Baselines] SenseNova-U1.5 UiG (R0..R${MAX_ROUNDS})..."
    run_all_64 "u15_uig" "$u_suite" \
      "${CODE}/scripts/eval_geneval_4rounds.py" \
      --mode uig \
      --config "${CODE}/configs/reflective_t2i/sensenova_u15.json" \
      --out-dir "$u_suite" \
      "${common_args[@]}"
    wait_all_idle 600
  fi

  if [ "$RUN_SCORE" = "1" ] && { [ "$RUN_U15" = "1" ] || [ "$RUN_U15_BASELINES" = "1" ]; }; then
    [ "$bench_tag" = "geneval_pp" ] && score_pp_suite "u15_v43" "$u_suite" || score_gv2_suite "u15_v43" "$u_suite"
  fi

  if [ "$RUN_SCORE" = "1" ]; then
    if [ "$bench_tag" = "geneval_pp" ]; then
      aggregate_cross_model "$suite_base" "summary_geneval_pp_27b" "ALL_4MODELS_GENEVAL_PP_SUMMARY" \
        "Unified 4-Model Official GenEval++ (Qwen3.8-27B Echo-4o Checklist) + Speed Leaderboard"
      touch "${suite_base}/ALL_PP_DONE"
    else
      if [ "$RUN_GV2_SCORE_8B" = "1" ]; then
        aggregate_cross_model "$suite_base" "summary_geneval2_soft_tifa_8b" "ALL_4MODELS_GENEVAL2_SOFT_TIFA_8B_SUMMARY" \
          "Unified 4-Model Official GenEval 2 (Soft-TIFA Qwen3-VL-8B-Instruct) + Speed Leaderboard"
      fi
      if [ "$RUN_GV2_SCORE_27B" = "1" ]; then
        aggregate_cross_model "$suite_base" "summary_geneval2_soft_tifa_27b" "ALL_4MODELS_GENEVAL2_SOFT_TIFA_27B_SUMMARY" \
          "Unified 4-Model GenEval 2 Independent Cross-Check (Soft-TIFA Qwen3.8-27B) + Speed Leaderboard"
      fi
      touch "${suite_base}/ALL_GV2_DONE"
    fi
  fi
}

# Pre-flight verification
for f in "$U15_PY" "$QWEN27B_ENV" "$ZIMAGE_CKPT" "$SD35_CKPT" "$BAGEL_CKPT" "$U15_CKPT" "$QWEN8B_DIR" "$QWEN27B_DIR"; do
  if [ ! -e "$f" ]; then
    echo "ERROR: Required path missing: $f" >&2
    exit 1
  fi
done
if [ "$RUN_PP" = "1" ] && [ ! -f "$PP_METADATA" ]; then
  echo "ERROR: Missing GenEval++ metadata: $PP_METADATA" >&2; exit 1
fi
if [ "$RUN_GV2" = "1" ] && [ ! -f "$GV2_METADATA" ]; then
  echo "ERROR: Missing GenEval2 metadata: $GV2_METADATA" >&2; exit 1
fi
if [ "$RUN_BAGEL_BASELINES" = "1" ] && [ "$RUN_BAGEL_UMM_RL" = "1" ] && [ ! -f "${UMM_RL_DIR}/ema.safetensors" ]; then
  echo "ERROR: Missing UMM-Reflection-BAGEL-RL weights: ${UMM_RL_DIR}/ema.safetensors" >&2; exit 1
fi

wait_all_idle 600

if [ "$RUN_PP" = "1" ]; then
  run_benchmark_4models "geneval_pp" "$PP_BASE" "$PP_METADATA" "$PP_NUM_SAMPLES"
fi

if [ "$RUN_GV2" = "1" ]; then
  run_benchmark_4models "geneval2" "$GV2_BASE" "$GV2_METADATA" "$GV2_NUM_SAMPLES"
fi

echo "[$(date '+%F %T')] ALL REQUESTED OFFICIAL GENEVAL++ & GENEVAL2 4-MODEL PHASES COMPLETE!"
exit 0
}
