#!/usr/bin/env bash
# Unified 64-NPU Official GenEval (553 x 4 = 2,212 images/arm) 1/2/3/4-Round & UMM Baselines Suite.
#
# Covers all 4 backbones + UMM self-reflection baselines + exact synchronized speed/HBM audit +
# 4-node x 64-worker (=256-worker) official `djghosh13/geneval` (mmdet 2.28.2 Mask2Former + ViT-L-14) scoring:
#   1. Z-Image Base 6B (v4.1):       A_native, C_kb_R1..R4, B_kb_R1..R4 (co-resident Qwen3-VL-8B)
#   2. SD3.5-Large 8B (v4.1):        A_native, C_kb_R1..R4, B_kb_R1..R4 (co-resident Qwen3-VL-8B)
#   3. BAGEL-7B-MoT (v4.3 + UMM):    A_native, C_kb_R1..R4, B_kb_R1..R4 (built-in Self-Observer),
#                                    Native_Think, UiG_R0..R4, UMM_base_R0..R4, UMM_rl_R0..R4
#   4. SenseNova-U1.5-8B (v4.3+UMM): A_native, C_kb_R1..R4, B_kb_R1..R4 (built-in Self-Observer),
#                                    Native_Think, UiG_R0..R4
#
# Safety & Resumability:
#   - Every generated PNG and every mmdet node shard is written atomically and skipped on restart.
#   - Toggle phases via RUN_ZIMAGE, RUN_SD35, RUN_BAGEL, RUN_BAGEL_BASELINES, RUN_BAGEL_UMM_RL,
#     RUN_U15, RUN_U15_BASELINES, RUN_SCORE (all default to 1).
{
set -eo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
: "${VC_WORKER_HOSTS:?Set VC_WORKER_HOSTS to 4 comma-separated worker hostnames}"

CODE="${REFLECTIVE_CODE:-/data/zyd_workspace/bagel-LatentCoT/code/bagel-loop-layer-NPU}"
U15_PY="${REFLECTIVE_PY:-/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python}"
MMDET_PY="${GENEVAL_MMDET_PY:-/data/zyd_workspace/bagel-LatentCoT/envs/geneval-mmdet/bin/python}"
ZIMAGE_CORE_SRC="${ZIMAGE_CORE_SRC:-/data/zyd_workspace/zimage-isochronic-correction/src}"
SD35_DEPS="${SD35_DEPS_PATH:-/data/zyd_workspace/bagel-LatentCoT/venvs/sd35-deps}"
PYPATH="${CODE}:${ZIMAGE_CORE_SRC}:${SD35_DEPS}"

OUT_ROOT="${OUT_ROOT:-/data/zyd_workspace/outputs}"
SUITE_BASE="${SUITE_BASE:-${OUT_ROOT}/geneval_mmdet_4models_4rounds_20261210}"

# Official GenEval protocol defaults (553 prompts x 4 images = 2,212 images/arm, up to 4 rounds)
METADATA="${GENEVAL_METADATA:-/data/zyd_workspace/bagel-LatentCoT/code/geneval/prompts/evaluation_metadata.jsonl}"
NUM_SAMPLES="${NUM_SAMPLES:-4}"
MAX_ROUNDS="${MAX_ROUNDS:-4}"
BASE_SEED="${BASE_SEED:-42}"
INCLUDE_B="${INCLUDE_B:-1}"
MAX_PROMPTS="${MAX_PROMPTS:-}"

# Trained checkpoints
ZIMAGE_CKPT="${ZIMAGE_CKPT:-${OUT_ROOT}/zimage_v4_phase2_early14_20261206/step_005000/corrector_ema.pt}"
SD35_CKPT="${SD35_CKPT:-${OUT_ROOT}/sd35_v41_phase2_win0616_20261207/step_005000/corrector_ema.pt}"
BAGEL_CKPT="${BAGEL_CKPT:-${OUT_ROOT}/bagel_v43_kv_win0416_notail4_20261209/step_007500/corrector_ema.pt}"
U15_CKPT="${U15_CKPT:-${OUT_ROOT}/u15_v43_kv_win0416_notail4_20261209/step_007500/corrector_ema.pt}"
UMM_RL_DIR="${UMM_RL_DIR:-/data/zyd_workspace/models/UMM-Reflection-BAGEL-RL}"
QWEN8B_DIR="${QWEN8B_DIR:-/data/zyd_workspace/models/Qwen3-VL-8B-Instruct}"

# Keep-Best R1 flags (unified Keep-Best across R1..R4 for all 4 models -> strict Anytime Monotonicity)
ZIMAGE_KB_R1="${ZIMAGE_KB_R1:-1}"
SD35_KB_R1="${SD35_KB_R1:-1}"
BAGEL_KB_R1="${BAGEL_KB_R1:-1}"
U15_KB_R1="${U15_KB_R1:-1}"

# Phase toggles
RUN_ZIMAGE="${RUN_ZIMAGE:-1}"
RUN_SD35="${RUN_SD35:-1}"
RUN_BAGEL="${RUN_BAGEL:-1}"
RUN_BAGEL_BASELINES="${RUN_BAGEL_BASELINES:-1}"
RUN_BAGEL_UMM_RL="${RUN_BAGEL_UMM_RL:-1}"
RUN_U15="${RUN_U15:-1}"
RUN_U15_BASELINES="${RUN_U15_BASELINES:-1}"
RUN_SCORE="${RUN_SCORE:-1}"

# Official mmdet CPU scoring parallelism (4 nodes x 64 workers x 4 threads = 256 cores/node)
MMDET_WORKERS_PER_NODE="${MMDET_WORKERS_PER_NODE:-64}"
MMDET_THREADS_PER_WORKER="${MMDET_THREADS_PER_WORKER:-4}"

IFS="," read -ra HOSTS <<< "$VC_WORKER_HOSTS"
if [ "${#HOSTS[@]}" -ne 4 ]; then
  echo "ERROR: Expected 4 hostnames in VC_WORKER_HOSTS, got ${#HOSTS[@]}" >&2
  exit 1
fi

COMMON_EVAL_ARGS=(
  --metadata "$METADATA"
  --num-samples "$NUM_SAMPLES"
  --max-rounds "$MAX_ROUNDS"
  --base-seed "$BASE_SEED"
)
if [ -n "$MAX_PROMPTS" ]; then
  COMMON_EVAL_ARGS+=(--max-prompts "$MAX_PROMPTS")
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

score_suite_4nodes() {
  local suite_name="$1"
  local suite_dir="$2"
  echo "[$(date '+%F %T')] [${suite_name}] Summarizing synchronized timings & HBM..."
  PYTHONPATH="$PYPATH" "$U15_PY" -u "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode summarize --out-dir "$suite_dir"

  echo "[$(date '+%F %T')] [${suite_name}] Scoring all arms with official mmdet across 4 nodes (${MMDET_WORKERS_PER_NODE} workers/node x ${MMDET_THREADS_PER_WORKER} threads)..."
  mkdir -p "$suite_dir/logs"
  local npids=()
  for nidx in 0 1 2 3; do
    local host="${HOSTS[$nidx]}"
    local cmd_str="cd /tmp && env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 $MMDET_PY -u $(printf '%q' "${CODE}/scripts/score_geneval_mmdet_mp.py") --suite-root $(printf '%q' "$suite_dir") --num-nodes 4 --node-rank ${nidx} --workers ${MMDET_WORKERS_PER_NODE} --threads-per-worker ${MMDET_THREADS_PER_WORKER} > \"$suite_dir/logs/mmdet_node${nidx}.log\" 2>&1"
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
    echo "ERROR: mmdet scoring failed for ${suite_name}! Check ${suite_dir}/logs/mmdet_node*.log" >&2
    exit "$ec"
  fi

  echo "[$(date '+%F %T')] [${suite_name}] Merging 4-node mmdet shards -> summary_mmdet.{json,md}..."
  (cd /tmp && env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 "$MMDET_PY" -u "${CODE}/scripts/score_geneval_mmdet_mp.py" \
    --suite-root "$suite_dir" --num-nodes 4 --merge-only)
}

echo "[$(date '+%F %T')] ============================================================"
echo "[$(date '+%F %T')] UNIFIED 4-MODEL OFFICIAL GENEVAL (553x${NUM_SAMPLES}, R1..R${MAX_ROUNDS}) SUITE"
echo "[$(date '+%F %T')] Output Base: ${SUITE_BASE}"
echo "[$(date '+%F %T')] ============================================================"
mkdir -p "$SUITE_BASE"

# Pre-flight verification of binaries and checkpoints
for f in "$METADATA" "$U15_PY" "$MMDET_PY"; do
  if [ ! -e "$f" ]; then
    echo "ERROR: Required path missing: $f" >&2
    exit 1
  fi
done
if [ "$RUN_ZIMAGE" = "1" ] && [ ! -f "$ZIMAGE_CKPT" ]; then
  echo "ERROR: Missing Z-Image checkpoint: $ZIMAGE_CKPT" >&2; exit 1
fi
if [ "$RUN_SD35" = "1" ] && [ ! -f "$SD35_CKPT" ]; then
  echo "ERROR: Missing SD3.5 checkpoint: $SD35_CKPT" >&2; exit 1
fi
if [ "$RUN_BAGEL" = "1" ] && [ ! -f "$BAGEL_CKPT" ]; then
  echo "ERROR: Missing BAGEL v4.3 checkpoint: $BAGEL_CKPT" >&2; exit 1
fi
if [ "$RUN_U15" = "1" ] && [ ! -f "$U15_CKPT" ]; then
  echo "ERROR: Missing SenseNova-U1.5 v4.3 checkpoint: $U15_CKPT" >&2; exit 1
fi
if [ "$RUN_BAGEL_BASELINES" = "1" ] && [ "$RUN_BAGEL_UMM_RL" = "1" ] && [ ! -f "${UMM_RL_DIR}/ema.safetensors" ]; then
  echo "ERROR: Missing UMM-Reflection-BAGEL-RL weights: ${UMM_RL_DIR}/ema.safetensors" >&2; exit 1
fi

wait_all_idle 600

# ---------------------------------------------------------------------------
# Suite 1: Z-Image Base 6B (v4.1) + co-resident Qwen3-VL-8B Observer
# ---------------------------------------------------------------------------
ZIMAGE_SUITE="${SUITE_BASE}/z_image_v41"
if [ "$RUN_ZIMAGE" = "1" ]; then
  echo "[$(date '+%F %T')] [1/4] Running Z-Image Base 6B v4.1 (A_native + C_kb_R1..R${MAX_ROUNDS} + B_kb)..."
  KB_ARG=()
  [ "$ZIMAGE_KB_R1" = "1" ] && KB_ARG=(--kb-r1)
  run_all_64 "zimage_reflective" "$ZIMAGE_SUITE" \
    "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode reflective \
    --config "${CODE}/configs/reflective_t2i/z_image.json" \
    --checkpoint "$ZIMAGE_CKPT" \
    --out-dir "$ZIMAGE_SUITE" \
    --observer-backend local_hf \
    --observer-model-path "$QWEN8B_DIR" \
    "${COMMON_EVAL_ARGS[@]}" \
    ${B_ARGS[@]+"${B_ARGS[@]}"} \
    ${KB_ARG[@]+"${KB_ARG[@]}"}
  wait_all_idle 600
  if [ "$RUN_SCORE" = "1" ]; then
    score_suite_4nodes "z_image_v41" "$ZIMAGE_SUITE"
  fi
fi

# ---------------------------------------------------------------------------
# Suite 2: SD3.5-Large 8B (v4.1) + co-resident Qwen3-VL-8B Observer
# ---------------------------------------------------------------------------
SD35_SUITE="${SUITE_BASE}/sd35_v41"
if [ "$RUN_SD35" = "1" ]; then
  echo "[$(date '+%F %T')] [2/4] Running SD3.5-Large 8B v4.1 (A_native + C_kb_R1..R${MAX_ROUNDS} + B_kb)..."
  KB_ARG=()
  [ "$SD35_KB_R1" = "1" ] && KB_ARG=(--kb-r1)
  run_all_64 "sd35_reflective" "$SD35_SUITE" \
    "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode reflective \
    --config "${CODE}/configs/reflective_t2i/sd35.json" \
    --checkpoint "$SD35_CKPT" \
    --out-dir "$SD35_SUITE" \
    --observer-backend local_hf \
    --observer-model-path "$QWEN8B_DIR" \
    "${COMMON_EVAL_ARGS[@]}" \
    ${B_ARGS[@]+"${B_ARGS[@]}"} \
    ${KB_ARG[@]+"${KB_ARG[@]}"}
  wait_all_idle 600
  if [ "$RUN_SCORE" = "1" ]; then
    score_suite_4nodes "sd35_v41" "$SD35_SUITE"
  fi
fi

# ---------------------------------------------------------------------------
# Suite 3: BAGEL-7B-MoT (v4.3 Self-Reflection + Native-Think + UiG + UMM-Reflection base/RL)
# ---------------------------------------------------------------------------
BAGEL_SUITE="${SUITE_BASE}/bagel_v43"
if [ "$RUN_BAGEL" = "1" ]; then
  echo "[$(date '+%F %T')] [3/4] Running BAGEL-7B-MoT v4.3 Self-Reflection..."
  KB_ARG=()
  [ "$BAGEL_KB_R1" = "1" ] && KB_ARG=(--kb-r1)
  run_all_64 "bagel_reflective" "$BAGEL_SUITE" \
    "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode reflective \
    --config "${CODE}/configs/reflective_t2i/bagel.json" \
    --checkpoint "$BAGEL_CKPT" \
    --out-dir "$BAGEL_SUITE" \
    "${COMMON_EVAL_ARGS[@]}" \
    ${B_ARGS[@]+"${B_ARGS[@]}"} \
    ${KB_ARG[@]+"${KB_ARG[@]}"}
  wait_all_idle 600
fi

if [ "$RUN_BAGEL_BASELINES" = "1" ]; then
  echo "[$(date '+%F %T')] [3/4 Baselines] BAGEL Native-Think..."
  run_all_64 "bagel_native_think" "$BAGEL_SUITE" \
    "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode native_think \
    --config "${CODE}/configs/reflective_t2i/bagel.json" \
    --out-dir "$BAGEL_SUITE" \
    "${COMMON_EVAL_ARGS[@]}"
  wait_all_idle 600

  echo "[$(date '+%F %T')] [3/4 Baselines] BAGEL UiG (R0..R${MAX_ROUNDS})..."
  run_all_64 "bagel_uig" "$BAGEL_SUITE" \
    "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode uig \
    --config "${CODE}/configs/reflective_t2i/bagel.json" \
    --out-dir "$BAGEL_SUITE" \
    "${COMMON_EVAL_ARGS[@]}"
  wait_all_idle 600

  echo "[$(date '+%F %T')] [3/4 Baselines] BAGEL UMM-Reflection base (Self-Agentic, R0..R${MAX_ROUNDS})..."
  run_all_64 "bagel_umm_base" "$BAGEL_SUITE" \
    "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode umm_reflection \
    --umm-arm base \
    --out-dir "$BAGEL_SUITE" \
    "${COMMON_EVAL_ARGS[@]}"
  wait_all_idle 600

  if [ "$RUN_BAGEL_UMM_RL" = "1" ]; then
    echo "[$(date '+%F %T')] [3/4 Baselines] BAGEL UMM-Reflection-RL (R0..R${MAX_ROUNDS})..."
    run_all_64 "bagel_umm_rl" "$BAGEL_SUITE" \
      "${CODE}/scripts/eval_geneval_4rounds.py" \
      --mode umm_reflection \
      --umm-arm rl \
      --umm-model-dir "$UMM_RL_DIR" \
      --out-dir "$BAGEL_SUITE" \
      "${COMMON_EVAL_ARGS[@]}"
    wait_all_idle 600
  fi
fi

if [ "$RUN_SCORE" = "1" ] && { [ "$RUN_BAGEL" = "1" ] || [ "$RUN_BAGEL_BASELINES" = "1" ]; }; then
  score_suite_4nodes "bagel_v43" "$BAGEL_SUITE"
fi

# ---------------------------------------------------------------------------
# Suite 4: SenseNova-U1.5-8B-MoT (v4.3 Self-Reflection + Native-Think + UiG)
# ---------------------------------------------------------------------------
U15_SUITE="${SUITE_BASE}/u15_v43"
if [ "$RUN_U15" = "1" ]; then
  echo "[$(date '+%F %T')] [4/4] Running SenseNova-U1.5-8B-MoT v4.3 Self-Reflection..."
  KB_ARG=()
  [ "$U15_KB_R1" = "1" ] && KB_ARG=(--kb-r1)
  run_all_64 "u15_reflective" "$U15_SUITE" \
    "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode reflective \
    --config "${CODE}/configs/reflective_t2i/sensenova_u15.json" \
    --checkpoint "$U15_CKPT" \
    --out-dir "$U15_SUITE" \
    "${COMMON_EVAL_ARGS[@]}" \
    ${B_ARGS[@]+"${B_ARGS[@]}"} \
    ${KB_ARG[@]+"${KB_ARG[@]}"}
  wait_all_idle 600
fi

if [ "$RUN_U15_BASELINES" = "1" ]; then
  echo "[$(date '+%F %T')] [4/4 Baselines] SenseNova-U1.5 Native-Think..."
  run_all_64 "u15_native_think" "$U15_SUITE" \
    "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode native_think \
    --config "${CODE}/configs/reflective_t2i/sensenova_u15.json" \
    --out-dir "$U15_SUITE" \
    "${COMMON_EVAL_ARGS[@]}"
  wait_all_idle 600

  echo "[$(date '+%F %T')] [4/4 Baselines] SenseNova-U1.5 UiG (R0..R${MAX_ROUNDS})..."
  run_all_64 "u15_uig" "$U15_SUITE" \
    "${CODE}/scripts/eval_geneval_4rounds.py" \
    --mode uig \
    --config "${CODE}/configs/reflective_t2i/sensenova_u15.json" \
    --out-dir "$U15_SUITE" \
    "${COMMON_EVAL_ARGS[@]}"
  wait_all_idle 600
fi

if [ "$RUN_SCORE" = "1" ] && { [ "$RUN_U15" = "1" ] || [ "$RUN_U15_BASELINES" = "1" ]; }; then
  score_suite_4nodes "u15_v43" "$U15_SUITE"
fi

# ---------------------------------------------------------------------------
# Cross-Model Unified Leaderboard Aggregation
# ---------------------------------------------------------------------------
if [ "$RUN_SCORE" = "1" ]; then
  echo "[$(date '+%F %T')] Writing cross-model unified GenEval mmdet + speed summary..."
  "$U15_PY" - "$SUITE_BASE" <<'PYEOF'
import json
import pathlib
import sys

base = pathlib.Path(sys.argv[1])
suites = ["z_image_v41", "sd35_v41", "bagel_v43", "u15_v43"]
combined = {}
lines = [
    "# Unified 4-Model Official GenEval (`mmdet`) + Synchronized Speed Leaderboard",
    "",
]
for s in suites:
    sdir = base / s
    mpath = sdir / "summary_mmdet.json"
    tpath = sdir / "timing_summary.json"
    if not mpath.is_file():
        continue
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    tdata = json.loads(tpath.read_text(encoding="utf-8")) if tpath.is_file() else {}
    combined[s] = {"mmdet": mdata, "timing": tdata}
    lines.append(f"## `{s}`")
    lines.append("")
    md_path = sdir / "summary_mmdet.md"
    if md_path.is_file():
        body = md_path.read_text(encoding="utf-8").splitlines()
        lines.extend([ln for ln in body if not ln.startswith("# ")])
    lines.append("")

(base / "ALL_4MODELS_GENEVAL_MMDET_SUMMARY.json").write_text(
    json.dumps(combined, indent=2) + "\n", encoding="utf-8"
)
(base / "ALL_4MODELS_GENEVAL_MMDET_SUMMARY.md").write_text(
    "\n".join(lines).strip() + "\n", encoding="utf-8"
)
print(f"Wrote {base / 'ALL_4MODELS_GENEVAL_MMDET_SUMMARY.md'}")
PYEOF
fi

touch "${SUITE_BASE}/ALL_DONE"
echo "[$(date '+%F %T')] ALL REQUESTED OFFICIAL GENEVAL 4-MODEL PHASES COMPLETE!"
exit 0
}
