#!/usr/bin/env bash
set -eo pipefail

: "${VC_WORKER_HOSTS:?Set VC_WORKER_HOSTS to 4 comma-separated worker hostnames}"
CODE="${REFLECTIVE_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
U15_PY="${REFLECTIVE_PY:-/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python}"
SCORE_PY="${REFLECTIVE_SCORE_PY:-/data/zyd_workspace/bagel-LatentCoT/envs/qwen3vl-score/bin/python}"
ZIMAGE_CORE_SRC="${ZIMAGE_CORE_SRC:-/data/zyd_workspace/zimage-isochronic-correction/src}"
SD35_DEPS="${SD35_DEPS_PATH:-/data/zyd_workspace/bagel-LatentCoT/venvs/sd35-deps}"
PYPATH="${CODE}:${ZIMAGE_CORE_SRC}:${SD35_DEPS}"

CFG="${1:-$CODE/configs/reflective_t2i/z_image.json}"
CKPT="${2:?Usage: run_bench_reflective64.sh <config.json> <corrector_ema.pt> <out_dir> [reuse_base_dir] [extra_args...]}"
OUT="${3:?Usage: run_bench_reflective64.sh <config.json> <corrector_ema.pt> <out_dir> [reuse_base_dir] [extra_args...]}"
REUSE_BASE="${4:-}"
shift $(( $# >= 4 ? 4 : $# )) || true
EXTRA_ARGS=("$@")

LA_ARGS=()
if [ -n "${LOOKAHEAD_STEPS:-}" ]; then
  LA_ARGS=(--lookahead-steps "${LOOKAHEAD_STEPS}")
fi
R2_STATE_ARGS=()
if [ "${STATEFUL_R2:-}" = "1" ]; then
  R2_STATE_ARGS=(--stateful-r2)
elif [ "${STATEFUL_R2:-}" = "0" ]; then
  R2_STATE_ARGS=(--no-stateful-r2)
fi
RUN_KB="${RUN_KEEP_BEST:-1}"
OBS_BACKEND="$("$U15_PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('observer',{}).get('backend',''))" "$CFG" 2>/dev/null || echo "")"
if [ "$OBS_BACKEND" = "bagel_self" ] || [ "$OBS_BACKEND" = "u15_self" ]; then
  REFLECT_PY="$U15_PY"
else
  REFLECT_PY="$SCORE_PY"
fi

IFS="," read -ra HOSTS <<< "$VC_WORKER_HOSTS"

run_all_64() {
  local phase="$1"; shift
  local pybin="$1"; shift
  mkdir -p "$OUT/logs"
  local npids=()
  for nidx in 0 1 2 3; do
    local host="${HOSTS[$nidx]}"
    local cmd_str="source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true; export PYTHONPATH=\"${PYPATH}:\${PYTHONPATH:-}\" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1; pids=(); for l in \$(seq 0 15); do rank=\$(( ${nidx} * 16 + l )); ASCEND_RT_VISIBLE_DEVICES=\$l $pybin $(printf '%q ' "$@") --rank \$rank --world 64 --device npu:0 > \"$OUT/logs/${phase}_r\$(printf '%02d' \$rank).log\" 2>&1 & pids+=(\$!); done; ec=0; for p in \"\${pids[@]}\"; do wait \"\$p\" || ec=1; done; exit \$ec"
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
    echo "ERROR: Phase $phase failed! Check $OUT/logs/${phase}_r*.log" >&2
    exit "$ec"
  fi
}

mkdir -p "$OUT/logs"
REUSE_ARGS=()
if [ -n "$REUSE_BASE" ]; then
  echo "[$(date '+%F %T')] [64-NPU Bench] Reusing deterministic A_native / B_resample / R1-VLM cache from $REUSE_BASE -> $OUT"
  ln -sfn "$(readlink -f "$REUSE_BASE/cases.json")" "$OUT/cases.json"
  ln -sfn "$(readlink -f "$REUSE_BASE/vlm_timing.json")" "$OUT/vlm_timing.json"
  ln -sfn "$(readlink -f "$REUSE_BASE/prefix_shards")" "$OUT/prefix_shards"
  ln -sfn "$(readlink -f "$REUSE_BASE/ref_r1_shards")" "$OUT/ref_r1_shards"
  REUSE_ARGS=(--reuse-baseline-dir "$REUSE_BASE")
else
  echo "[$(date '+%F %T')] [64-NPU Bench] Init cases -> $OUT"
  PYTHONPATH="$PYPATH" "$U15_PY" "$CODE/scripts/bench_reflective64.py" init --out "$OUT"

  echo "[$(date '+%F %T')] [64-NPU Bench] Phase 1/8: Native baseline & p0=0.24 3-step lookahead previews across 64 NPUs..."
  run_all_64 "prefix" "$U15_PY" "$CODE/scripts/bench_reflective64.py" prefix --config "$CFG" --out "$OUT" ${LA_ARGS[@]+"${LA_ARGS[@]}"}

  echo "[$(date '+%F %T')] [64-NPU Bench] Phase 2/8: Compact VLM R1 reflection + VLM timing across 64 NPUs..."
  run_all_64 "ref_r1" "$REFLECT_PY" "$CODE/scripts/bench_reflective64.py" reflect-r1 --config "$CFG" --out "$OUT"
fi

echo "[$(date '+%F %T')] [64-NPU Bench] Phase 3/8: Unified LoRA R1 generation across 64 NPUs..."
run_all_64 "gen_r1" "$U15_PY" "$CODE/scripts/bench_reflective64.py" gen-r1 --config "$CFG" --checkpoint "$CKPT" --out "$OUT" ${REUSE_ARGS[@]+"${REUSE_ARGS[@]}"} ${LA_ARGS[@]+"${LA_ARGS[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "[$(date '+%F %T')] [64-NPU Bench] Phase 4/8: Compact VLM R2 stateful verification across 64 NPUs..."
run_all_64 "ref_r2" "$REFLECT_PY" "$CODE/scripts/bench_reflective64.py" reflect-r2 --config "$CFG" --out "$OUT" ${REUSE_ARGS[@]+"${REUSE_ARGS[@]}"} ${R2_STATE_ARGS[@]+"${R2_STATE_ARGS[@]}"}

echo "[$(date '+%F %T')] [64-NPU Bench] Phase 5/8: Unified LoRA R2 generation across 64 NPUs..."
run_all_64 "gen_r2" "$U15_PY" "$CODE/scripts/bench_reflective64.py" gen-r2 --config "$CFG" --checkpoint "$CKPT" --out "$OUT" ${REUSE_ARGS[@]+"${REUSE_ARGS[@]}"} ${LA_ARGS[@]+"${LA_ARGS[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

if [ "$RUN_KB" != "0" ]; then
  echo "[$(date '+%F %T')] [64-NPU Bench] Phase 6/8: Conservative Pairwise Keep-Best adjudication across 64 NPUs..."
  run_all_64 "keep_best" "$REFLECT_PY" "$CODE/scripts/bench_reflective64.py" keep-best --config "$CFG" --out "$OUT" ${REUSE_ARGS[@]+"${REUSE_ARGS[@]}"}
fi

echo "[$(date '+%F %T')] [64-NPU Bench] Phase 7/8: Single-NPU Peak HBM & synchronized latency calibration..."
if [ ! -f "$OUT/hw_calibration.json" ]; then
  EXTRA_Q=""
  ALL_CAL_ARGS=(${LA_ARGS[@]+"${LA_ARGS[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
  if [ "${#ALL_CAL_ARGS[@]}" -gt 0 ]; then
    EXTRA_Q="$(printf '%q ' "${ALL_CAL_ARGS[@]}")"
  fi
  bash -c "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true; export PYTHONPATH=\"${PYPATH}:\${PYTHONPATH:-}\" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1; ASCEND_RT_VISIBLE_DEVICES=0 $U15_PY \"$CODE/scripts/bench_reflective64.py\" calibrate-hw --config \"$CFG\" --checkpoint \"$CKPT\" --trials 8 --out \"$OUT\" --device npu:0 ${EXTRA_Q} > \"$OUT/logs/hw_cal.log\" 2>&1"
fi

echo "[$(date '+%F %T')] [64-NPU Bench] Phase 8/8: Benchmark scoring + Blind Visual Quality Audit (n=96) across 64 NPUs..."
run_all_64 "score" "$SCORE_PY" "$CODE/scripts/bench_reflective64.py" score-and-audit --out "$OUT" ${REUSE_ARGS[@]+"${REUSE_ARGS[@]}"}

echo "[$(date '+%F %T')] [64-NPU Bench] Merging final summary..."
PYTHONPATH="$PYPATH" "$U15_PY" "$CODE/scripts/bench_reflective64.py" merge --out "$OUT"
touch "$OUT/BENCH_DONE"
echo "[$(date '+%F %T')] [64-NPU Bench] ALL DONE!"
