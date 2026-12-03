#!/usr/bin/env bash
set -euo pipefail

export VC_WORKER_HOSTS="${VC_WORKER_HOSTS:-ma-job-7e07d583-156c-453e-bda1-673bc7b76d16-vj-0-worker-0.ma-job-7e07d583-156c-453e-bda1-673bc7b76d16,ma-job-7e07d583-156c-453e-bda1-673bc7b76d16-vj-1-worker-0.ma-job-7e07d583-156c-453e-bda1-673bc7b76d16,ma-job-7e07d583-156c-453e-bda1-673bc7b76d16-vj-2-worker-0.ma-job-7e07d583-156c-453e-bda1-673bc7b76d16,ma-job-7e07d583-156c-453e-bda1-673bc7b76d16-vj-3-worker-0.ma-job-7e07d583-156c-453e-bda1-673bc7b76d16}"
CODE="/data/zyd_workspace/bagel-LatentCoT/code/bagel-loop-layer-NPU"
U15_PY="/data/zyd_workspace/bagel-LatentCoT/venvs/u15-NPU/bin/python"
SCORE_PY="/data/zyd_workspace/bagel-LatentCoT/envs/qwen3vl-score/bin/python"
PYPATH="${CODE}:/data/zyd_workspace/zimage-isochronic-correction/src:/data/zyd_workspace/bagel-LatentCoT/venvs/sd35-deps"

CFG="${1:-$CODE/configs/reflective_t2i/z_image.json}"
CKPT="${2:-/data/zyd_workspace/outputs/zimage_rslora_1ep_20261202/step_009375/corrector_ema.pt}"
OUT="${3:-/data/zyd_workspace/outputs/bench_zimage_lora_1ep_20261202}"
REUSE_BASE="${4:-}"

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
  ln -sfn "$REUSE_BASE/cases.json" "$OUT/cases.json"
  ln -sfn "$REUSE_BASE/vlm_timing.json" "$OUT/vlm_timing.json"
  ln -sfn "$REUSE_BASE/prefix_shards" "$OUT/prefix_shards"
  ln -sfn "$REUSE_BASE/ref_r1_shards" "$OUT/ref_r1_shards"
  REUSE_ARGS=(--reuse-baseline-dir "$REUSE_BASE")
else
  echo "[$(date '+%F %T')] [64-NPU Bench] Init cases -> $OUT"
  PYTHONPATH="$PYPATH" "$U15_PY" "$CODE/scripts/bench_reflective64.py" init --out "$OUT"

  echo "[$(date '+%F %T')] [64-NPU Bench] Phase 1/7: Native baseline & p0=0.24 lookahead previews across 64 NPUs..."
  run_all_64 "prefix" "$U15_PY" "$CODE/scripts/bench_reflective64.py" prefix --config "$CFG" --out "$OUT"

  echo "[$(date '+%F %T')] [64-NPU Bench] Phase 2/7: Compact VLM R1 reflection + VLM timing across 64 NPUs..."
  run_all_64 "ref_r1" "$SCORE_PY" "$CODE/scripts/bench_reflective64.py" reflect-r1 --config "$CFG" --out "$OUT"
fi

echo "[$(date '+%F %T')] [64-NPU Bench] Phase 3/7: Unified LoRA R1 generation across 64 NPUs..."
run_all_64 "gen_r1" "$U15_PY" "$CODE/scripts/bench_reflective64.py" gen-r1 --config "$CFG" --checkpoint "$CKPT" --out "$OUT" "${REUSE_ARGS[@]}"

echo "[$(date '+%F %T')] [64-NPU Bench] Phase 4/7: Compact VLM R2 verification across 64 NPUs..."
run_all_64 "ref_r2" "$SCORE_PY" "$CODE/scripts/bench_reflective64.py" reflect-r2 --config "$CFG" --out "$OUT" "${REUSE_ARGS[@]}"

echo "[$(date '+%F %T')] [64-NPU Bench] Phase 5/7: Unified LoRA R2 generation across 64 NPUs..."
run_all_64 "gen_r2" "$U15_PY" "$CODE/scripts/bench_reflective64.py" gen-r2 --config "$CFG" --checkpoint "$CKPT" --out "$OUT" "${REUSE_ARGS[@]}"

echo "[$(date '+%F %T')] [64-NPU Bench] Phase 6/7: Single-NPU Peak HBM & synchronized latency calibration..."
if [ ! -f "$OUT/hw_calibration.json" ]; then
  bash -c "source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true; export PYTHONPATH=\"${PYPATH}:\${PYTHONPATH:-}\" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1; ASCEND_RT_VISIBLE_DEVICES=0 $U15_PY \"$CODE/scripts/bench_reflective64.py\" calibrate-hw --config \"$CFG\" --checkpoint \"$CKPT\" --trials 8 --out \"$OUT\" --device npu:0 > \"$OUT/logs/hw_cal.log\" 2>&1"
fi

echo "[$(date '+%F %T')] [64-NPU Bench] Phase 7/7: Benchmark scoring + Blind Visual Quality Audit (n=96) across 64 NPUs..."
run_all_64 "score" "$SCORE_PY" "$CODE/scripts/bench_reflective64.py" score-and-audit --out "$OUT" "${REUSE_ARGS[@]}"

echo "[$(date '+%F %T')] [64-NPU Bench] Merging final summary..."
PYTHONPATH="$PYPATH" "$U15_PY" "$CODE/scripts/bench_reflective64.py" merge --out "$OUT"
touch "$OUT/BENCH_DONE"
echo "[$(date '+%F %T')] [64-NPU Bench] ALL DONE!"
