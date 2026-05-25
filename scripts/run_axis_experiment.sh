#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/root/mixtral-offloading"
LOG_DIR="/root/autodl-tmp/mixtral-offloading-logs"
TRACE_PATH="$LOG_DIR/routing_trace_large.jsonl"
SWEEP_PATH="$LOG_DIR/sim_results_ablation.csv"
SUMMARY_PATH="$LOG_DIR/analysis_summary.txt"
FIG_DIR="$LOG_DIR/figures"
PROMPT_FILE_DEFAULT="$ROOT_DIR/experiments/prompts_small.txt"
MAX_NEW_TOKENS_DEFAULT="128"

PROMPT_FILE="${PROMPT_FILE:-$PROMPT_FILE_DEFAULT}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-$MAX_NEW_TOKENS_DEFAULT}"
TB_BUDGET="${TB_BUDGET:-100.0}"

mkdir -p "$LOG_DIR" "$FIG_DIR"

rm -f "$TRACE_PATH" "$SWEEP_PATH" "$SUMMARY_PATH"
rm -f "$FIG_DIR"/*.png 2>/dev/null || true

export ENABLE_ROUTING_LOG=1
export ROUTING_LOG_PATH="$TRACE_PATH"
export ROUTING_LOG_FILE_MODE=a

if [[ -f /root/venvs/mixtral2/bin/activate ]]; then
  source /root/venvs/mixtral2/bin/activate
fi

cd "$ROOT_DIR"

echo "[Run] Generating routing trace from prompts: $PROMPT_FILE"
python notebooks/demo.py \
  --prompt-file "$PROMPT_FILE" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --output-dir "$LOG_DIR" \
  --overwrite-log

if [[ ! -f "$TRACE_PATH" ]]; then
  echo "[Error] routing trace not found: $TRACE_PATH"
  exit 1
fi

echo "[Info] routing trace line count:"
wc -l "$TRACE_PATH"

echo "[Info] routing trace size:"
ls -lh "$TRACE_PATH"

trace_size_bytes=$(stat -c%s "$TRACE_PATH")
if (( trace_size_bytes > 1073741824 )); then
  echo "[Error] routing trace exceeds 1GB (${trace_size_bytes} bytes). Stop to protect disk space."
  exit 1
fi

first=1
for token_chunk_size in 1 2 4 8; do
  for layer_group_size in 1 2 4 8; do
    tmp_csv="$LOG_DIR/sim_tmp_t${token_chunk_size}_l${layer_group_size}.csv"
    python scripts/simulate_axis_scheduling.py \
      --trace-path "$TRACE_PATH" \
      --output-path "$tmp_csv" \
      --cache-capacities 8,16,32,64 \
      --token-chunk-size "$token_chunk_size" \
      --layer-group-size "$layer_group_size" \
      --tbt-budget "$TB_BUDGET" \
      --history-top-m 2 \
      --adaptive-cache-alpha 1.0 \
      --adaptive-cache-beta 1.0 \
      --random-seed 42

    if [[ $first -eq 1 ]]; then
      cat "$tmp_csv" > "$SWEEP_PATH"
      first=0
    else
      tail -n +2 "$tmp_csv" >> "$SWEEP_PATH"
    fi
    rm -f "$tmp_csv"
  done
done

python scripts/analyze_sim_results.py \
  --input-path "$SWEEP_PATH" \
  --output-summary "$SUMMARY_PATH" \
  --fig-dir "$FIG_DIR"

echo "[Done] sweep csv: $SWEEP_PATH"
echo "[Done] summary: $SUMMARY_PATH"
echo "[Done] figures dir: $FIG_DIR"
