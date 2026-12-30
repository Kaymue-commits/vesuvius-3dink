#!/usr/bin/env bash
set -euo pipefail
GPU_ID="${1:-3}"
export ROCR_VISIBLE_DEVICES="$GPU_ID"
unset HIP_VISIBLE_DEVICES || true
PY=/disk/ssd1/scrollprize-bot-root/venv/bin/python
RUN=/disk/ssd1/scrollprize-bot/runs/exp_c/run_exp_c.py
EVAL=/disk/ssd2/scrollprize-bot/s3d_v4/tools/eval_ink3d.py
PTS=/disk/ssd1/scrollprize-bot/bench_0841/points_0841_9um.npz
OUT=/disk/ssd1/scrollprize-bot/runs/exp_d
M=/disk/ssd1/scrollprize-bot/models
ts() { date "+%Y-%m-%d %H:%M:%S %Z"; }
echo "$(ts) | exp_d multi-reader rev ensemble (scrollprize-bot) | GPU $GPU_ID | claimed" >> /disk/ssd1/scrollprize-bot-root/gpu-claims.txt
trap 'echo "$(ts) | exp_d multi-reader (scrollprize-bot) | GPU $GPU_ID | released" >> /disk/ssd1/scrollprize-bot-root/gpu-claims.txt' EXIT

for pair in "reader-v4 reader-v4.pth" "ink_9um step-075000.pth"; do
  set -- $pair
  TAG=$1; CK=$2
  echo "[$(ts)] === $TAG rev on GPU $ROCR_VISIBLE_DEVICES ==="
  $PY -u "$RUN" --checkpoint "$M/$1/$2" \
    --out-preds "$OUT/${TAG}_max_preds.npz" \
    --out-preds-fwd "$OUT/${TAG}_fwd_preds.npz" \
    --out-preds-rev "$OUT/${TAG}_rev_preds.npz" \
    --side 256 --step 160 --stride-w 2 --tta-mode d4 --sigma-div 12.0 --batch-size 16
  $PY -u "$EVAL" --mode pred-npz --points-npz "$PTS" \
    --pred-npz "$OUT/${TAG}_rev_preds.npz" \
    --out-json "$OUT/${TAG}_rev.json" --out-csv "$OUT/${TAG}_rev.csv"
done
echo "[$(ts)] === MULTI-READER DONE ==="
