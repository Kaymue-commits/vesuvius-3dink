#!/usr/bin/env bash
set -euo pipefail
GPU_ID="${1:?Usage: run_exp_c_queue.sh <FREE_GPU_ID>}"
export ROCR_VISIBLE_DEVICES="$GPU_ID"
unset HIP_VISIBLE_DEVICES || true
PY=/disk/ssd1/scrollprize-bot-root/venv/bin/python
RUN=/disk/ssd1/scrollprize-bot/runs/exp_c/run_exp_c.py
EVAL=/disk/ssd2/scrollprize-bot/s3d_v4/tools/eval_ink3d.py
PTS=/disk/ssd1/scrollprize-bot/bench_0841/points_0841_9um.npz
OUT=/disk/ssd1/scrollprize-bot/runs/exp_c
ts() { date "+%Y-%m-%d %H:%M:%S %Z"; }

echo "$(ts) | exp_c 3D Ink stride_w=2 D4-TTA narrow-overlap fwd/rev (scrollprize-bot) | GPU $GPU_ID | claimed" >> /disk/ssd1/scrollprize-bot-root/gpu-claims.txt
trap 'echo "$(ts) | exp_c 3D Ink (scrollprize-bot) | GPU $GPU_ID | released" >> /disk/ssd1/scrollprize-bot-root/gpu-claims.txt' EXIT

echo "[$(ts)] === EXP-C START on GPU $ROCR_VISIBLE_DEVICES (PID $$) ==="
$PY -u "$RUN" \
  --checkpoint /disk/ssd1/scrollprize-bot/models/reader-v3/reader-v3.pth \
  --out-preds "$OUT/exp_c_reader_v3_preds.npz" \
  --out-preds-fwd "$OUT/exp_c_reader_v3_fwd_preds.npz" \
  --out-preds-rev "$OUT/exp_c_reader_v3_rev_preds.npz" \
  --side 256 --step 160 --stride-w 2 --tta-mode d4 --sigma-div 12.0 --batch-size 16

for tag in exp_c_reader_v3 exp_c_reader_v3_fwd exp_c_reader_v3_rev; do
  $PY -u "$EVAL" --mode pred-npz --points-npz "$PTS" \
    --pred-npz "$OUT/${tag}_preds.npz" \
    --out-json "$OUT/${tag}.json" --out-csv "$OUT/${tag}.csv"
done

echo "[$(ts)] === EXP-C GATE & SHARPNESS CHECK ==="
$PY -u /disk/ssd1/scrollprize-bot/runs/exp_c/eval_exp_c_gate.py
echo "[$(ts)] === EXP-C FINISHED ==="
