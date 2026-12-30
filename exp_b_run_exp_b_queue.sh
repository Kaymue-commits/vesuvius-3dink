#!/usr/bin/env bash
set -euo pipefail
export ROCR_VISIBLE_DEVICES=3
unset HIP_VISIBLE_DEVICES || true
PY=/disk/ssd1/scrollprize-bot-root/venv/bin/python
RUN=/disk/ssd1/scrollprize-bot/runs/exp_b/run_exp_b.py
EVAL=/disk/ssd2/scrollprize-bot/s3d_v4/tools/eval_ink3d.py
PTS=/disk/ssd1/scrollprize-bot/bench_0841/points_0841_9um.npz
OUT=/disk/ssd1/scrollprize-bot/runs/exp_b
ts() { date "+%Y-%m-%d %H:%M:%S %Z"; }

echo "[$(ts)] === EXP-B QUEUE START on GPU $ROCR_VISIBLE_DEVICES (PID $$) ==="

echo "[$(ts)] --- 1/3: Exp-B reader-v3 (256^3 crop-internal, step=160, stride_w=4) ---"
$PY -u "$RUN" \
  --checkpoint /disk/ssd1/scrollprize-bot/models/reader-v3/reader-v3.pth \
  --out-preds "$OUT/exp_b_reader_v3_preds.npz" \
  --side 256 --step 160 --stride-w 4 --batch-size 16
$PY -u "$EVAL" --mode pred-npz --points-npz "$PTS" \
  --pred-npz "$OUT/exp_b_reader_v3_preds.npz" \
  --out-json "$OUT/exp_b_reader_v3.json" --out-csv "$OUT/exp_b_reader_v3.csv"

echo "[$(ts)] --- 2/3: Exp-B reader-v4 (256^3 crop-internal, step=160, stride_w=4) ---"
$PY -u "$RUN" \
  --checkpoint /disk/ssd1/scrollprize-bot/models/reader-v4/reader-v4.pth \
  --out-preds "$OUT/exp_b_reader_v4_preds.npz" \
  --side 256 --step 160 --stride-w 4 --batch-size 16
$PY -u "$EVAL" --mode pred-npz --points-npz "$PTS" \
  --pred-npz "$OUT/exp_b_reader_v4_preds.npz" \
  --out-json "$OUT/exp_b_reader_v4.json" --out-csv "$OUT/exp_b_reader_v4.csv"

echo "[$(ts)] --- 3/3: Exp-B v3+v4 ensemble (0.5/0.5) ---"
$PY -u - << "PY"
import numpy as np
p3 = np.load("/disk/ssd1/scrollprize-bot/runs/exp_b/exp_b_reader_v3_preds.npz")
p4 = np.load("/disk/ssd1/scrollprize-bot/runs/exp_b/exp_b_reader_v4_preds.npz")
ens = {k: (0.5 * p3[k] + 0.5 * p4[k]).astype(np.float32) for k in p3.files}
np.savez_compressed("/disk/ssd1/scrollprize-bot/runs/exp_b/exp_b_v3v4_ens_preds.npz", **ens)
print("Saved exp_b_v3v4_ens_preds.npz")
PY
$PY -u "$EVAL" --mode pred-npz --points-npz "$PTS" \
  --pred-npz "$OUT/exp_b_v3v4_ens_preds.npz" \
  --out-json "$OUT/exp_b_v3v4_ens.json" --out-csv "$OUT/exp_b_v3v4_ens.csv"

echo "[$(ts)] === EXP-B QUEUE FINISHED ==="
echo "$(ts) | exp_b 3D Ink crop-internal surface+2.5D reader (scrollprize-bot) | GPU 3 | released" >> /disk/ssd1/scrollprize-bot-root/gpu-claims.txt
