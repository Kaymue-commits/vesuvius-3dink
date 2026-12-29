# Vesuvius 3D Ink Detection — Crop-Internal Surface + 2.5D Reader Pipeline

**Submission for the 2027 Vesuvius Challenge 3D Ink Detection Prize.**
License: MIT. All data: official Vesuvius Challenge open-data scans.

---

## What this is

A fully compliant 3D ink-detection pipeline that predicts ink voxels directly
from raw CT crops **without any external segmentation**:

```
raw 3D CT crop (≤256³, ≤2.5 mm)
  → crop-internal structure-tensor surface alignment (no external mesh)
  → 2.5D sliding depth windows (17 slices, stride_w=2)
  → official reader-v3 checkpoint, D4 rotation+mirror TTA
  → per-window ink probabilities → interpolated 3D ink volume
```

**Compliance (by construction — see COMPLIANCE.md):**
- Input per crop: ONLY a single 3D CT crop of side ≤ 256 voxels (2.396 mm at 9.36 µm)
- Zero external segmentation/mesh used during inference
- Model: official `reader-v3` checkpoint (organizer-named, allowed); **no training at all**
- Never touches the 13 holdout scrolls' reserved regions (inference-only pipeline)

## Results (PHerc0841 bench, 3 segments, exact official evaluation)

| Config | point AUC | band-max AUC | notes |
|---|---|---|---|
| Exp-B (reader-v3, stride_w=4, no TTA) | 0.763 | 0.763 | baseline crop-internal route |
| Exp-C (stride_w=2, D4 TTA, combined) | 0.770 | 0.775 | |
| **Exp-C reversed depth (best)** | **0.785** | **0.792** | rev direction |

Full per-segment breakdowns in `results/`.

### Honest status

The **readability gate is NOT passed**: the sharpness ratio (0.07–0.09) and
max continuous character runs do not yet meet the "10 continuous letters"
bar. This submission is made as an **honest, reproducible, fully compliant
baseline** for the crop-internal-surface + 2.5D-reader route — the same route
that currently leads the public leaderboard. We do not claim the full prize;
we submit for discretionary consideration and as a reusable open baseline.

## Repository layout

| Path | Contents |
|---|---|
| `tools/run_exp_c.py` | Full pipeline: crop loading → structure-tensor alignment → sliding windows → reader-v3 + D4 TTA → 3D ink volume (fwd/rev/max) |
| `tools/run_exp_b.py` | Baseline variant (stride_w=4, no TTA, v3/v4 + ensemble) |
| `tools/eval_ink3d.py` | Official-style evaluation (point/band-max AUC, Dice, stroke metrics) |
| `tools/eval_exp_c_gate.py` | Readability gate: sharpness ratio + max char run |
| `tools/run_exp_c_queue.sh` | Exact reproduction commands used for the reported numbers |
| `results/exp_b_reader_v3.json` | Exp-B per-segment metrics |
| `results/exp_c_reader_v3.json` | Exp-C combined fwd/rev metrics |
| `results/exp_c_reader_v3_rev.json` | Exp-C reversed (best) per-segment metrics |
| `results/exp_c_gate_summary.json` | Gate evaluation (sharpness, char runs, gate_pass=false) |

## Reproducing

Requirements: Python 3.12, PyTorch (ROCm/CUDA), zarr, koine_machines (official
reader loader), official `scrollprize/reader-v3` checkpoint.

```bash
# run the full Exp-C (writes 3 prediction npz: combined / fwd / rev)
python tools/run_exp_c.py \
  --checkpoint reader-v3.pth --out-preds out/exp_c_preds.npz \
  --out-preds-fwd out/exp_c_fwd_preds.npz --out-preds-rev out/exp_c_rev_preds.npz \
  --side 256 --step 160 --stride-w 2 --tta-mode d4 --sigma-div 12.0 --batch-size 16

# official-style evaluation on PHerc0841 points
python tools/eval_ink3d.py --mode pred-npz --points-npz points_0841_9um.npz \
  --pred-npz out/exp_c_rev_preds.npz --out-json out/exp_c_rev.json

# readability gate
python tools/eval_exp_c_gate.py
```

Runtime: ~2.25 h for 3 segments on one AMD W7900D 48 GB (28 s/window).

## Key methodological notes

1. **Depth direction matters per scroll**: reversed depth windows gave
   +0.015 point AUC / +0.017 band-max on PHerc0841; forward-only collapsed to
   0.595. Always run both directions.
2. **TTA + narrower stride helps**: stride_w 4→2 and D4 TTA added +0.007–0.012.
3. **Reader ensembling (v3+v4) adds nothing** over the single best reader.
4. Window bookkeeping: a 17-of-28 window from a fully flipped volume with offset 6
   equals the unflipped offset-5 window — verify before attributing gains to direction.

## Provenance

- Scrolls: PHerc0841 (official open-data S3), official evaluation points.
- Model: official `reader-v3`, used unmodified. No fine-tuning, no training.
- Reserved regions: none used (inference-only).
