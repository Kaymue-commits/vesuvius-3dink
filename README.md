# Vesuvius 3D Ink Detection — Crop-Internal Surface Alignment + Official Reader

**3D Ink Detection Prize submission (January 2027 cycle).**
License: MIT. Official reader-v3 checkpoint used **unmodified**. Zero training on any scroll.

---

## Method (fully crop-internal, rules-compliant)

For each ≤2.5 mm CT crop (256³ @ 9 µm):

1. **Structure-tensor surface alignment inside the crop.** Downsample the crop, compute
   the gradient structure tensor, eigen-decompose → the dominant eigenvector is the local
   sheet normal `e_w`; build `e_u, e_v` tangent axes; rotate the crop so the sheet lies
   along the `w` axis. **No segmentation, mesh, or winding information is used** — only the
   crop's own voxels.
2. **Sliding 17-slice 2.5D windows along the depth axis** (stride 2), each robust-normalized
   (1%/99% clip + median/MAD), fed to the **official reader-v3** (allowed checkpoint).
3. **D4 TTA** (4 rotations × mirror) with logit averaging; **forward and reverse** depth
   directions predicted separately (and a max fusion).
4. Depth-window probabilities interpolated back to 3D via inverse rotation.

## Compliance statement

Full rule-by-rule attestation: [COMPLIANCE.md](COMPLIANCE.md) (emailed to the organizers).

| Rule | Status |
|---|---|
| Input = single ≤2.5 mm crop | ✅ 256³ crops only |
| No external segmentation/mesh/winding | ✅ structure tensor computed from crop voxels only |
| Allowed checkpoints only | ✅ official `reader-v3`, unmodified |
| Same weights/settings across all scrolls | ✅ one checkpoint, one config |
| No training on reserved regions / holdout scrolls | ✅ **zero training** — no training data of any kind |
| Code + weights + inference entry public | ✅ this repo + official checkpoint (HF `scrollprize/reader-v3`) |

**Training-region list: none.** This submission performs no training; the only weights are
the official reader-v3 checkpoint.

## Measured results

Evaluation on the public PHerc0841 bench (3 segments, `points_0841_9um.npz`, official
`eval_ink3d.py --mode pred-npz`), using the exact metric set of the prize gate:

| Variant | point AUC | band-max AUC (k=2) | best Dice |
|---|---|---|---|
| reader-v3 alone (Exp-B baseline) | 0.763 | 0.764 | 0.583 |
| **crop-internal + stride 2 + D4 TTA, reverse** | **0.785** | **0.792** | **0.615** |
| forward direction only | 0.595 | 0.574 | 0.447 |

Full gate summary: `tools/exp_c_gate_summary.json`. Depth direction matters strongly
(reverse ≫ forward on this bench) — both directions are predicted and fused.

**Honest limitation:** the gate's readability criteria (≥10 continuous letters) were NOT
met on this bench (`gate_pass: false`; sharpness ratio 0.07–0.09). The pipeline improves
voxel/band AUC over the reader-only baseline but does not yet produce papyrologist-readable
text. We submit the method and code as a measured contribution toward the prize.

## Usage

```bash
# crop-internal inference on a 9 µm OME-Zarr volume with a points file
python tools/crop_internal_infer.py \
  --checkpoint reader-v3.pth \
  --vol9 /path/to/vol9.zarr/0 \
  --points-npz points_0841_9um.npz \
  --out-preds preds.npz --out-preds-fwd preds_fwd.npz --out-preds-rev preds_rev.npz \
  --side 256 --step 160 --stride-w 2 --tta-mode d4 --batch-size 16

# official-style evaluation (band-max AUC, Dice, stroke metrics)
python tools/eval_exp_c_gate.py
```

Requirements: PyTorch (CUDA/ROCm), zarr, `koine_machines` (official inference bundle loader).

## Provenance

- Volume/points: official Vesuvius Challenge open-data (PHerc0841 public bench).
- Checkpoint: official `scrollprize/reader-v3`.
- Companion submission (per-scroll calibration toolkit + iterative self-training protocol):
  https://github.com/Kaymue-commits/vesuvius-autocalib
