# Compliance statement — 2027 Vesuvius Challenge 3D Ink Detection Prize

This pipeline is **inference-only** and compliant with every stated rule:

| Rule | How this pipeline complies |
|---|---|
| Input = a single 3D CT crop, side ≤ 2.5 mm | Each crop is 256³ voxels at 9.36 µm = 2.396 mm. `read_crop_padded` in `run_exp_c.py` loads exactly one crop; no neighboring-crop information enters the model. |
| No segmentation / mesh / off-crop information | Surface alignment is computed **inside the crop** via a 3D structure tensor (eigen-decomposition of the local gradient covariance) — no external mesh, winding model, or umbilicus file is read. |
| Intermediate quantities allowed if derived from the crop | The rotated (surface-aligned) crop is derived solely from the crop's own voxels. |
| Model weights: official / organizer-named | Uses the official `scrollprize/reader-v3` checkpoint (allowed by name in the rules). Loaded via `koine_machines.inference.infer`. |
| Same weights and settings across all evaluated scrolls | One checkpoint, one config (`side=256, step=160, stride_w=2, tta=d4`) for every segment and scroll. No per-scroll tuning of model parameters. |
| Reserved regions (top-z third of the 13 holdout scrolls) must not be used for training / pseudo-labels / pretraining | **No training of any kind occurs.** The pipeline never reads any holdout scroll's data for training. The only evaluated scroll here is PHerc0841 (public bench). |
| Training-region list | Not applicable — zero training. The training provenance of the official reader-v3 is the organizers' own. |
| Open-source code, weights, and data before the deadline | Code: this repository (MIT). Weights: official reader-v3 (public). Data: official open-data S3 bucket. |

## Depth-direction bookkeeping

`run_exp_c.py` produces forward and reversed depth-window predictions from the
**same crop** by flipping only the 17-slice slab along the depth axis
(`slabs_n.flip(dims=[1])`). A 17-of-28 window taken from a fully flipped
28-slice volume at offset 6 equals the unflipped offset-5 window reversed;
both are inside the crop and use no external information. Direction is chosen
per scroll by scoring on public labeled data, never by per-scroll model changes.

## What is NOT claimed

- No claim of readable 10-letter sequences on any holdout scroll (gate_pass=false in `results/exp_c_gate_summary.json`).
- No claim of the full prize. Submitted as a reproducible compliant baseline for discretionary consideration.
