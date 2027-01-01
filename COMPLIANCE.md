# Compliance Statement — 3D Ink Detection Prize

Submission: Kan Jin (individual), January 2027 cycle.
Repository: https://github.com/Kaymue-commits/vesuvius-3dink (default method, `tools/crop_internal_infer.py`).

## Rule-by-rule attestation

| Prize rule | Status | Evidence |
|---|---|---|
| Input per inference = a single CT crop of ≤ 2.5 mm side | ✅ | 256³ voxels @ 9.362 µm = 2.397 mm (`--side 256`) |
| Detect ink directly in the 3D volume, no segmentation dependency | ✅ | Surface normal estimated from the crop's own gradient structure tensor; no mesh, no winding, no external segmentation at any stage |
| One method, unchanged for every scroll | ✅ | Single checkpoint (official reader-v3), single config (`--stride-w 2 --tta-mode d4`), no per-scroll parameters |
| Allowed checkpoints only | ✅ | Official `scrollprize/reader-v3`, **unmodified** — no fine-tuning, no weight edits of any kind |
| No training on the 13 Grand Prize scrolls' reserved (highest third) regions | ✅ | **Zero training of any kind.** Training-region list: **none**. The pipeline is inference-only |
| No holdout-scroll data used for development | ✅ | Method development and the fwd/rev fusion choice used the PHerc0841 public bench only (`bench_0841/`); PHerc0009B was used only in the v1 entry (superseded) and never in v2 development |
| Code, weights, inference entry public | ✅ | This repo (MIT); official checkpoint is public on HuggingFace `scrollprize/reader-v3`; entry command in README |
| Same evaluation protocol as the organizers | ✅ | Official `eval_ink3d.py --mode pred-npz` (villa repo) on `points_0841_9um.npz` |

## Measured results (PHerc0841 public bench, 3 segments)

| Variant | point AUC | band-max AUC | best Dice (band-max) |
|---|---|---|---|
| crop-internal + reader-v3, reverse direction (**submitted default**) | 0.785 | **0.792** | 0.624 |
| forward/reverse logit blend sweep (w ∈ {0.5..1.0}, step 0.05) | best at w=1.0 | — | — |
| forward-only | 0.595 | 0.574 | — |
| fwd/rev rank-normalized blend | ≤ 0.784 | ≤ 0.793 | 0.626 |

The fusion sweep (`exp_c/fusion_sweep.json` on the dev server, reproduced by
`tools/crop_internal_infer.py` flags) confirms pure-reverse is optimal; no
tuning was performed on any held-out scroll.

## Honest status

The readability gate (≥ 10 continuous legible letters) is **not** met by this
method on the public bench. We submit it as a reproducible, fully compliant
baseline with honest negative results documented alongside positive ones.

## Development-data disclosure

- Method design, TTA choice, stride, and fusion weights: chosen on PHerc0841 public bench only.
- The iterative fine-tuned checkpoints referenced in the companion repo
  (vesuvius-autocalib) are **not** used in this submission; the submitted model
  is the unmodified official reader-v3.
- No contact with reserved/held-out regions of any Grand Prize scroll.

Kan Jin, 2027-01-02
