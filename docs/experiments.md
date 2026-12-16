# Experiments

Details behind the results in the [README](../README.md): setup, per-seed results, ablation, cost, every option tried,
and the commands to reproduce them. The raw result of every run is in [`results/`](../results).

- [Setup](#setup)
- [Construction-PPE](#construction-ppe)
- [African Wildlife](#african-wildlife)
- [Objects left without a positive](#objects-left-without-a-positive)
- [Ablation](#ablation)
- [Cost](#cost)
- [Options tried](#options-tried)
- [Limitations](#limitations)
- [Reproducing](#reproducing)

## Setup

| Item | Value |
|---|---|
| Datasets | [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe): 800 training and 200 validation images, 12 classes, 2961 validation objects. [African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife): 1027 training and 220 validation images, 4 classes, 388 validation objects |
| Models | YOLO11n and YOLOv8n, from COCO-pretrained weights |
| Training | 30 epochs, input 416 × 416, batch 16, Ultralytics defaults otherwise, `deterministic=True` |
| Hardware | CPU (4 cores) |
| Reported values | validation metrics of `best.pt` at the end of training; mean ± standard deviation over seeds |

**Object size.** Sizes are measured on the network input: the image is resized so that its longer side is 416 px,
then padded to 416 × 416, and the boxes are scaled with it. An object is **small** when the longer side of its box is
under 16 px there.

| Validation set | Small (< 16 px) | 16–64 px | ≥ 64 px | Median longer side |
|---|---|---|---|---|
| Construction-PPE | 913 (31%) | 1455 (49%) | 593 (20%) | 29 px |
| African Wildlife | 0 | 37 (10%) | 351 (90%) | 184 px |

## Construction-PPE

| Model | Assigner | Seeds | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| YOLO11n | TAL (Ultralytics default) | 3 | 0.669 ± 0.002 | **0.456** ± 0.001 | **0.850** | 0.613 |
| YOLO11n | LADA (paper) | 1 | 0.658 | 0.431 | 0.818 | 0.601 |
| YOLO11n | **LADA+** | 3 | **0.680** ± 0.003 | **0.456** ± 0.000 | 0.826 | **0.626** |
| YOLOv8n | TAL (Ultralytics default) | 2 | 0.671 ± 0.004 | 0.454 ± 0.004 | **0.828** | 0.615 |
| YOLOv8n | **LADA+** | 2 | **0.683** ± 0.002 | **0.455** ± 0.003 | 0.823 | **0.632** |

Paired by seed, LADA+ minus TAL in percentage points:

| Model | mAP50 | mAP50-95 | Recall | Precision |
|---|---|---|---|---|
| YOLO11n (seeds 0, 1, 2) | +1.28, +1.30, +0.85 | −0.15, −0.10, −0.02 | −1.36, +2.50, +2.67 | +3.13, −3.58, −6.68 |
| YOLOv8n (seeds 0, 1) | +1.30, +1.01 | +0.16, −0.05 | +2.07, +1.38 | −2.45, +1.33 |

- **mAP50:** LADA+ is higher in all 5 paired runs, by 0.9 to 1.3 points, more than the spread between seeds.
- **mAP50-95:** within ±0.2 points of TAL.
- **Precision and recall:** measured at a single confidence threshold; they vary a lot between seeds.

<img src="../assets/results.png" width="760" alt="Validation mAP50 and mAP50-95 per epoch for TAL, LADA (paper) and LADA+, YOLO11n on Construction-PPE">

*Validation mAP after every epoch. LADA+'s mean mAP50 is at or above TAL's in every epoch; in mAP50-95 the two stay
within 0.6 points of each other. LADA (paper) is below both in all but one epoch.*

## African Wildlife

YOLO11n:

| Assigner | Seeds | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| TAL (Ultralytics default) | 4 | **0.944** ± 0.007 | **0.771** ± 0.008 | 0.934 | 0.881 |
| **LADA+** | 4 | 0.934 ± 0.006 | 0.765 ± 0.005 | 0.935 | 0.873 |
| LADA+ with `reg_weight=3` | 4 | 0.942 ± 0.011 | **0.771** ± 0.008 | **0.947** | **0.884** |

- **LADA+ is below TAL** by 1.0 point in mAP50 (in all 4 paired seeds) and 0.6 in mAP50-95 (in 2 of 4). The spread
  between seeds is large: TAL's mAP50-95 ranges from 0.764 to 0.782.
- **Why:** LADA+'s per-object guarantee and small-object enlargement have nothing to do here, because TAL already gives
  every animal positives. LADA+ gives these objects about as many positives as TAL, from the same grid levels; what
  differs is the cost that ranks the candidates.
- **`reg_weight=3`:** doubling the weight of the box (GIoU) term in that cost brings LADA+ level with TAL, and above
  default LADA+ in 3 of 4 seeds in both metrics.

## Objects left without a positive

An object without a positive is trained as background. An object whose positives all have a class target of zero gets
no box loss either, because Ultralytics weights the box loss by the class target. The table counts both on the 200
Construction-PPE validation images. All three assigners are applied to the predictions of the same YOLO11n at the end
of its training (TAL, seed 0); counts during training were not measured.

| Assigner | Objects with no positive | of which small (< 16 px) | Objects with zero loss weight | Positives per object |
|---|---|---|---|---|
| TAL | 207 (7.0%) | 201 of 913 | 224 (7.6%) | 6.69 |
| LADA (paper) | 425 (14.4%) | 410 of 913 | 425 (14.4%) | 4.10 |
| **LADA+** | **1 (0.03%)** | **1 of 913** | **136 (4.6%)** | 6.06 |

<img src="../assets/assignment_comparison.jpg" width="560" alt="Positives of TAL, LADA and LADA+ on one image">

*Positive anchor points of each assigner on one validation image, colored by object. Red crossed boxes are objects
without a positive: 13 of 37 for TAL, 25 for LADA, 0 for LADA+. Image: Ultralytics Construction-PPE dataset
(CC BY 4.0), cropped and annotated.*

The per-object guarantee does not help on its own. Added to TAL, it rescued only 2 of the 207 objects TAL loses: TAL
gives an anchor point whose predicted box does not overlap the object an alignment value of zero, so such an object
has no candidate to keep. In LADA+ it works because CLA ranks candidates even before their boxes overlap the object.

<img src="../assets/lada_plus_stages.jpg" width="760" alt="LADA+ selection stages, one row per grid level">

*LADA+ selection stages on one validation image, one row per grid level. Each color is one labeled object; the dots
are its candidate anchor points at each stage.*

## Ablation

Each LADA+ change switched off in turn (YOLO11n on Construction-PPE, seed 0, one run each):

| Variant | mAP50 | mAP50-95 |
|---|---|---|
| LADA+ | 0.679 | 0.456 |
| without the TAL class target (IoU target instead) | 0.660 | 0.438 |
| without the per-object guarantee | 0.669 | 0.452 |
| without the 24 px enlargement | 0.679 | 0.453 |
| LADA (paper) | 0.658 | 0.431 |
| TAL | 0.667 | 0.458 |

- **Class target:** the largest single effect, 1.9 points of mAP50 and 1.8 of mAP50-95.
- **Per-object guarantee:** carries the mAP50 gain over TAL.
- **24 px enlargement:** no measurable effect here, because the guarantee already covers small objects.

Single runs: differences below about 0.3 points are within noise.

## Cost

- **Training time:** the same within noise: 32.8 (TAL) and 33.3 (LADA+) minutes per YOLO11n run on Construction-PPE.
- **Assigner call:** 1.8 ms (TAL) and 2.5 ms (LADA+) per image at batch size 1 on CPU, small next to the forward and
  backward pass.
- **Inference:** unchanged; the assigner is only used in training.

## Options tried

Each option was first trained once with YOLO11n on Construction-PPE (seed 0) and compared with LADA+ (0.679 / 0.456):

| Option | Idea | mAP50 | mAP50-95 |
|---|---|---|---|
| `select="dynamic_k"` | positives per object = sum of its 10 best IoUs ([OTA](https://arxiv.org/abs/2103.14259), [YOLOX](https://arxiv.org/abs/2107.08430)) | **0.684** | **0.459** |
| `select="dynamic_k", dk_min=3` | the same, with at least 3 positives | 0.678 | 0.457 |
| `box_floor=0.1` | box loss weight of a positive at least 0.1 ([DDOD](https://arxiv.org/abs/2107.02963)) | 0.683 | 0.456 |
| `dynamic_k` and `box_floor=0.1` | both | 0.675 | 0.455 |
| `reg_weight=3` | GIoU term of CLA weighted 3 instead of 1.5 | 0.678 | 0.453 |
| `cls_cost="soft"` | soft class cost in CLA ([RTMDet](https://arxiv.org/abs/2212.07784)) | 0.677 | 0.450 |
| `c2k=13, c3k=30` | more candidates per level and overall | 0.673 | 0.450 |
| `prior_epochs=5` | IoU prior for the first 5 epochs, fading out (as in TOOD and [PP-YOLOE](https://arxiv.org/abs/2203.16250)) | 0.679 | 0.448 |
| `cls_loss="vfl"` | varifocal class loss ([VFNet](https://arxiv.org/abs/2008.13367)) | 0.527 | 0.353 |
| `cls_loss="qfl"` | quality focal class loss ([GFL](https://arxiv.org/abs/2006.04388)) | stopped at epoch 18 (0.367 mAP50-95 vs 0.429) | |

`dynamic_k` (best in this screen) and `reg_weight=3` (tried for the African Wildlife gap) were trained with more seeds:

| Setting | TAL | LADA+ | `dynamic_k` | `reg_weight=3` |
|---|---|---|---|---|
| Construction-PPE, YOLO11n, 3 seeds | 0.669 / 0.456 | 0.680 / 0.456 | **0.681** / **0.459** | **0.681** / 0.457 |
| Construction-PPE, YOLOv8n, 2 seeds | 0.671 / 0.454 | **0.683** / 0.455 | 0.681 / **0.456** | 0.678 / 0.452 |
| African Wildlife, YOLO11n, 4 seeds | **0.944** / **0.771** | 0.934 / 0.765 | 0.935 / 0.762 | 0.942 / **0.771** |

*mAP50 / mAP50-95, mean over seeds.*

- **`dynamic_k`:** on Construction-PPE its mAP50-95 is above both TAL and LADA+ in all 5 paired runs, but by only 0.05
  to 0.55 points. On African Wildlife it is below TAL in 3 of 4 seeds and never above LADA+.
- **`reg_weight=3`:** level with TAL on African Wildlife. On Construction-PPE its mAP50 stays above TAL's in all 5 runs;
  against default LADA+ it is about equal with YOLO11n and slightly lower with YOLOv8n (0.5 points of mAP50 and 0.3 of
  mAP50-95, in both seeds).
- **VFL and QFL:** they scale the class loss down a lot, while the Ultralytics loss gains are tuned for BCE; they would
  need their own loss gain.
- **`box_floor=0.1`:** raises recall and lowers precision by about 4 points each, with no net change in mAP.

None of them is on by default.

## Limitations

- **Scale:** two datasets, nano models, 30 epochs at 416 px on CPU.
- **Seeds:** 2 to 4 per setting; the ablation, the LADA (paper) row and the option screen have one run each.
- **Scripts:** the Construction-PPE baselines (TAL, LADA, LADA+ seeds 1 and 2, YOLOv8n) and the ablation were run with
  an earlier experiment script that calls the same trainers with the same settings. All other runs used
  `benchmark.py`, which reproduced the earlier LADA+ seed 0 result exactly (0.6794 / 0.4560). Each row of
  `results/` names its script.

## Reproducing

```bash
# Construction-PPE (Ultralytics downloads the dataset on first use)
python benchmark.py --data construction-ppe.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 2 --assigners tal lada lada+ --devices cpu
python benchmark.py --summary   # mean ± std and per-seed differences

# African Wildlife
python benchmark.py --data african-wildlife.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 2 3 --assigners tal lada+ --devices cpu --project runs/wild

# an option, e.g. reg_weight=3
python benchmark.py --data african-wildlife.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 --assigners lada+ --assigner-kwargs '{"reg_weight": 3.0}' --tag reg3 --devices cpu --project runs/wild

# the tables above, from the raw results in this repository
python benchmark.py --summary --project results/construction-ppe-yolo11n

# objects without positives, and the comparison figure
python tools/assigner_report.py --weights runs/benchmark/yolo11n_tal_s0/weights/best.pt \
    --images path/to/construction-ppe/images/val --imgsz 416 --figure assignment.png

# selection stages for one image
python -m modules.visualize --weights runs/benchmark/yolo11n_tal_s0/weights/best.pt --imgsz 416 \
    --image path/to/construction-ppe/images/val/ultralytics-ppe-nov2026-100.jpg --out stages.png
```

The reported runs used `--batch 16 --workers 3 --extra '{"cache": "ram", "plots": false}'`. On GPUs,
`--devices 0 1` runs one training per GPU in parallel.
