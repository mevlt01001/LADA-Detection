# Experiments

Details behind the EveryBox results in the [README](../README.md): setup, per-seed results, cost, the `reg_weight`
option, and the commands to reproduce them. The single-grid models are covered in [single-level.md](single-level.md). The raw result of every run is in [`results/`](../results).

- [Setup](#setup)
- [Construction-PPE](#construction-ppe)
- [African Wildlife](#african-wildlife)
- [YOLO26](#yolo26)
- [Objects left without a positive](#objects-left-without-a-positive)
- [Cost](#cost)
- [Option `reg_weight`](#option-reg_weight)
- [Limitations](#limitations)
- [Reproducing](#reproducing)

## Setup

| Item | Value |
|---|---|
| Datasets | [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe): 800 training and 200 validation images, 12 classes, 2961 validation objects. [African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife): 1027 training and 220 validation images, 4 classes, 388 validation objects |
| Models | YOLO11n, YOLOv8n and YOLO26n, from COCO-pretrained weights |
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
| YOLO11n | **EveryBox** | 3 | **0.680** ± 0.003 | **0.456** ± 0.000 | 0.826 | **0.626** |
| YOLOv8n | TAL (Ultralytics default) | 2 | 0.671 ± 0.004 | 0.454 ± 0.004 | **0.828** | 0.615 |
| YOLOv8n | **EveryBox** | 2 | **0.683** ± 0.002 | **0.455** ± 0.003 | 0.823 | **0.632** |

Paired by seed, EveryBox minus TAL in percentage points:

| Model | mAP50 | mAP50-95 | Recall | Precision |
|---|---|---|---|---|
| YOLO11n (seeds 0, 1, 2) | +1.28, +1.30, +0.85 | −0.15, −0.10, −0.02 | −1.36, +2.50, +2.67 | +3.13, −3.58, −6.68 |
| YOLOv8n (seeds 0, 1) | +1.30, +1.01 | +0.16, −0.05 | +2.07, +1.38 | −2.45, +1.33 |

- **mAP50:** EveryBox is higher in all 5 paired runs, by 0.9 to 1.3 points, more than the spread between seeds.
- **mAP50-95:** within ±0.2 points of TAL.
- **Precision and recall:** measured at a single confidence threshold; they vary a lot between seeds.

<img src="../assets/results.png" width="760" alt="Validation mAP50 and mAP50-95 per epoch for TAL and EveryBox, YOLO11n on Construction-PPE">

*Validation mAP after every epoch. EveryBox's mean mAP50 is at or above TAL's in every epoch; in mAP50-95 the two stay
within 0.6 points of each other.*

## African Wildlife

YOLO11n:

| Assigner | Seeds | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| TAL (Ultralytics default) | 4 | **0.944** ± 0.007 | **0.771** ± 0.008 | 0.934 | 0.881 |
| **EveryBox** | 4 | 0.934 ± 0.006 | 0.765 ± 0.005 | 0.935 | 0.873 |
| EveryBox with `reg_weight=3` | 4 | 0.942 ± 0.011 | **0.771** ± 0.008 | **0.947** | **0.884** |

- **EveryBox is below TAL** by 1.0 point in mAP50 (in all 4 paired seeds) and 0.6 in mAP50-95 (in 2 of 4). The spread
  between seeds is large: TAL's mAP50-95 ranges from 0.764 to 0.782.
- **Why:** EveryBox's per-object guarantee and small-object enlargement have nothing to do here, because TAL already gives
  every animal positives. EveryBox gives these objects about as many positives as TAL, from the same grid levels; what
  differs is the cost that ranks the candidates.
- **`reg_weight=3`:** doubling the weight of the box (GIoU) term in that cost brings EveryBox level with TAL, and above
  default EveryBox in 3 of 4 seeds in both metrics.

## YOLO26

YOLO26 trains two heads on the same features. The one-to-many head is assigned by TAL with 10 points per object. The
one-to-one head is assigned by TAL with one point per object, which is what lets YOLO26 run without NMS; Ultralytics
moves the loss weight from the first head to the second during training. EveryBox replaces the assigner of the
one-to-many head only: the one-to-one head must give each object exactly one point, so it keeps TAL.

In Ultralytics 8.4.231, used here, YOLO26 validates and predicts with the one-to-many head and NMS by default
(`nms=None`); `nms=False` selects the NMS-free one-to-one head. Both are reported.

YOLO26n on Construction-PPE, same setup as above, at 416 and 352 px, 3 seeds each:

| Input | Head | TAL | EveryBox |
|---|---|---|---|
| 416 px | with NMS (default) | 0.651 / 0.437 | **0.657** / **0.438** |
| 416 px | NMS-free (`nms=False`) | 0.640 / 0.423 | **0.646** / **0.424** |
| 352 px | with NMS (default) | 0.603 / 0.389 | **0.612** / **0.391** |
| 352 px | NMS-free (`nms=False`) | 0.589 / **0.378** | **0.597** / **0.378** |

*mAP50 / mAP50-95, mean over 3 seeds.*

Paired by seed, EveryBox minus TAL in percentage points (seeds 0, 1, 2):

| Input | Head | mAP50 | mAP50-95 |
|---|---|---|---|
| 416 px | with NMS | +1.06, +0.53, +0.34 | +0.10, +0.08, +0.08 |
| 416 px | NMS-free | +0.63, +1.45, −0.28 | −0.24, +0.56, −0.12 |
| 352 px | with NMS | +1.29, +1.05, +0.33 | +0.14, +0.57, −0.16 |
| 352 px | NMS-free | +1.76, +0.75, −0.24 | +0.28, +0.33, −0.63 |

- **With NMS:** EveryBox is higher in all 6 runs, by 0.6 points of mAP50 at 416 px and 0.9 at 352 px, where objects
  are smaller. That is less than its gain on YOLO11n (1.1 points). mAP50-95 is the same.
- **NMS-free:** 0.6 to 0.8 points higher on average, but in 4 of 6 runs, and mAP50-95 is the same: no clear gain yet.
  EveryBox does not train this head's assignment; it only changes the shared features.
- The NMS-free values come from validating `best.pt` again with `nms=False` (batch 16); the others, as in every other
  table, from the validation at the end of training.

**YOLO26n against the single-grid YOLO11n.** Time: ONNX Runtime, batch 1, forward pass, on a 4-core Xeon 2.3 GHz,
all models in one session; median per session, mean of 3 sessions. This is a different machine from the one in
[single-level.md](single-level.md), so compare rows within this table.

| Model | Input | mAP50 / mAP50-95 | 1 thread | 4 threads |
|---|---|---|---|---|
| **YOLO26n, EveryBox** | 352 px | 0.612 / 0.391 | **17.5 ms** | **9.8 ms** |
| YOLO11n, 1 grid, EveryBox | 416 px | **0.631** / 0.399 | 20.8 ms | 10.9 ms |
| YOLO11n, 3 grids, TAL | 352 px | 0.630 / **0.413** | 21.8 ms | 12.6 ms |
| **YOLO26n, EveryBox** | 416 px | 0.657 / **0.438** | **24.6 ms** | **13.1 ms** |
| YOLO11n, 1 grid, EveryBox | 480 px | **0.661** / 0.423 | 29.0 ms | 13.4 ms |
| YOLO11n, 3 grids, TAL | 384 px | 0.652 / **0.439** | 25.8 ms | 14.4 ms |

- **At about 13 ms (4 threads):** YOLO26n at 416 px has the same mAP50 as the single grid at 480 px and 1.5 points
  more mAP50-95, and is faster than the 3-grid YOLO11n at 384 px with a higher mAP50.
- **At about 10 ms:** YOLO26n at 352 px is 10 % faster than the single grid at 416 px and 1.9 points lower in mAP50.
- **On one thread** YOLO26n gains more: at 416 px it is faster than the YOLO11n models of similar mAP50 (24.6 ms
  against 25.8 and 29.0 ms), and at 352 px it is 16 % faster than the single grid at 416 px (17.5 against 20.8 ms).
- Times are the forward pass; NMS at confidence 0.25 adds about 1 ms to each model. YOLO26n's mAP is for its default
  head, with NMS. Its NMS-free head needs no NMS and takes about the same time in total (10.4 and 13.4 ms on 4
  threads), but its mAP50 is 1.1 to 1.5 points lower.

## Objects left without a positive

An object without a positive is trained as background. An object whose positives all have a class target of zero gets
no box loss either, because Ultralytics weights the box loss by the class target. The table counts both on the 200
Construction-PPE validation images. Both assigners are applied to the predictions of the same YOLO11n at the end of
its training (TAL, seed 0); counts during training were not measured.

| Assigner | Objects with no positive | of which small (< 16 px) | Objects with zero loss weight | Positives per object |
|---|---|---|---|---|
| TAL | 207 (7.0%) | 201 of 913 | 224 (7.6%) | 6.69 |
| **EveryBox** | **1 (0.03%)** | **1 of 913** | **136 (4.6%)** | 6.06 |

The animation at the top of the [README](../README.md) shows both on one image.

<img src="../assets/everybox_stages.jpg" width="760" alt="EveryBox selection stages, one row per grid level">

*The steps of EveryBox on one validation image, one row per grid level: the candidates, the 9 cheapest per level, the 20
cheapest, and the positives (before every point is given to one object). Each color is one labeled object.*

## Cost

- **Training time:** the same within noise: 32.8 (TAL) and 33.3 (EveryBox) minutes per YOLO11n run on Construction-PPE.
- **Assigner call:** 1.8 ms (TAL) and 2.5 ms (EveryBox) per image at batch size 1 on CPU, small next to the forward and
  backward pass.
- **Inference:** unchanged; the assigner is only used in training.

## Option `reg_weight`

`reg_weight=3` doubles the weight of the box (GIoU) term in the cost that ranks the candidates (default 1.5):

| Setting | TAL | EveryBox | EveryBox `reg_weight=3` |
|---|---|---|---|
| Construction-PPE, YOLO11n, 3 seeds | 0.669 / 0.456 | 0.680 / 0.456 | **0.681** / **0.457** |
| Construction-PPE, YOLOv8n, 2 seeds | 0.671 / 0.454 | **0.683** / **0.455** | 0.678 / 0.452 |
| African Wildlife, YOLO11n, 4 seeds | **0.944** / **0.771** | 0.934 / 0.765 | 0.942 / **0.771** |

*mAP50 / mAP50-95, mean over seeds.*

- **African Wildlife:** level with TAL.
- **Construction-PPE:** its mAP50 stays above TAL's in all 5 runs; against default EveryBox it is about equal with
  YOLO11n and slightly lower with YOLOv8n (0.5 points of mAP50 and 0.3 of mAP50-95, in both seeds).

It is therefore an option for datasets of large objects, not the default.

## Limitations

- **Scale:** two datasets, nano models, 30 epochs at 416 px on CPU.
- **Seeds:** 2 to 4 per setting.
- **Scripts:** the Construction-PPE runs of TAL, of EveryBox seeds 1 and 2 and of YOLOv8n were made with an earlier
  experiment script that calls the same trainers with the same settings. All other runs used `benchmark.py`, which
  reproduced the earlier EveryBox seed 0 result exactly (0.6794 / 0.4560). Each row of `results/` names its script.

## Reproducing

```bash
# Construction-PPE (Ultralytics downloads the dataset on first use)
python benchmark.py --data construction-ppe.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 2 --assigners tal everybox --devices cpu
python benchmark.py --summary   # mean ± std and per-seed differences

# African Wildlife
python benchmark.py --data african-wildlife.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 2 3 --assigners tal everybox --devices cpu --project runs/wild

# an option, e.g. reg_weight=3
python benchmark.py --data african-wildlife.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 --assigners everybox --assigner-kwargs '{"reg_weight": 3.0}' --tag reg3 --devices cpu --project runs/wild

# the tables above, from the raw results in this repository
python benchmark.py --summary --project results/construction-ppe-yolo11n

# objects without positives, a side-by-side figure, and the steps of EveryBox on one image
python tools/assigner_report.py --weights runs/benchmark/yolo11n_tal_s0/weights/best.pt \
    --images path/to/construction-ppe/images/val --imgsz 416 --figure assignment.png \
    --stages stages.png --image path/to/construction-ppe/images/val/ultralytics-ppe-nov2026-100.jpg
```

The reported runs used `--batch 16 --workers 3 --extra '{"cache": "ram", "plots": false}'`. On GPUs,
`--devices 0 1` runs one training per GPU in parallel.
