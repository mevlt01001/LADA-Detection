# Single-level detection (stride 16 only)

Goal: a YOLO11n with only the stride 16 (P4) detection level that is as accurate as the standard 3-level model
trained with TAL.

## Setup

- Model: `yolo11-p4.yaml`, YOLO11 with the P5 output branch and the P3 and P5 heads removed. Layers 0-19 are the same
  as YOLO11, so the P4 features still get the stride 8 path through the neck. Built from COCO `yolo11n.pt` by
  `make_model.py`.
- Training: Construction-PPE (11 classes, 2961 validation objects, 913 of them small) and African Wildlife,
  30 epochs, 416 px, batch 16, CPU, seed 0, `benchmark.py`.
- Object size: the longer box side on the 416 x 416 network input. Small < 16 px, medium 16-64 px, large >= 64 px.

| YOLO11n, 416 px | parameters | GFLOPs | outputs |
|---|---|---|---|
| 3 levels (8, 16, 32) | 2.62 M | 2.80 | 3549 |
| stride 16 only | 1.79 M | 2.04 | 676 |

## Baselines (mAP50 / mAP50-95, seed 0)

| | Construction-PPE | African Wildlife |
|---|---|---|
| 3 levels, TAL (target) | 0.669 / 0.456 | 0.944 / 0.771 |
| stride 16, TAL | 0.539 / 0.359 | 0.928 / 0.726 |
| stride 16, LADA+ | 0.613 / 0.390 | |

On one level LADA+ is well ahead of TAL on Construction-PPE (+7.4 mAP50).

## Where the single level loses (Construction-PPE)

By size (`size_ap.py`, COCO evaluator, AP50):

| size | objects | 3 levels, TAL | stride 16, LADA+ |
|---|---|---|---|
| small | 913 | 0.145 | 0.085 |
| medium | 1455 | 0.796 | 0.717 |
| large | 593 | 0.964 | 0.960 |

By the number of stride 16 grid points inside the box (`recall_by_points.py`, recall at IoU 0.5):

| points inside | objects | median size | 3 levels, TAL | stride 16, TAL |
|---|---|---|---|---|
| 0 | 797 | 7 px | 0.305 | 0.110 |
| 1 | 471 | 16 px | 0.732 | 0.389 |
| 2-3 | 541 | 31 px | 0.945 | 0.789 |
| 4-8 | 482 | 42 px | 0.973 | 0.915 |
| 9+ | 670 | 126 px | 0.987 | 0.982 |

The loss is in objects that cover few grid points. YOLO regresses a box as four distances from an anchor point,
each >= 0, so a point outside a box cannot predict it. At stride 16, 27 % of the validation objects have no grid
point inside.

## Signed box distances

`make_model.py --dfl-offset k` shifts the DFL bins from 0 .. 15 to -k .. 15 - k strides, so a point up to k strides
outside a box can predict it. The shift is stored in the model's frozen DFL weights: checkpoints stay plain
Ultralytics checkpoints, and the trainers in `modules/ultralytics_trainer.py` adapt the loss to it.
