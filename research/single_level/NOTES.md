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

## Summary so far (Construction-PPE, mAP50 / mAP50-95, seed 0)

| | 30 epochs | 60 epochs |
|---|---|---|
| 3 levels, TAL (target) | 0.669 / 0.456 | 0.681 / 0.468 |
| stride 16, TAL | 0.539 / 0.359 | 0.568 / 0.379 |
| stride 16, LADA+ | 0.613 / 0.390 | |
| stride 16, LADA+ `min_size=40`, DFL bins -1 .. 14 (best) | 0.634 / 0.401 (seed 1: 0.633 / 0.399) | 0.658 / 0.422 |
| the same at 480 px (2.72 GFLOPs, about the 3-level cost) | 0.663 / 0.423 | |

The best stride 16 setting closes 73 % (30 epochs) and 80 % (60 epochs) of the mAP50 gap between single-level TAL and
the 3-level model, and 43-48 % of the mAP50-95 gap. At about the same compute (480 px) mAP50 is within 0.6 points of
the 3-level model; mAP50-95 stays 3.3 points behind. The rest of this file is how we got there.

## Baselines (mAP50 / mAP50-95, seed 0)

| | Construction-PPE | African Wildlife |
|---|---|---|
| 3 levels, TAL (target) | 0.669 / 0.456 | 0.944 / 0.771 |
| stride 16, TAL | 0.539 / 0.359 | 0.928 / 0.726 |
| stride 16, LADA+ | 0.613 / 0.390 | 0.929 / 0.713 |
| stride 16, LADA+, 480 px input (2.72 GFLOPs, about the 3-level cost) | 0.632 / 0.416 | |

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

| stride 16, LADA+, Construction-PPE | mAP50 / mAP50-95 | recall@0.5, 0 points inside | all |
|---|---|---|---|
| bins 0 .. 15 | 0.613 / 0.390 | 0.156 | 0.672 |
| bins -0.5 .. 14.5 | 0.617 / 0.391 | 0.212 | 0.690 |
| bins 0 .. 15, gt sides enlarged to 40 px for the candidates (`min_size=40`) | 0.617 / 0.399 | | |
| bins -1 .. 14, `min_size=40` | 0.634 / 0.401 | 0.240 | 0.702 |
| bins -1 .. 14, `min_size=40`, seed 1 | 0.633 / 0.399 | | |

The shift alone finds more of the smallest objects but barely moves mAP. The wider candidate region for small
objects raises mAP50-95 (+0.9); with both, mAP50 also rises (+2.1). The best single-level setting so far, repeated
with a second seed. TAL does not gain from the shift (0.539 / 0.359 without, 0.540 / 0.360 with -0.5):
on one level its conflict resolution, not the box parametrization, loses the small objects (recall 0.38 for objects
with one grid point inside, 0.57-0.62 with LADA+).

## Large objects

By class (AP50 / AP50-95, Ultralytics validation), the single level loses most on two classes of large objects:

| class | 3 levels, TAL | stride 16, TAL | stride 16, bins -0.5 .. 14.5, LADA+ |
|---|---|---|---|
| Person | 0.877 / 0.706 | 0.824 / 0.614 | 0.836 / 0.608 |
| forklift | 0.791 / 0.578 | 0.788 / 0.499 | 0.740 / 0.438 |

With 16 bins a stride 16 head predicts distances up to 15 strides, 240 px. In the training set 29 % of the Person
and 48 % of the forklift boxes have a longer side above 240 px (on the 416 px input), so points away from their center
get clamped targets. The 3-level model predicts them at stride 32 (up to 480 px). Shifting the bins down shortens the
range to 232 px, and forklift gets worse.

Uneven bins keep the head's size and pretrained weights and widen the range:
`-0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18` strides (half-stride steps near 0 for small objects,
2-stride steps, like the stride 32 level, above 6; up to 288 px). This does not help: 0.609 / 0.378, forklift
0.749 / 0.431, Person 0.847 / 0.588; the median IoU of the best box drops from 0.774 to 0.757. The range is not what
limits the large objects.

On one level TAL is better than LADA+ on forklift (0.788 / 0.499) and on African Wildlife mAP50-95 (0.726 against
0.713). LADA+ only takes candidates within 2.5 strides of the object's center (EPCP, as in the paper): 80 px for a
large object on the stride 32 level of the 3-level model, 40 px on a single stride 16 level. With r=5 (80 px):

| stride 16, LADA+ | Construction-PPE | African Wildlife |
|---|---|---|
| r=2.5 | 0.634 / 0.401 (bins -1 .. 14, `min_size=40`) | 0.929 / 0.713 |
| r=5 | 0.625 / 0.393 (same) | 0.938 / 0.729 |

r=5 helps on African Wildlife, where it beats single-level TAL, but not on Construction-PPE (Person 0.833 / 0.596,
forklift 0.722 / 0.415).

`yolo11-p4f.yaml` keeps the neck's P5 branch, upsamples it and fuses it into P4 before the single stride 16 head
(2.37 GFLOPs). With bins -1 .. 14 and `min_size=40` it gives 0.622 / 0.401: better boxes for the large classes
(AP50-95 Person 0.634, forklift 0.469) but lower mAP50 on the small ones, so no gain overall.

The remaining mAP50-95 gap is spread over all classes, small ones included (goggles 0.363 against 0.473, gloves
0.430 against 0.486): the boxes from stride 16 features are less precise than from stride 8 ones.

`yolo11-p4s.yaml` folds the P3 map (stride 8) into stride 16 by space-to-depth (Focus) and fuses it into P4, so the
head sees the stride 8 detail (2.22 GFLOPs). With the best setting it gives 0.619 / 0.389 (medium AP50-95 0.437), no
better than plain P4.

## Objects sharing a grid cell

822 of the 2961 objects (median 12 px) have their center in the same stride 16 cell as another object. Recall at
IoU 0.5: 3 levels, TAL 0.494; stride 16, TAL 0.273. A point predicts one box, and the 3-level model puts such pairs,
which usually differ in size, on different levels. `yolo11-p4x3.yaml` keeps the single stride 16 feature map but has
three detection branches on it (2.48 GFLOPs); the assigner option `level_sizes` routes each object to one branch by its
longer side. With branches for < 32, 32-96 and >= 96 px it does not help: 0.608 / 0.384, shared-cell recall 0.410
(one branch, bins -0.5 .. 14.5: 0.405). Collisions are not what limits the single level.

## When is the single level worth it?

The fair baseline for a cheaper model is the 3-level model made equally cheap, here by a smaller input. At 352 px
YOLO11n costs about 2.0 GFLOPs, the same as the stride 16 model at 416 px. 30 epochs, seed 0, mAP50 / mAP50-95:

| | GFLOPs | outputs | Construction-PPE | African Wildlife |
|---|---|---|---|---|
| 3 levels, TAL, 416 px | 2.80 | 3549 | 0.669 / 0.456 | 0.944 / 0.771 |
| 3 levels, TAL, 352 px | 2.0 | 2541 | 0.631 / 0.413 (seed 1: 0.629 / 0.413) | 0.918 / 0.744 (seed 1: 0.932 / 0.766) |
| stride 16, TAL, 416 px | 2.04 | 676 | 0.539 / 0.359 | 0.928 / 0.726 |
| stride 16, best setting, 416 px | 2.04 | 676 | 0.634 / 0.401 (seed 1: 0.633 / 0.399) | 0.929 / 0.712 (`r=5`: 0.938 / 0.729) |
| stride 16, best setting, 480 px | 2.72 | 900 | 0.663 / 0.423 | |

By size, with sizes measured at 416 px for both models (`size_ap.py --size-imgsz 416`), AP50 / AP50-95:

| Construction-PPE | 0-8 | 8-16 | 16-32 | 32-64 | 64-128 | 128+ |
|---|---|---|---|---|---|---|
| objects | 513 | 400 | 700 | 755 | 264 | 329 |
| 3 levels, 352 px | .046 / .015 | .217 / .094 | .649 / .359 | .831 / .549 | .958 / .727 | .938 / .789 |
| stride 16, best, 416 px | .035 / .007 | .222 / .090 | .613 / .340 | .803 / .530 | .929 / .731 | .931 / .723 |

| African Wildlife | 0-32 | 32-64 | 64-128 | 128-256 | 256+ |
|---|---|---|---|---|---|
| objects | 6 | 31 | 81 | 165 | 105 |
| 3 levels, 352 px | .160 / .089 | .783 / .520 | .905 / .623 | .951 / .809 | .963 / .819 |
| stride 16, best, 416 px | .554 / .189 | .797 / .525 | .904 / .634 | .936 / .763 | .946 / .751 |

Construction-PPE again, with all models timed in one run (`latency.py`, ONNX Runtime, batch 1, 4-core Xeon 2.1 GHz,
idle machine):

| | GFLOPs | outputs | mAP50 / mAP50-95 | 1 thread | 4 threads | NMS at conf 0.25 |
|---|---|---|---|---|---|---|
| 3 levels, 352 px | 2.0 | 2541 | 0.631 / 0.413 | 20.7 ms | 11.2 ms | 1.01 ms |
| stride 16, best, 416 px | 2.04 | 676 | 0.634 / 0.401 | 20.6 ms | 9.6 ms | 0.85 ms |
| 3 levels, 384 px | 2.39 | 3024 | 0.649 / 0.438 (seed 1: 0.655 / 0.440) | 24.7 ms | 13.8 ms | 1.24 ms |
| stride 16, best, 448 px | 2.37 | 784 | 0.638 / 0.407 | | | |
| stride 16, best, 480 px | 2.72 | 900 | 0.663 / 0.423 (seed 1: 0.658 / 0.423) | 28.1 ms | 12.3 ms | 0.97 ms |
| 3 levels, 416 px | 2.80 | 3549 | 0.669 / 0.456 | 28.8 ms | 14.9 ms | 1.22 ms |

ONNX graph: 3 levels 320 nodes (88 Conv) at any input size; stride 16 237 nodes (62 Conv).

What this shows:

- At equal FLOPs the single level is no more accurate than a smaller input. mAP50 is the same or a little higher
  (two-seed means: PPE +0.4 at 2.0 GFLOPs, Wildlife +0.7 with `r=5`), mAP50-95 lower (PPE -1.3, Wildlife -3.4). At
  2.4 GFLOPs the 3-level model at 384 px is ahead on PPE in both (+1.4 / +3.2 over 448 px).
- Its box precision is lowest on large objects: AP50-95 at 128 px and more is 4-7 points below the 3-level model at
  352 px. It is on par or ahead below 64 px on Wildlife (few objects there).
- On one thread the time follows the FLOPs: the single level at 416 px takes as long as the 3-level model at 352 px.
  On four threads the single level is 11-14 % faster than the 3-level model of about the same FLOPs: 9.6 vs 11.2 ms,
  and 12.3 ms at 480 px vs 13.8 ms for the 3-level model at 384 px. It has 26 % fewer layers, which probably costs
  less thread synchronization (not measured). NMS is about 1 ms for every model at conf 0.25, so the 3.8 times fewer outputs do not
  show in plain detection.

So, for mAP50 against multi-thread CPU time, the single level is the better model (means of two seeds): the same
mAP50 as the 3-level model at 352 px (+0.4) in 14 % less time, and +0.9 mAP50 over the 3-level model at 384 px in
11 % less time. For mAP50-95 it
is not: it is on or below the 3-level curve.

On African Wildlife (large objects) the P5-fused single level (`yolo11-p4f.yaml`, 2.37 GFLOPs) with signed DFL bins
-1 .. 14 and LADA+ `r=5` closes most of the large-object gap. Means of two seeds (seed 0 / seed 1 in brackets); time on
the local machine (slower than the one above, so only the ratios between rows count):

| African Wildlife | GFLOPs | mAP50 / mAP50-95 | 1 thread | 4 threads |
|---|---|---|---|---|
| 3 levels, 352 px | 2.0 | 0.925 / 0.755 (0.918 / 0.744, 0.932 / 0.766) | 25.3 ms | 15.1 ms |
| stride 16, LADA+ `r=5`, 416 px | 2.04 | 0.932 / 0.721 (0.938 / 0.729, 0.925 / 0.713) | 26.7 ms | 12.7 ms |
| P5-fused stride 16, LADA+ `r=5`, 416 px (seed 0) | 2.37 | 0.920 / 0.749 | | |
| P5-fused stride 16, bins -1 .. 14, LADA+ `r=5`, 416 px | 2.37 | 0.933 / 0.751 (0.929 / 0.754, 0.938 / 0.748) | 30.7 ms | 15.0 ms |
| 3 levels, 384 px | 2.39 | 0.941 / 0.768 (0.932 / 0.759, 0.950 / 0.778) | 29.8 ms | 17.5 ms |
| 3 levels, 416 px (seeds 0 and 2) | 2.80 | 0.948 / 0.777 | 35.2 ms | 20.1 ms |

By size (sizes at 416 px, seed 0), AP50 / AP50-95:

| African Wildlife | 0-32 | 32-64 | 64-128 | 128-256 | 256+ |
|---|---|---|---|---|---|
| 3 levels, 384 px | .315 / .110 | .814 / .519 | .862 / .600 | .948 / .816 | .965 / .829 |
| P5-fused, bins -1 .. 14, `r=5` | .667 / .155 | .894 / .596 | .889 / .634 | .953 / .808 | .951 / .829 |

The seed-to-seed spread on Wildlife is large (up to 1.8 points), so only the bigger differences count. At the same
4-thread time as the 3-level model at 352 px the P5-fused model is +0.8 mAP50 and -0.4 mAP50-95, a tie; against the
3-level model at 384 px it is 14 % faster at -0.8 / -1.7. The plain single level is the fastest point (16 % faster
than the 3-level model at 352 px) with +0.7 mAP50 and -3.4 mAP50-95. On Construction-PPE the P5-fused model does not
help (0.622 / 0.401 at 2.37 GFLOPs).

The single level is worth it where these count:

1. The task is scored at IoU 0.5 (presence, counting, alerts such as PPE compliance) and runs on a multi-core CPU.
2. A single output scale is required (a head design, a runtime or a chip that takes one feature map, or a
   one-object-per-cell output for counting or tracking). Then the assigner is what matters: on Construction-PPE the
   best LADA+ setting is +9.5 mAP50 and +4.2 mAP50-95 over TAL on the same model. On the large-object Wildlife set
   the assigners are about even, and `r=5` is the better LADA+ setting.
3. Work per output is expensive, for example a re-identification embedding or mask coefficients per anchor, or
   decoding on a weak host CPU behind an accelerator: 3.8 times fewer outputs than the 3-level model at the same
   compute.
4. Possibly where latency follows the number of layers (small models on a GPU at batch 1). Not measured.

It is not worth it on a single CPU thread, or when tight boxes (AP50-95), above all on large objects, matter.
