# Single-level models (stride 16)

A standard YOLO detector predicts on three grids, with cells of 8, 16 and 32 pixels. `modules/single_level.py` turns
a COCO-pretrained YOLO11 into a model with only the 16-pixel grid: 32 % fewer parameters, 27 % less compute, 81 %
fewer outputs and 26 % fewer layers. Trained with TAL, the Ultralytics default, such a model is 13 points of mAP50
behind the 3-grid model on a dataset of small objects. Trained with LADA+ and the two changes below, it matches a
3-grid model of the same compute in mAP50 and runs 11-14 % faster on a multi-core CPU. It places boxes less
precisely (mAP50-95).

- [Use](#use)
- [Results](#results)
- [When to use it](#when-to-use-it)
- [How it works](#how-it-works)
- [What did not help](#what-did-not-help)
- [Reproducing](#reproducing)

## Use

```python
from modules.single_level import single_level_model
from modules.ultralytics_trainer import LADADetectionTrainer

model = single_level_model("yolo11n.pt")  # saved as yolo11n-p4.pt
model.train(data="dataset.yaml", epochs=100, imgsz=640, trainer=LADADetectionTrainer)
```

- Works with YOLO11 detection checkpoints of every size (n, s, m, l, x).
- `single_level_model("yolo11n.pt", fuse_p5=True)` also feeds the 32-pixel features into the 16-pixel grid
  (+16 % compute). Use it for datasets of large objects, with `assigner_kwargs = {"r": 5}` (see
  [Options](../README.md#options)).
- Train with `LADADetectionTrainer` (or `TALDetectionTrainer` for TAL). The plain Ultralytics trainer does not know
  the model's signed box distances and trains it wrongly.
- Trained checkpoints are plain Ultralytics checkpoints: `YOLO("best.pt").predict(...)` and `.export(...)` work
  without this repository.

| YOLO11n at 416 px | parameters | GFLOPs | outputs | ONNX nodes |
|---|---|---|---|---|
| 3 grids (8, 16, 32 px) | 2.62 M | 2.80 | 3549 | 320 |
| 16-pixel grid | 1.79 M | 2.04 | 676 | 237 |
| 16-pixel grid with P5 (`fuse_p5=True`) | 2.43 M | 2.37 | 676 | 290 |

## Results

YOLO11n from COCO weights, 30 epochs on CPU, validation mAP50 / mAP50-95 of `best.pt`. Values are means over the
runs given. A cheaper model has to be compared with the 3-grid model made equally cheap, here by a smaller input:
the 3-grid model at 352 px costs as much as the single grid at 416 px.

**Construction-PPE** (many small objects). Time: ONNX Runtime, batch 1, 4-core Xeon 2.1 GHz, all models in one run.

| Model | input | GFLOPs | mAP50 / mAP50-95 | runs | 1 thread | 4 threads |
|---|---|---|---|---|---|---|
| 3 grids, TAL | 352 px | 2.0 | 0.630 / **0.413** | 2 | 20.7 ms | 11.2 ms |
| **16-pixel grid, LADA+** | 416 px | 2.04 | **0.631** / 0.399 | 3† | 20.6 ms | **9.6 ms** |
| 16-pixel grid, TAL | 416 px | 2.04 | 0.539 / 0.359 | 1 | | |
| 3 grids, TAL | 384 px | 2.39 | 0.652 / **0.439** | 2 | 24.7 ms | 13.8 ms |
| **16-pixel grid, LADA+** | 480 px | 2.72 | **0.661** / 0.423 | 2 | 28.1 ms | **12.3 ms** |
| 3 grids, TAL | 416 px | 2.80 | 0.669 / 0.456 | 3 | 28.8 ms | 14.9 ms |

† Seeds 0 and 1 (0.634 / 0.401, 0.633 / 0.399), and a check of the released code: a model built with
`single_level_model("yolo11n.pt")` and trained with `LADADetectionTrainer` and no options (seed 0, 0.627 / 0.396).
Its few randomly initialized head layers start from other values than in the seed 0 run.

**African Wildlife** (large objects). Time on a slower machine; compare rows, not tables.

| Model | input | GFLOPs | mAP50 / mAP50-95 | runs | 1 thread | 4 threads |
|---|---|---|---|---|---|---|
| 3 grids, TAL | 352 px | 2.0 | 0.925 / 0.755 | 2 | 25.3 ms | 15.1 ms |
| 16-pixel grid, LADA+ `r=5`, bins 0 .. 15 | 416 px | 2.04 | 0.932 / 0.721 | 2 | 26.7 ms\* | 12.7 ms\* |
| 16-pixel grid, TAL | 416 px | 2.04 | 0.928 / 0.726 | 1 | | |
| **16-pixel grid with P5, LADA+ `r=5`** | 416 px | 2.37 | **0.933** / 0.751 | 2 | 30.7 ms | **15.0 ms** |
| 3 grids, TAL | 384 px | 2.39 | 0.941 / 0.768 | 2 | 29.8 ms | 17.5 ms |
| 3 grids, TAL | 416 px | 2.80 | 0.944 / 0.771 | 4 | 35.2 ms | 20.1 ms |

\* The same network trained on Construction-PPE (12 classes instead of 4).

- **mAP50 against 4-thread time, the single grid is ahead:** the same mAP50 as the 3-grid model at 352 px in 14 %
  less time (PPE), and 0.9 points more than the 3-grid model at 384 px in 11 % less time (PPE).
- **mAP50-95 is lower:** 1.4 (PPE) to 3.4 (Wildlife) points below the 3-grid model of the same compute. With P5 on
  Wildlife, at the same 4-thread time as the 3-grid model at 352 px, it is 0.4 points lower, within the seed-to-seed
  spread there (up to 1.8 points).
- **On one thread** the time follows the compute: no gain.
- **LADA+ is what makes the single grid work on small objects:** +9.2 mAP50 and +4.0 mAP50-95 over TAL on the same
  model (PPE). On Wildlife the two are about level.
- **Longer training** (60 epochs, PPE, seed 0): 3 grids at 416 px 0.681 / 0.468, 16-pixel grid with LADA+
  0.658 / 0.422, with TAL 0.568 / 0.379.

By object size (`tools/size_ap.py`, COCO evaluator, sizes measured at 416 px for both models, seed 0),
AP50 / AP50-95:

| Construction-PPE | 0-8 px | 8-16 | 16-32 | 32-64 | 64-128 | 128+ |
|---|---|---|---|---|---|---|
| objects | 513 | 400 | 700 | 755 | 264 | 329 |
| 3 grids, 352 px | .046 / .015 | .217 / .094 | .649 / .359 | .831 / .549 | .958 / .727 | .938 / .789 |
| 16-pixel grid, 416 px | .035 / .007 | .222 / .090 | .613 / .340 | .803 / .530 | .929 / .731 | .931 / .723 |
| 16-pixel grid, TAL, 416 px | .010 / .003 | .125 / .050 | .485 / .283 | .717 / .494 | .914 / .723 | .939 / .756 |

| African Wildlife | 0-32 px | 32-64 | 64-128 | 128-256 | 256+ |
|---|---|---|---|---|---|
| objects | 6 | 31 | 81 | 165 | 105 |
| 3 grids, 384 px | .315 / .110 | .814 / .519 | .862 / .600 | .948 / .816 | .965 / .829 |
| 16-pixel grid with P5, LADA+ `r=5` | .667 / .155 | .894 / .596 | .889 / .634 | .953 / .808 | .951 / .829 |

The raw result of every run is in [`results/single-level-construction-ppe`](../results/single-level-construction-ppe)
and [`results/single-level-african-wildlife`](../results/single-level-african-wildlife).

## When to use it

- **The task is scored at IoU 0.5** (is the object there, how many, is a helmet missing) and runs on a multi-core
  CPU: the single grid gives the same mAP50 in less time.
- **One output grid is required**, by a chip, a runtime or a design that wants one object per cell (counting,
  tracking). Then train it with LADA+: with TAL it is 9 points of mAP50 lower on Construction-PPE.
- **Work per output is expensive**, for example a tracking embedding per output or decoding on a slow host CPU: 3.8
  times fewer outputs than the 3-grid model of the same compute. Plain NMS takes about 1 ms for both.

Not worth it on one CPU thread, or when tight boxes (mAP50-95) matter, above all on large objects. Not measured on a
GPU.

## How it works

**Why one grid is hard.** Each grid point predicts a box as four distances from itself to the box sides. A point can
only predict boxes around it. On the 16-pixel grid, 27 % of the Construction-PPE validation objects have no grid
point inside (median size 7 px). Recall at IoU 0.5 by the number of grid points inside the box
(`tools/recall_by_points.py`):

| points inside | objects | median size | 3 grids, TAL | 16-pixel grid, TAL | 16-pixel grid, LADA+ |
|---|---|---|---|---|---|
| 0 | 797 | 7 px | 0.305 | 0.110 | 0.240 |
| 1 | 471 | 16 px | 0.732 | 0.389 | 0.618 |
| 2-3 | 541 | 31 px | 0.945 | 0.789 | 0.893 |
| 9+ | 670 | 126 px | 0.987 | 0.982 | 0.978 |

Three changes recover most of it:

1. **LADA+ instead of TAL.** On one grid, many small objects compete with a neighbor for the same few points. TAL
   gives a contested point to the object whose box it predicts best, usually the larger one; LADA+ keeps at least one
   point for every object (+7.4 mAP50).
2. **Signed box distances.** The box head predicts each distance as a weighted sum of 16 fixed values (DFL bins),
   0 to 15 strides. `single_level_model` stores -1 to 14 instead, so a point up to one stride outside a box can still
   predict it. The values sit in the model's frozen weights, so the checkpoints stay plain Ultralytics checkpoints;
   the trainers here make the loss follow them.
3. **Wider candidate region for small boxes.** On a single-grid model, `LADADetectionTrainer` makes boxes count as at
   least 40 px (instead of 24) when choosing their candidate points (`min_size=40`).

| 16-pixel grid, Construction-PPE, seed 0 | mAP50 / mAP50-95 |
|---|---|
| TAL | 0.539 / 0.359 |
| LADA+ | 0.613 / 0.390 |
| LADA+, signed distances (-0.5 .. 14.5) | 0.617 / 0.391 |
| LADA+, `min_size=40` | 0.617 / 0.399 |
| LADA+, signed distances (-1 .. 14), `min_size=40` (the defaults) | 0.634 / 0.401 |
| TAL, signed distances (-0.5 .. 14.5) | 0.540 / 0.360 |

**Large objects.** The single grid places large boxes less precisely: on Construction-PPE (LADA+, signed distances
-0.5 .. 14.5), AP50-95 of Person drops from 0.706 to 0.608 and of forklift from 0.578 to 0.438. Two settings help on
the large-object dataset:

- `r=5`: LADA+ picks candidates within 5 instead of 2.5 grid cells of the object's center (Wildlife +0.3 / +0.8,
  PPE -0.9 / -0.8).
- `fuse_p5=True`: the 32-pixel features of the network are upsampled and merged into the 16-pixel grid. With
  signed distances and `r=5`, Wildlife +0.1 / +3.0 over the plain single grid with `r=5`; on PPE -1.1 / 0.0.

## What did not help

All on the 16-pixel grid, Construction-PPE, seed 0, mAP50 / mAP50-95, against 0.634 / 0.401:

- **Wider distance range** with uneven bins up to 18 strides (`-0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16,
  18`): 0.609 / 0.378. The range does not limit large objects.
- **Three heads on the same 16-pixel features**, each for one object size (< 32, 32-96, >= 96 px), for objects that
  share a grid cell: 0.608 / 0.384. 28 % of the objects share their cell with another one, but separating them does
  not help.
- **The 8-pixel features folded into the 16-pixel grid** (space-to-depth): 0.619 / 0.389.
- **Higher box loss gain** (`box=10` instead of 7.5): 0.625 / 0.395.
- **Larger input, same model:** 448 px 0.638 / 0.407, 480 px 0.661 / 0.423 (more compute; see the table above).

The configurations of the first three are not kept in the repository; their raw results are in
[`results/single-level-construction-ppe`](../results/single-level-construction-ppe).

## Reproducing

```bash
# build the models
python -c "from modules.single_level import single_level_model as m; m('yolo11n.pt'); m('yolo11n.pt', fuse_p5=True)"

# train: 16-pixel grid with LADA+ (defaults), with TAL, and the 3-grid model at the same compute
python benchmark.py --data construction-ppe.yaml --model yolo11n-p4.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 --assigners lada+ tal --devices cpu --project runs/single
python benchmark.py --data construction-ppe.yaml --model yolo11n.pt --epochs 30 --imgsz 352 \
    --seeds 0 1 --assigners tal --tag i352 --devices cpu --project runs/single
python benchmark.py --summary --project runs/single

# large objects: with P5 and r=5
python benchmark.py --data african-wildlife.yaml --model yolo11n-p4f.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 --assigners lada+ --assigner-kwargs '{"r": 5}' --tag r5 --devices cpu --project runs/single-wild

# analysis
python tools/size_ap.py --weights best.pt --images path/to/images/val --imgsz 416 --edges 0 8 16 32 64 128
python tools/size_ap.py --weights best_352.pt --images path/to/images/val --imgsz 352 --size-imgsz 416
python tools/recall_by_points.py --weights best.pt --images path/to/images/val --imgsz 416
python tools/latency.py --models 3grids.pt:352 p4.pt:416 --images path/to/images/val
```

The earlier runs were made with `--assigner-kwargs '{"min_size": 40}' --tag m40`, which is now the default for a
single-grid model.
