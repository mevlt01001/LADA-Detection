# EveryBox

[![PyPI](https://img.shields.io/pypi/v/everybox)](https://pypi.org/project/everybox/)
[![tests](https://github.com/mevlt01001/EveryBox/actions/workflows/tests.yml/badge.svg)](https://github.com/mevlt01001/EveryBox/actions/workflows/tests.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](https://github.com/mevlt01001/EveryBox/blob/main/LICENSE)

Better training for [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) detectors: **find more small
objects**, or **run a lighter model with one output grid instead of three**. You add one argument to
`model.train` (and one call for the single-grid model); the trained weights stay plain Ultralytics checkpoints.

<p align="center">
  <img src="https://raw.githubusercontent.com/mevlt01001/EveryBox/main/assets/how_it_works.gif" width="720" alt="Animation: YOLO's grids of points on a street photo, the points each object is given in training by the usual rule (TAL) and by EveryBox, then the same with a single grid">
</p>

<sub>Real data, not a mock-up: the first boxes are YOLO11n detections; the points are what TAL and EveryBox assign
to the COCO labels of this photo from YOLO11n's predictions, computed with this repository's code (the single-grid
step uses YOLO11n's 16-pixel grid). Photo and labels: COCO dataset.</sub>

## What you get

| | What it does | Measured result |
|---|---|---|
| **EveryBox training** | gives every labeled object the points it learns from | on a dataset of small objects: **+1.1 mAP50** with YOLO11n and YOLOv8n, **+0.6 to +0.9** with YOLO26n, higher in 11 of 11 paired runs; same training time |
| **Single-grid YOLO11** | predicts on one grid instead of three (27% less compute) | **same mAP50** as a 3-grid model of the same compute, **14% faster** on a 4-core CPU |

- **No change at inference.** Training is the only thing that changes. `best.pt` predicts and exports (ONNX,
  TensorRT, ...) with Ultralytics alone.

<p align="center">
  <img src="https://raw.githubusercontent.com/mevlt01001/EveryBox/main/assets/speed_accuracy.png" width="640" alt="mAP50 against CPU latency for YOLO11n on Construction-PPE: TAL at 352, 384 and 416 px, EveryBox at 416 px (+1.1 mAP50 at the same speed), and the single-grid model with EveryBox at 416 and 480 px (the same mAP50 as TAL at 352 px, 14% faster)">
</p>

## Quick start

```bash
pip install everybox
```

**Train a YOLO detector with EveryBox**

```python
from ultralytics import YOLO
from everybox import EveryBoxTrainer

model = YOLO("yolo11n.pt")
model.train(data="dataset.yaml", epochs=100, imgsz=640, trainer=EveryBoxTrainer)
```

**Train a single-grid YOLO11**

```python
from everybox import EveryBoxTrainer, single_level_model

model = single_level_model("yolo11n.pt")  # COCO-pretrained, saved as yolo11n-p4.pt
model.train(data="dataset.yaml", epochs=100, imgsz=640, trainer=EveryBoxTrainer)
```

**Use the trained model** (EveryBox is not needed)

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
model.predict("image.jpg")
model.export(format="onnx")
```

Any dataset in the Ultralytics format works. Needs Ultralytics 8.4 or newer. Training runs on one GPU or on the
CPU; multi-GPU training is not supported yet.

## Results

YOLO11n, YOLOv8n and YOLO26n from COCO weights, 30 epochs at 416 × 416 on CPU unless noted. Validation mAP50 / mAP50-95
of `best.pt`, mean over 2 to 4 training runs.

**EveryBox against the Ultralytics default (TAL)**

| Dataset | Model | TAL | EveryBox |
|---|---|---|---|
| [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe), many small objects | YOLO11n | 0.669 / 0.456 | **0.680** / 0.456 |
| Construction-PPE | YOLOv8n | 0.671 / 0.454 | **0.683** / **0.455** |
| Construction-PPE | YOLO26n | 0.651 / 0.437 | **0.657** / **0.438** |
| Construction-PPE, 352 px | YOLO26n | 0.603 / 0.389 | **0.612** / **0.391** |
| [African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife), large objects | YOLO11n | **0.944** / **0.771** | 0.934 / 0.765 (`reg_weight=3`: 0.942 / **0.771**) |

EveryBox finds more of the small objects; it does not draw tighter boxes (mAP50-95 is the same). On large objects use
`reg_weight=3` or keep TAL. YOLO26n is scored with its default head, which uses NMS; with its NMS-free head EveryBox is
0.6 to 0.8 points of mAP50 higher on average, but not in every run.

**Single grid against three grids** (Construction-PPE, YOLO11n). The fair comparison for a cheaper model is the
3-grid model made equally cheap, here with a smaller input. Time: ONNX Runtime, batch 1, 4-core CPU, 4 threads.

| Model | Input | Compute | mAP50 / mAP50-95 | Time |
|---|---|---|---|---|
| 3 grids, TAL | 352 px | 2.0 GFLOPs | 0.630 / **0.413** | 11.2 ms |
| **1 grid, EveryBox** | 416 px | 2.0 GFLOPs | **0.631** / 0.399 | **9.6 ms** |
| 1 grid, TAL | 416 px | 2.0 GFLOPs | 0.539 / 0.359 | 9.6 ms |
| 3 grids, TAL | 384 px | 2.4 GFLOPs | 0.652 / **0.439** | 13.8 ms |
| **1 grid, EveryBox** | 480 px | 2.7 GFLOPs | **0.661** / 0.423 | **12.3 ms** |
| 3 grids, TAL | 416 px | 2.8 GFLOPs | 0.669 / 0.456 | 14.9 ms |

The single grid gives the same or a higher mAP50 in less time, but places boxes less precisely (mAP50-95 1 to 2
points lower). It needs EveryBox: trained with TAL it loses 9 points of mAP50. On one CPU thread it is no faster.

**Against YOLO26n** (Construction-PPE, both with EveryBox). Times measured together on another 4-core CPU, so compare
them with each other, not with the table above.

| Model | Input | mAP50 / mAP50-95 | Time, 4 threads | Time, 1 thread |
|---|---|---|---|---|
| YOLO26n | 352 px | 0.612 / 0.391 | **9.8 ms** | **17.5 ms** |
| YOLO11n, 1 grid | 416 px | **0.631** / **0.399** | 10.9 ms | 20.8 ms |
| YOLO26n | 416 px | 0.657 / **0.438** | **13.1 ms** | **24.6 ms** |
| YOLO11n, 1 grid | 480 px | **0.661** / 0.423 | 13.4 ms | 29.0 ms |

At about 13 ms the two have the same mAP50 and YOLO26n draws tighter boxes (mAP50-95 1.5 points higher); at about
10 ms YOLO26n is 10% faster and 1.9 points lower. On one thread YOLO26n is faster. For a new model on a CPU, start with
YOLO26n and EveryBox; the single grid is the faster option if you stay on YOLO11.

These are small-scale results: two datasets, nano models, short CPU training. Details and per-seed results:
[docs/experiments.md](https://github.com/mevlt01001/EveryBox/blob/main/docs/experiments.md) (EveryBox) and
[docs/single-level.md](https://github.com/mevlt01001/EveryBox/blob/main/docs/single-level.md) (single grid). The raw result of every run is in [`results/`](https://github.com/mevlt01001/EveryBox/tree/main/results).

## Which one should I use?

- **Many small objects** (people far away, protective equipment, parts): train with **EveryBox**, on YOLOv8, YOLO11
  or YOLO26.
- **Mostly large objects:** EveryBox with `reg_weight=3`, or keep TAL.
- **Fast on a CPU:** **YOLO26n** with EveryBox, at a smaller input if it must be faster.
- **On YOLO11, the answer is "is it there / how many"** (scored at IoU 0.5) **and the model runs on a CPU:** a
  **single-grid model** with EveryBox. For large objects, `single_level_model(..., fuse_p5=True)` with `r=5` (see
  [Options](#options)).
- **Boxes must be tight** (mAP50-95): keep three grids.

## How it works

**Grids and points.** YOLO lays three grids of points over the image, one point every 8, 16 and 32 pixels (the
*strides*). Each point (an *anchor point*) predicts one box and a score per class.

![YOLO's three detection grids on a 416 × 416 input, with the anchor points inside one helmet](https://raw.githubusercontent.com/mevlt01001/EveryBox/main/assets/pyramid_grids.jpg)

**Label assignment.** In training, a *label assigner* decides which points learn each labeled object (its
*positives*). The other points learn "background", so an object without a positive is learned as background.
Ultralytics uses TAL ([TOOD, Feng et al., 2021](https://arxiv.org/abs/2108.07755)): for each object, the 10 points
inside its box whose current predictions match it best. On Construction-PPE, TAL leaves 7% of the objects without a
positive, most of them small.

**EveryBox.** For every object, EveryBox ranks the candidate points by the loss of their current prediction (the
cost of LADA, [Han et al., 2023](https://doi.org/10.3390/s23146306)) and keeps the cheapest. Every object keeps at
least one positive (1 of 2961 is left without one), an object inside another one, like a helmet on a person, keeps
its own points, and small boxes get a wider candidate region. The class target is taken from TAL.

**Single grid.** With only the 16-pixel grid, 27% of the Construction-PPE objects have no grid point inside.
`single_level_model` lets a point up to one grid step outside a box still predict it (signed box distances, stored in
the model's weights), and the trainer widens the candidate region of small boxes to 40 px.

Step-by-step selection, the ablation and the per-change gains are in
[docs/experiments.md](https://github.com/mevlt01001/EveryBox/blob/main/docs/experiments.md) and [docs/single-level.md](https://github.com/mevlt01001/EveryBox/blob/main/docs/single-level.md).

## Options

Set them on a subclass of the trainer:

```python
class MyTrainer(EveryBoxTrainer):
    assigner_kwargs = {"reg_weight": 3.0}

model.train(data="dataset.yaml", trainer=MyTrainer)
```

| Option | What it does | Measured effect |
|---|---|---|
| `reg_weight=3` | doubles the weight of the box loss in the cost | level with TAL on large objects, still above TAL in mAP50 on small ones |
| `r=5` | candidates within 5 instead of 2.5 grid steps of the object's center | single grid, large objects: +0.3 mAP50 / +0.8 mAP50-95; small objects: -0.9 / -0.8 |
| `min_size=40` | small boxes count as 40 px when choosing candidates | the default for single-grid models when no option is set |

`single_level_model(weights, fuse_p5=False, dfl_offset=1.0)`: `fuse_p5=True` feeds the 32-pixel features into the
grid (+16% compute, tighter boxes on large objects); `dfl_offset` is how far outside a box, in grid steps, a point may
still predict it. `TALTrainer` trains with TAL; use it, not the plain Ultralytics trainer, for a single-grid model.

**Supported models.** EveryBox: Ultralytics detection models. Trained and tested: YOLOv8, YOLO11 and YOLO26. In
YOLO26, EveryBox trains the one-to-many head; the NMS-free one-to-one head keeps TAL. Same losses, not trained here:
YOLOv3u, YOLOv5u, YOLOv6, YOLOv9, YOLOv10 and YOLO12. Single grid: YOLO11 detection models (n to x).

**Not supported yet:** multi-GPU (DDP) training, RT-DETR, segmentation, pose and OBB (see the
[roadmap](https://github.com/mevlt01001/EveryBox/milestones)).

## Reproducing

```bash
git clone https://github.com/mevlt01001/EveryBox.git
cd EveryBox
pip install -e ".[tools,dev]"

# TAL and EveryBox on Construction-PPE, three seeds, then a summary
python benchmark.py --data construction-ppe.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 2 --assigners tal everybox --devices cpu
python benchmark.py --summary

# summaries of the raw results in this repository
python benchmark.py --summary --project results/construction-ppe-yolo11n
python benchmark.py --summary --project results/single-level-construction-ppe

# unit tests
pytest tests
```

The single-grid commands are in [docs/single-level.md](https://github.com/mevlt01001/EveryBox/blob/main/docs/single-level.md#reproducing), the
others in [docs/experiments.md](https://github.com/mevlt01001/EveryBox/blob/main/docs/experiments.md#reproducing).

**Repository layout**

```
everybox/assigner.py             EveryBoxAssigner
everybox/ultralytics_trainer.py  EveryBoxTrainer, TALTrainer
everybox/single_level.py         single_level_model: YOLO11 with one 16-pixel grid
everybox/cfg/                    the single-grid model configurations
tools/                           assignment report and figures, mAP by object size, latency, recall by grid points
benchmark.py                     training benchmark
results/                         raw results of every reported run
docs/                            detailed results and commands
```

## Contributing

Results on your own data are the most useful contribution, good or bad: open a
[result issue](https://github.com/mevlt01001/EveryBox/issues/new?template=result.yml). Bugs, questions and pull
requests are welcome too; see [CONTRIBUTING.md](https://github.com/mevlt01001/EveryBox/blob/main/CONTRIBUTING.md).

## Citation

If you use EveryBox, please cite this repository (GitHub's "Cite this repository" button gives the entry). The cost
and the candidate selection of EveryBox come from LADA, so please cite it as well:

```bibtex
@article{han2023lada,
  title   = {The Lightweight Anchor Dynamic Assignment Algorithm for Object Detection},
  author  = {Han, Ping and Zhuang, Xujun and Zuo, Huahong and Lou, Ping and Chen, Xiao},
  journal = {Sensors},
  volume  = {23},
  number  = {14},
  pages   = {6306},
  year    = {2023},
  doi     = {10.3390/s23146306}
}
```

Related work: TOOD/TAL ([arXiv:2108.07755](https://arxiv.org/abs/2108.07755)), from which EveryBox takes its class
target; PAA ([arXiv:2007.08103](https://arxiv.org/abs/2007.08103)), ATSS
([arXiv:1912.02424](https://arxiv.org/abs/1912.02424)) and FCOS ([arXiv:1904.01355](https://arxiv.org/abs/1904.01355)),
on which LADA builds; and [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). Datasets: Ultralytics
Construction-PPE and African Wildlife, CC BY 4.0; the photo in the animation is from COCO.

## License

[GNU Affero General Public License v3.0](https://github.com/mevlt01001/EveryBox/blob/main/LICENSE) (AGPL-3.0), the license of Ultralytics, on which this repository
builds.
