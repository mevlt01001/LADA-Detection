# LADA-Detection

Better training for [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) detectors: **find more small
objects**, or **run a lighter model with one output grid instead of three**. You add one argument to
`model.train` (and one call for the single-grid model); the trained weights stay plain Ultralytics checkpoints.

<p align="center">
  <img src="assets/how_it_works.gif" width="640" alt="Animation: YOLO's grids of points, the points each object is given in training by the usual rule (TAL) and by LADA+, the same on a single grid, and the detections of the trained single-grid model">
</p>

<sub>Real data, not a mock-up: TAL and LADA+ applied to the predictions of trained YOLO11n models on a
Construction-PPE validation photo (code: [`tools/assigner_report.py`](tools/assigner_report.py)), then the detections
of the trained single-grid model. Photo: Ultralytics Construction-PPE dataset (CC BY 4.0).</sub>

## What you get

| | What it does | Measured result |
|---|---|---|
| **LADA+ training** | gives every labeled object the points it learns from | **+1.1 mAP50** on a dataset of small objects, in 5 of 5 paired runs; same training time |
| **Single-grid YOLO11** | predicts on one grid instead of three (27% less compute) | **same mAP50** as a 3-grid model of the same compute, **14% faster** on a 4-core CPU |

- **No change at inference.** Training is the only thing that changes. `best.pt` predicts and exports (ONNX,
  TensorRT, ...) with Ultralytics alone.
- **Based on a published method:** LADA ([Han et al., Sensors 2023](https://doi.org/10.3390/s23146306)), adapted
  to YOLO.

## Quick start

```bash
git clone https://github.com/mevlt01001/LADA-Detection.git
cd LADA-Detection
pip install -r requirements.txt
```

**Train any YOLO detector with LADA+**

```python
from ultralytics import YOLO
from modules.ultralytics_trainer import LADADetectionTrainer

model = YOLO("yolo11n.pt")
model.train(data="dataset.yaml", epochs=100, imgsz=640, trainer=LADADetectionTrainer)
```

**Train a single-grid YOLO11**

```python
from modules.single_level import single_level_model
from modules.ultralytics_trainer import LADADetectionTrainer

model = single_level_model("yolo11n.pt")  # COCO-pretrained, saved as yolo11n-p4.pt
model.train(data="dataset.yaml", epochs=100, imgsz=640, trainer=LADADetectionTrainer)
```

**Use the trained model** (no need for this repository)

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
model.predict("image.jpg")
model.export(format="onnx")
```

Run training from the repository root. Any dataset in the Ultralytics format works. Needs Ultralytics 8.4 or newer.

## Results

YOLO11n and YOLOv8n from COCO weights, 30 epochs at 416 × 416 on CPU. Validation mAP50 / mAP50-95 of `best.pt`, mean
over 2 to 4 training seeds.

**LADA+ against the Ultralytics default (TAL)**

| Dataset | Model | TAL | LADA+ |
|---|---|---|---|
| [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe), many small objects | YOLO11n | 0.669 / 0.456 | **0.680** / 0.456 |
| Construction-PPE | YOLOv8n | 0.671 / 0.454 | **0.683** / **0.455** |
| [African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife), large objects | YOLO11n | **0.944** / **0.771** | 0.934 / 0.765 (`reg_weight=3`: 0.942 / **0.771**) |

LADA+ finds more of the small objects; it does not draw tighter boxes (mAP50-95 is the same). On large objects use
`reg_weight=3` or keep TAL.

**Single grid against three grids** (Construction-PPE, YOLO11n). The fair comparison for a cheaper model is the
3-grid model made equally cheap, here with a smaller input. Time: ONNX Runtime, batch 1, 4-core CPU, 4 threads.

| Model | Input | Compute | mAP50 / mAP50-95 | Time |
|---|---|---|---|---|
| 3 grids, TAL | 352 px | 2.0 GFLOPs | 0.630 / **0.413** | 11.2 ms |
| **1 grid, LADA+** | 416 px | 2.0 GFLOPs | **0.633** / 0.400 | **9.6 ms** |
| 1 grid, TAL | 416 px | 2.0 GFLOPs | 0.539 / 0.359 | 9.6 ms |
| 3 grids, TAL | 384 px | 2.4 GFLOPs | 0.652 / **0.439** | 13.8 ms |
| **1 grid, LADA+** | 480 px | 2.7 GFLOPs | **0.661** / 0.423 | **12.3 ms** |
| 3 grids, TAL | 416 px | 2.8 GFLOPs | 0.669 / 0.456 | 14.9 ms |

The single grid gives the same or a higher mAP50 in less time, but places boxes less precisely (mAP50-95 1 to 2
points lower). It needs LADA+: trained with TAL it loses 9 points of mAP50. On one CPU thread it is no faster.

These are small-scale results: two datasets, nano models, short CPU training. Details, per-seed results and every
option tried: [docs/experiments.md](docs/experiments.md) (LADA+) and [docs/single-level.md](docs/single-level.md)
(single grid). The raw result of every run is in [`results/`](results).

## Which one should I use?

- **Many small objects** (people far away, protective equipment, parts): train with **LADA+**.
- **Mostly large objects:** LADA+ with `reg_weight=3`, or keep TAL.
- **The answer is "is it there / how many"** (scored at IoU 0.5) **and the model runs on a CPU:** a **single-grid
  model** with LADA+. For large objects, `single_level_model(..., fuse_p5=True)` with `r=5` (see
  [Options](#options)).
- **Boxes must be tight** (mAP50-95): keep three grids.

## How it works

**Grids and points.** YOLO lays three grids of points over the image, one point every 8, 16 and 32 pixels (the
*strides*). Each point (an *anchor point*) predicts one box and a score per class.

![YOLO's three detection grids on a 416 × 416 input, with the anchor points inside one helmet](assets/pyramid_grids.jpg)

**Label assignment.** In training, a *label assigner* decides which points learn each labeled object (its
*positives*). The other points learn "background", so an object without a positive is learned as background.
Ultralytics uses TAL ([TOOD, Feng et al., 2021](https://arxiv.org/abs/2108.07755)): for each object, the 10 points
inside its box whose current predictions match it best. On Construction-PPE, TAL leaves 7% of the objects without a
positive, most of them small.

**LADA+.** LADA ([Han et al., 2023](https://doi.org/10.3390/s23146306)) ranks candidate points by the loss of their
current prediction. LADA+ keeps that and adapts it to YOLO: every object keeps at least one positive (1 of 2961 is
left without one), an object inside another one, like a helmet on a person, keeps its own points, small boxes get a
wider candidate region, and the class target is taken from TAL.

**Single grid.** With only the 16-pixel grid, 27% of the Construction-PPE objects have no grid point inside.
`single_level_model` lets a point up to one grid step outside a box still predict it (signed box distances, stored in
the model's weights), and the trainer widens the candidate region of small boxes to 40 px.

Step-by-step selection, the ablation and the per-change gains are in [docs/experiments.md](docs/experiments.md) and
[docs/single-level.md](docs/single-level.md).

## Options

Set them on a subclass of the trainer:

```python
class MyTrainer(LADADetectionTrainer):
    assigner_kwargs = {"reg_weight": 3.0}

model.train(data="dataset.yaml", trainer=MyTrainer)
```

| Option | What it does | Measured effect |
|---|---|---|
| `reg_weight=3` | doubles the weight of the box loss in the cost | level with TAL on large objects, still above TAL in mAP50 on small ones |
| `r=5` | candidates within 5 instead of 2.5 grid steps of the object's center | single grid, large objects: +0.3 mAP50 / +0.8 mAP50-95; small objects: -0.9 / -0.8 |
| `select="dynamic_k"` | number of positives per object from its IoUs ([OTA](https://arxiv.org/abs/2103.14259)) | +0.1 to +0.3 mAP50-95 on Construction-PPE, no gain on African Wildlife |
| `min_size=40` | small boxes count as 40 px when choosing candidates | the default for single-grid models when no option is set |

`single_level_model(weights, fuse_p5=False, dfl_offset=1.0)`: `fuse_p5=True` feeds the 32-pixel features into the
grid (+16% compute, tighter boxes on large objects); `dfl_offset` is how far outside a box, in grid steps, a point may
still predict it. `LADAPaperDetectionTrainer` trains with LADA as in the paper; `TALDetectionTrainer` with TAL. The
other options tried are listed in [docs/experiments.md](docs/experiments.md#options-tried).

**Supported models.** LADA+: detection models that use Ultralytics' `v8DetectionLoss`. Trained and tested: YOLOv8 and
YOLO11; same loss, not tested: YOLOv3u, YOLOv5u, YOLOv6, YOLOv9 and YOLO12. Not supported: YOLOv10 and YOLO26
(end-to-end loss), RT-DETR, segmentation, pose and OBB. Single grid: YOLO11 detection models (n to x).

## Reproducing

```bash
# LADA+: TAL, LADA and LADA+ on Construction-PPE, three seeds, then a summary
python benchmark.py --data construction-ppe.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 2 --assigners tal lada lada+ --devices cpu
python benchmark.py --summary

# summaries of the raw results in this repository
python benchmark.py --summary --project results/construction-ppe-yolo11n
python benchmark.py --summary --project results/single-level-construction-ppe

# unit tests
pytest tests
```

The single-grid commands are in [docs/single-level.md](docs/single-level.md#reproducing), the others in
[docs/experiments.md](docs/experiments.md#reproducing).

**Repository layout**

```
modules/assigner.py             LADAAssigner (paper) and LADAPlusAssigner (LADA+)
modules/ultralytics_trainer.py  LADADetectionTrainer, LADAPaperDetectionTrainer, TALDetectionTrainer
modules/single_level.py         single_level_model: YOLO11 with one 16-pixel grid
modules/cfg/                    the single-grid model configurations
tools/                          assignment report, mAP by object size, latency, recall by grid points
benchmark.py                    training benchmark
results/                        raw results of every reported run
docs/                           detailed results and commands
```

## Citation

LADA+ is based on the LADA paper. If you use this repository, please cite it:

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

Related work: TOOD/TAL ([arXiv:2108.07755](https://arxiv.org/abs/2108.07755)), from which LADA+ takes its class
target; PAA ([arXiv:2007.08103](https://arxiv.org/abs/2007.08103)), ATSS
([arXiv:1912.02424](https://arxiv.org/abs/1912.02424)) and FCOS ([arXiv:1904.01355](https://arxiv.org/abs/1904.01355)),
on which LADA builds; and [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). Datasets: Ultralytics
Construction-PPE and African Wildlife, CC BY 4.0.

## License

[GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), the license of Ultralytics, on which this repository
builds.
