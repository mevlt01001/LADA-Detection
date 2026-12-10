# LADA-Detection: LADA+ label assignment for Ultralytics YOLO

LADA+ is a label assigner for [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO detection models. It
builds on the **Lightweight Anchor Dynamic Assignment (LADA)** algorithm of
[Han et al., Sensors 2023](https://doi.org/10.3390/s23146306) and replaces Ultralytics' default Task-Aligned Assigner
(TAL) during training only. You train through the normal Ultralytics API by passing one trainer class. The result is
a plain Ultralytics checkpoint, so prediction and export need nothing from this repository.

```python
model.train(data="dataset.yaml", epochs=100, imgsz=640, trainer=LADADetectionTrainer)
```

**Results in short** (nano models, 30 epochs on CPU, several seeds; see [Results](#results) for details and
limitations):

| Dataset | Objects | LADA+ vs TAL |
|---|---|---|
| [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) | mostly small: 31% are under 16 px* | **mAP50 0.669 → 0.680** (higher in all 5 paired runs, YOLO11n and YOLOv8n), recall 0.613 → 0.626, mAP50-95 unchanged (0.456) |
| [African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife) | large: median 184 px*, none under 16 px | **lower**: mAP50 0.944 → 0.934, mAP50-95 0.771 → 0.765 |

\* Longer side of the labeled box on the 416 × 416 network input (see [Setup](#setup)).

LADA+ helps on datasets with many small objects; on datasets of large objects it is below TAL. The option
`reg_weight=3` (twice the weight of the box term in LADA's cost) closes most of that gap and still beats TAL in mAP50
on Construction-PPE (see [Experimental options](#experimental-options)).
LADA implemented as in the paper scores below TAL on Construction-PPE (mAP50 0.658, mAP50-95 0.431). On a trained
model it leaves 14% of the objects without any positive anchor point, while LADA+ leaves 1 of 2961. Training time is
unchanged.

## Contents

- [What this repository provides](#what-this-repository-provides)
- [Installation](#installation)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Results](#results)
- [Experimental options](#experimental-options)
- [Reproducing the results](#reproducing-the-results)
- [Repository structure](#repository-structure)
- [Citation](#citation)

## What this repository provides

- **LADA+ (`LADAPlusAssigner`):** LADA's candidate selection with four changes for YOLO models (see
  [LADA+](#lada-what-changes-and-why)). Its main addition: every labeled object keeps at least one positive anchor
  point.
- **LADA as in the paper (`LADAAssigner`):** a reference implementation of the paper's steps (preliminary IoU
  matching, EPCP, CLA, top-k/top-m selection, dynamic loss threshold). It is batched over images and objects and
  computes only the candidate pairs. It serves as the baseline in the benchmarks.
- **Ultralytics integration (`LADADetectionTrainer`):**
  - It is a subclass of Ultralytics' `DetectionTrainer` and swaps only the assigner of the loss.
  - Data loading, augmentation, AMP, EMA, validation and checkpointing are the standard Ultralytics code.
  - Validation losses use the same assigner as training.
- **Evidence:**
  - `benchmark.py` trains TAL, LADA and LADA+ on the same data and seeds and reports per-seed differences.
  - `tools/assigner_report.py` counts the objects each assigner leaves without positives.
  - `modules/visualize.py` draws the selection stages for one image.
  - `results/` holds the raw results of every training run reported below.
- **Experimental options:** dynamic-k selection, a box loss weight floor, quality focal and varifocal class losses,
  and others from the label-assignment literature, with their measured effect (see
  [Experimental options](#experimental-options)). None is on by default.
- **Tests:** 42 unit tests (`pytest`) cover the assigner's steps, edge cases, the options and the Ultralytics loss
  integration.

## Installation

```bash
git clone https://github.com/mevlt01001/LADA-Detection.git
cd LADA-Detection
pip install -r requirements.txt
```

Requires Python 3.10 or newer. Tested with Python 3.13, PyTorch 2.15 and Ultralytics 8.4.231. Older Ultralytics
versions are untested: the loss internals that LADA+ plugs into have changed between releases.

## Usage

Run from the repository root, so that `modules` can be imported:

```python
from ultralytics import YOLO
from modules.ultralytics_trainer import LADADetectionTrainer

model = YOLO("yolo11n.pt")
model.train(data="dataset.yaml", epochs=100, batch=24, imgsz=640, trainer=LADADetectionTrainer)
model.predict("image.jpg")

# trained weights are plain Ultralytics checkpoints
model = YOLO("runs/detect/train/weights/best.pt")
model.predict("image.jpg")
model.export(format="onnx")
```

The training log confirms the assigner, e.g.
`LADAPlusAssigner enabled (c2k=9, c3k=20, soft_target=align, ..., min_size=24.0, match=cla, keep_all_gts=True)`.
Any dataset in the standard Ultralytics format (`data.yaml`, `images/`, `labels/`) works as is. Loading the trained
`best.pt` does not import this repository.

**Settings.** To change the assigner's settings, subclass the trainer:

```python
class MyTrainer(LADADetectionTrainer):
    assigner_kwargs = {"select": "dynamic_k"}  # arguments of LADAPlusAssigner

model.train(data="dataset.yaml", trainer=MyTrainer)
```

`LADAPaperDetectionTrainer` trains with LADA as in the paper.

**Supported models.** Detection models whose loss is Ultralytics' `v8DetectionLoss`:

- **Tested in training:** YOLOv8 and YOLO11.
- **Same loss, but not trained with LADA+:** YOLOv3u, YOLOv5u, YOLOv6, YOLOv9 and YOLO12.
- **Not supported:** YOLOv10 and YOLO26 (their two-branch end-to-end loss), RT-DETR (Hungarian matching), and the
  segmentation, pose and OBB tasks.

## How it works

### Label assignment

YOLO predicts boxes on three grids laid over the input image, with cells of 8, 16 and 32 pixels (the *strides*). On
a 416 × 416 input these are 52 × 52, 26 × 26 and 13 × 13 grids. The center of every cell is an **anchor point**:
it predicts one box and one score per class.

![YOLO's three detection grids on a 416 × 416 input, with the anchor points inside one helmet](assets/pyramid_grids.jpg)

During training, the label assigner decides, for every labeled object, which anchor points are its **positives**:
they are trained to predict that object's class and box. Every other anchor point is trained as background. So an
object that gets no positive is not ignored, it is taught as background. The assigner has a direct effect on
accuracy, although it adds nothing at inference time.

Since YOLOv8, Ultralytics uses TAL ([TOOD, Feng et al., 2021](https://arxiv.org/abs/2108.07755)). TAL takes the
anchor points inside an object's box, ranks them by `score^0.5 × IoU^6` of their current prediction, and keeps the top
10. The class target of a positive is this alignment value, rescaled so that the object's best positive gets its IoU.

### LADA (Han et al., 2023)

LADA selects positives in stages, using the loss of the current predictions instead of IoU alone. For every object:

0. **Preliminary matching** (following [PAA](https://arxiv.org/abs/2007.08103)): each anchor point gets a square box,
   8 strides wide and centered on it. The point belongs to the object whose box overlaps that square most, with
   IoU ≥ 0.1. In effect, this picks the grid levels whose cell size fits the object.
1. **C1, Equal Proportional Center Prior (EPCP):** anchor points inside the object's box and inside a center region
   with the object's aspect ratio. The region reaches 2.5 strides from the center along the object's shorter side, and
   proportionally further along the longer side.
2. **Combined Loss of Anchor (CLA):** for each candidate,
   `focal class loss + 1.5 × GIoU loss + 1.0 × max(dev − 1, 0)`, where
   `dev = |l − r| / (l + r) + |t − b| / (t + b)` (l, r, t, b: distances from the point to the box sides) is 0 at the
   box center and grows toward the sides.
3. **C2 / C3:** the 9 lowest-CLA candidates per grid level, then the 20 lowest overall. The per-level top-k follows
   [ATSS](https://arxiv.org/abs/1912.02424), with CLA in place of center distance.
4. **Dynamic Loss Threshold (DLT):** candidates with a CLA below the mean of C3 become positives, with class target 1.

On MS COCO with the same model structure, the paper reports an AP 1.66 points higher than FCOS, 0.76 higher than ATSS
and 0.24 higher than PAA.

### LADA+: what changes and why

LADA was evaluated with FCOS-style detectors. Two properties of YOLO training work against it:

- YOLO has no separate IoU or centerness branch, so its class score also has to rank boxes by quality.
- Datasets such as Construction-PPE have many small objects inside large ones, for example a helmet on a person.

LADA+ keeps CLA, the C2/C3 selection and DLT, and changes the following:

| Step | LADA (paper) | LADA+ | Why |
|---|---|---|---|
| Preliminary matching | each anchor point goes to the object with the largest IoU | every pair with IoU ≥ 0.1 is kept; this still drops grid levels whose cell size is far from the object's size, but no longer hands points between objects | the largest-IoU rule hands the points of a small object to the large object around it |
| Conflicts | decided by the preliminary matching | an anchor point positive for several objects goes to the lowest-CLA one, **but every object keeps at least one positive** | without this, small objects inside large ones lose all their positives (see [Objects left without a positive](#objects-left-without-a-positive)) |
| Small objects in C1 | box as labeled | box sides enlarged to at least 24 px for the inside test | gives small objects candidates on the finer grids (TAL enlarges small boxes too) |
| Class target of a positive | 1 | TAL's alignment value (see [Label assignment](#label-assignment)) | the class score then reflects box quality, and the Ultralytics loss gains are tuned for this scale |

The per-object guarantee does not help on its own. Added to TAL, it rescued only 2 of the 207 objects TAL loses. TAL
gives an anchor point whose predicted box does not overlap the object an alignment value of zero, so such an object
has no candidate to keep. In LADA+ it works because CLA ranks candidates even when their predicted boxes do not
overlap the object yet.

<img src="assets/lada_plus_stages.jpg" width="760" alt="LADA+ selection stages, one row per grid level">

*LADA+ selection stages on one validation image, one row per grid level. Each color is one labeled object; the dots
are its candidate anchor points at each stage. Drawn with `python -m modules.visualize`.*

## Results

### Setup

| Item | Value |
|---|---|
| Datasets | [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe): 800 training and 200 validation images, 12 classes, 2961 validation objects. [African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife): 1027 training and 220 validation images, 4 classes, 388 validation objects |
| Models | YOLO11n and YOLOv8n, from COCO-pretrained weights |
| Training | 30 epochs, input 416 × 416, batch 16, Ultralytics defaults otherwise, `deterministic=True` |
| Hardware | CPU (4 cores) |
| Reported values | validation metrics of `best.pt` at the end of training; mean ± standard deviation over seeds |

**Object size.** Sizes are measured on the network input: the image is resized so that its longer side is 416 px,
then padded to 416 × 416, and the boxes are scaled with it. An object is **small** when the longer side of its box is
under 16 px there, that is under 3.8% of the image's longer side.

| Validation set | Small (< 16 px) | 16–64 px | ≥ 64 px | Median longer side |
|---|---|---|---|---|
| Construction-PPE | 913 (31%) | 1455 (49%) | 593 (20%) | 29 px |
| African Wildlife | 0 | 37 (10%) | 351 (90%) | 184 px |

### Construction-PPE

| Model | Assigner | Seeds | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| YOLO11n | TAL (Ultralytics default) | 3 | 0.669 ± 0.002 | **0.456** ± 0.001 | **0.850** | 0.613 |
| YOLO11n | LADA (paper) | 1 | 0.658 | 0.431 | 0.818 | 0.601 |
| YOLO11n | **LADA+** | 3 | **0.680** ± 0.003 | **0.456** ± 0.000 | 0.826 | **0.626** |
| YOLOv8n | TAL (Ultralytics default) | 2 | 0.671 ± 0.004 | 0.454 ± 0.004 | **0.828** | 0.615 |
| YOLOv8n | **LADA+** | 2 | **0.683** ± 0.002 | **0.455** ± 0.003 | 0.823 | **0.632** |

<img src="assets/results.png" width="760" alt="Validation mAP50 and mAP50-95 per epoch for TAL, LADA (paper) and LADA+, YOLO11n on Construction-PPE">

*Validation mAP after every epoch, as Ultralytics logs it during training (lines: mean of 3 seeds, bands: lowest to
highest seed). LADA+'s mean mAP50 is at or above TAL's in every epoch; in mAP50-95 the two stay within 0.6 points of
each other. LADA (paper) is below both in all but one epoch.*

Paired by seed, LADA+ minus TAL in percentage points:

| Model | mAP50 | mAP50-95 | Recall | Precision |
|---|---|---|---|---|
| YOLO11n (seeds 0, 1, 2) | +1.28, +1.30, +0.85 | −0.15, −0.10, −0.02 | −1.36, +2.50, +2.67 | +3.13, −3.58, −6.68 |
| YOLOv8n (seeds 0, 1) | +1.30, +1.01 | +0.16, −0.05 | +2.07, +1.38 | −2.45, +1.33 |

What the numbers show:

- **mAP50:** LADA+ is higher in all 5 paired runs, by 0.9 to 1.3 points. The gap is larger than the spread between
  seeds.
- **mAP50-95:** within ±0.2 points of TAL. LADA+ finds more objects but does not localize them more tightly.
- **Precision and recall:** recall is higher in 4 of 5 runs and precision lower in 3 of 5. Both are measured at a
  single confidence threshold and vary a lot between seeds.
- **LADA (paper):** 1.1 points below TAL in mAP50 and 2.6 in mAP50-95.

### African Wildlife

Large animals: no object under 16 px, and 90% at least 64 px long. YOLO11n:

| Assigner | Seeds | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| TAL (Ultralytics default) | 4 | **0.944** ± 0.007 | **0.771** ± 0.008 | 0.934 | 0.881 |
| **LADA+** | 4 | 0.934 ± 0.006 | 0.765 ± 0.005 | 0.935 | 0.873 |
| LADA+ with `reg_weight=3` | 4 | 0.942 ± 0.011 | **0.771** ± 0.008 | **0.947** | **0.884** |

- **LADA+ is below TAL** by 1.0 point in mAP50 (in all 4 paired seeds) and 0.6 in mAP50-95 (in 2 of 4). The
  spread between seeds is large: TAL's mAP50-95 ranges from 0.764 to 0.782.
- **Why it does not help here:** the per-object guarantee and the small-object enlargement carry LADA+'s gain on
  Construction-PPE. On this dataset they have nothing to do, because TAL already gives every animal positives.
- **What we checked:** LADA+ gives these objects about as many positives as TAL, from the same grid levels. What
  remains different is which anchor points are chosen, and the cost that ranks them.
- **What closes the gap:** doubling the weight of the box (GIoU) term in CLA, from the paper's 1.5 to 3
  (`reg_weight=3`), so that box quality counts more when candidates are ranked. LADA+ is then level with TAL here and
  above default LADA+ in 3 of 4 seeds, in both metrics. On Construction-PPE it still beats TAL in mAP50 (see
  [Experimental options](#experimental-options)).

### Objects left without a positive

As explained in [Label assignment](#label-assignment), an object without a positive is trained as background. An
object whose positives all have a class target of zero gets no box loss either, because Ultralytics weights the box
loss by the class target. The table below counts both on the 200 Construction-PPE validation images. All three
assigners are applied to the predictions of the same YOLO11n at the end of its training (TAL, seed 0), so they see the
same predictions. Counts during training, while the predictions are still poor, were not measured.

| Assigner | Objects with no positive | of which small (< 16 px) | Objects with zero loss weight | Positives per object |
|---|---|---|---|---|
| TAL | 207 (7.0%) | 201 of 913 | 224 (7.6%) | 6.69 |
| LADA (paper) | 425 (14.4%) | 410 of 913 | 425 (14.4%) | 4.10 |
| **LADA+** | **1 (0.03%)** | **1 of 913** | **136 (4.6%)** | 6.06 |

![Positives of TAL, LADA and LADA+ on one image](assets/assignment_comparison.jpg)
*The validation image with the largest difference between LADA and LADA+. Dots are positive anchor points, colored by
object. Red crossed boxes are objects without a positive: 13 of 37 for TAL, 25 for LADA, 0 for LADA+. Drawn with
`tools/assigner_report.py`. Image: Ultralytics Construction-PPE dataset (CC BY 4.0), cropped and annotated.*

### Ablation

Each LADA+ change switched off in turn (YOLO11n on Construction-PPE, seed 0, one run each):

| Variant | mAP50 | mAP50-95 |
|---|---|---|
| LADA+ | 0.679 | 0.456 |
| without the TAL class target (IoU target instead) | 0.660 | 0.438 |
| without the per-object guarantee | 0.669 | 0.452 |
| without the 24 px enlargement | 0.679 | 0.453 |
| LADA (paper) | 0.658 | 0.431 |
| TAL | 0.667 | 0.458 |

- **Class target:** the largest single effect. Without it, mAP50 drops by 1.9 points and mAP50-95 by 1.8.
- **Per-object guarantee:** carries the mAP50 gain over TAL. Without it, LADA+ falls back to TAL's mAP50.
- **24 px enlargement:** has no measurable effect here, because the guarantee already covers small objects.

These are single runs, so differences below about 0.3 points are within noise.

### Cost

- **Training time:** the same within noise: 32.8 (TAL) and 33.3 (LADA+) minutes per YOLO11n run on Construction-PPE.
- **Assigner call:** at batch size 1 on CPU, 1.8 ms (TAL) and 2.5 ms (LADA+) per image. Both are small next to the
  forward and backward pass.
- **Inference:** nothing changes, since the assigner is only used in training.

### Limitations

- **Scale:** two datasets, nano models, 30 epochs at 416 px on CPU. GPU runs with longer schedules, larger models and
  other datasets (e.g. COCO) are still needed before drawing general conclusions.
- **Where it helps:** LADA+ improves mAP50 and recall on a dataset with many small objects, not mAP50-95, and it is
  below TAL on a dataset of large objects.
- **Seeds:** 2 to 4 per setting; the ablation and the LADA (paper) row have one run each.
- **Scripts:** the Construction-PPE baselines (TAL, LADA, LADA+ seeds 1 and 2, YOLOv8n) and the ablation were run with
  an earlier experiment script that calls the same trainers with the same settings. All other runs, African Wildlife
  included, used `benchmark.py`, which reproduced the earlier LADA+ seed 0 result exactly (mAP50 0.6794,
  mAP50-95 0.4560). Each row of `results/` names its script.

## Experimental options

These options come from later label-assignment work. Each was trained once with YOLO11n on Construction-PPE (seed 0)
and compared with LADA+ (mAP50 0.679, mAP50-95 0.456):

| Option | Idea | mAP50 | mAP50-95 |
|---|---|---|---|
| `select="dynamic_k"` | the number of positives per object is the sum of its 10 best IoUs ([OTA](https://arxiv.org/abs/2103.14259), [YOLOX](https://arxiv.org/abs/2107.08430)) | **0.684** | **0.459** |
| `select="dynamic_k", dk_min=3` | the same, with at least 3 positives | 0.678 | 0.457 |
| `box_floor=0.1` | box loss weight of a positive at least 0.1, class target unchanged ([DDOD](https://arxiv.org/abs/2107.02963)) | 0.683 | 0.456 |
| `dynamic_k` and `box_floor=0.1` | both | 0.675 | 0.455 |
| `reg_weight=3` | GIoU term of CLA weighted 3 instead of the paper's 1.5, so box quality counts more in the ranking | 0.678 | 0.453 |
| `cls_cost="soft"` | soft class cost in CLA ([RTMDet](https://arxiv.org/abs/2212.07784)) | 0.677 | 0.450 |
| `c2k=13, c3k=30` | more candidates per level and overall | 0.673 | 0.450 |
| `prior_epochs=5` | in the first 5 epochs, candidates also count as overlapping by the IoU of an object-sized box centered on the anchor point; this help fades out to zero (warm-up as in TOOD and [PP-YOLOE](https://arxiv.org/abs/2203.16250)) | 0.679 | 0.448 |
| `cls_loss="vfl"` | varifocal class loss ([VFNet](https://arxiv.org/abs/2008.13367)) | 0.527 | 0.353 |
| `cls_loss="qfl"` | quality focal class loss ([GFL](https://arxiv.org/abs/2006.04388)) | stopped at epoch 18: 0.367 mAP50-95 (LADA+: 0.429) | |

Two options were trained with more seeds and on the second dataset: `dynamic_k`, the only one above LADA+ in this
screen, and `reg_weight=3`, tried after the African Wildlife results:

| Setting | TAL | LADA+ | LADA+ with `dynamic_k` | LADA+ with `reg_weight=3` |
|---|---|---|---|---|
| Construction-PPE, YOLO11n, 3 seeds | 0.669 / 0.456 | 0.680 / 0.456 | **0.681** / **0.459** | **0.681** / 0.457 |
| Construction-PPE, YOLOv8n, 2 seeds | 0.671 / 0.454 | **0.683** / 0.455 | 0.681 / **0.456** | 0.678 / 0.452 |
| African Wildlife, YOLO11n, 4 seeds | **0.944** / **0.771** | 0.934 / 0.765 | 0.935 / 0.762 | 0.942 / **0.771** |

*mAP50 / mAP50-95, mean over seeds.*

On Construction-PPE, `dynamic_k` has a higher mAP50-95 than both TAL and LADA+ in all 5 paired runs, but by only 0.05
to 0.55 points. On African Wildlife its mAP50-95 is below TAL's in 3 of 4 seeds and not above LADA+'s in any. It
therefore stays an option, not the default.

`reg_weight=3` closes most of the gap to TAL on African Wildlife: it is level with TAL there and above LADA+ in 3 of 4
seeds. On Construction-PPE its mAP50 stays above TAL's in all 5 runs. Compared with default LADA+, it is about equal
with YOLO11n but slightly lower with YOLOv8n (by 0.5 points in mAP50 and 0.3 in mAP50-95, in both seeds). So it is
not the default, but it is the first option to try on a dataset of mostly large objects.

- **Class losses:** VFL and QFL scale the class loss down a lot, and the Ultralytics loss gains are tuned for BCE, so
  both lose badly as they are; they would need their own loss gain.
- **Box weight floor:** raises recall and lowers precision by about 4 points each, with no net change in mAP.

To use an option, set it on a trainer subclass; `cls_loss`, `box_floor` and `prior_epochs` are trainer attributes,
the others are assigner arguments:

```python
class MyTrainer(LADADetectionTrainer):
    assigner_kwargs = {"reg_weight": 3.0}  # an assigner argument
    box_floor = 0.1                        # a trainer attribute
```

## Reproducing the results

```bash
# Construction-PPE table (Ultralytics downloads the dataset on first use)
python benchmark.py --data construction-ppe.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 2 --assigners tal lada lada+ --devices cpu
python benchmark.py --summary   # mean ± std and per-seed differences

# African Wildlife table
python benchmark.py --data african-wildlife.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 2 3 --assigners tal lada+ --devices cpu --project runs/wild

# an experimental option, e.g. dynamic_k
python benchmark.py --data construction-ppe.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 --assigners lada+ --assigner-kwargs '{"select": "dynamic_k"}' --tag dynk --devices cpu

# the tables above, from the raw results in this repository
python benchmark.py --summary --project results/construction-ppe-yolo11n

# objects without positives, and the comparison figure
python tools/assigner_report.py --weights runs/benchmark/yolo11n_tal_s0/weights/best.pt \
    --images path/to/construction-ppe/images/val --imgsz 416 --figure assignment.png

# selection stages for one image
python -m modules.visualize --weights runs/benchmark/yolo11n_tal_s0/weights/best.pt --imgsz 416 \
    --image path/to/construction-ppe/images/val/ultralytics-ppe-nov2026-100.jpg --out stages.png

# unit tests
pytest tests
```

The runs in this README used `--batch 16 --workers 3 --extra '{"cache": "ram", "plots": false}'`. On GPUs,
`--devices 0 1` runs one training per GPU in parallel (e.g. Kaggle 2× T4).

## Repository structure

```
modules/
  assigner.py             LADAAssigner (paper) and LADAPlusAssigner (LADA+)
  ultralytics_trainer.py  LADADetectionTrainer (LADA+), LADAPaperDetectionTrainer, class loss options
  visualize.py            selection-stage figure
tools/
  assigner_report.py      objects without positives per assigner, comparison figure
benchmark.py              TAL vs LADA vs LADA+ training benchmark
results/                  raw results of the runs in this README, one folder per dataset and model
tests/                    unit tests
assets/                   figures used in this README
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

Related work used here:

- **TOOD / TAL:** C. Feng, Y. Zhong, Y. Gao, M. R. Scott, W. Huang, *TOOD: Task-aligned One-stage Object Detection*,
  ICCV 2021, [arXiv:2108.07755](https://arxiv.org/abs/2108.07755). LADA+ borrows its class target.
- **PAA:** K. Kim, H. S. Lee, *Probabilistic Anchor Assignment with IoU Prediction for Object Detection*, ECCV 2020,
  [arXiv:2007.08103](https://arxiv.org/abs/2007.08103).
- **ATSS:** S. Zhang, C. Chi, Y. Yao, Z. Lei, S. Z. Li, *Bridging the Gap Between Anchor-based and Anchor-free
  Detection via Adaptive Training Sample Selection*, CVPR 2020, [arXiv:1912.02424](https://arxiv.org/abs/1912.02424).
- **FCOS:** Z. Tian, C. Shen, H. Chen, T. He, *FCOS: Fully Convolutional One-Stage Object Detection*, ICCV 2019,
  [arXiv:1904.01355](https://arxiv.org/abs/1904.01355).
- **Experimental options:** OTA [arXiv:2103.14259](https://arxiv.org/abs/2103.14259), YOLOX
  [arXiv:2107.08430](https://arxiv.org/abs/2107.08430), DDOD [arXiv:2107.02963](https://arxiv.org/abs/2107.02963),
  RTMDet [arXiv:2212.07784](https://arxiv.org/abs/2212.07784), PP-YOLOE
  [arXiv:2203.16250](https://arxiv.org/abs/2203.16250), VFNet [arXiv:2008.13367](https://arxiv.org/abs/2008.13367),
  GFL [arXiv:2006.04388](https://arxiv.org/abs/2006.04388).
- **Ultralytics YOLO:** https://github.com/ultralytics/ultralytics.

Datasets: Ultralytics Construction-PPE Dataset and Ultralytics African Wildlife Dataset, Ultralytics team, CC BY 4.0.
Figures that show dataset images are cropped and annotated.
