# LADA-Detection: LADA+ label assignment for Ultralytics YOLO

LADA+ is a drop-in label assigner for [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO detection models.
It builds on the **Lightweight Anchor Dynamic Assignment (LADA)** algorithm of
[Han et al., Sensors 2023](https://doi.org/10.3390/s23146306) and replaces Ultralytics' default Task-Aligned Assigner
(TAL) during training. You train through the normal Ultralytics API by passing one trainer class. The result is a
plain Ultralytics checkpoint, so prediction and export need nothing from this repository.

```python
model.train(data="dataset.yaml", epochs=100, imgsz=640, trainer=LADADetectionTrainer)
```

**Results in short:** On the Construction-PPE dataset with YOLO11n (3 seeds per assigner), LADA+ compared with TAL:

- **mAP50:** 0.669 → 0.680, and higher in every paired run, including YOLOv8n.
- **Recall:** 0.613 → 0.626.
- **mAP50-95:** unchanged (0.456).
- **Training time:** unchanged.

LADA implemented as in the paper scores below TAL in the same setup (mAP50 0.658, mAP50-95 0.431). One reason is
that it leaves 14% of the objects without any positive anchor; LADA+ leaves almost none. See [Results](#results) for
the full numbers and their limitations.

## Contents

- [What this repository provides](#what-this-repository-provides)
- [Installation](#installation)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Results](#results)
- [Reproducing the results](#reproducing-the-results)
- [Repository structure](#repository-structure)
- [Citation](#citation)

## What this repository provides

- **LADA+ (`LADAPlusAssigner`):** LADA's candidate selection with four changes for YOLO models (see
  [LADA+](#lada-what-changes-and-why)). Its main addition is that no labeled object is left without a positive
  anchor: in our measurements this cuts the objects left without any positive anchor from 7.0% (TAL) and 14.4%
  (LADA) to 0.03%.
- **LADA as in the paper (`LADAAssigner`):** a reference implementation of the paper's steps (preliminary IoU
  matching, EPCP, CLA, top-k/top-m selection, dynamic loss threshold). It is batched over images and objects and
  computes only the candidate pairs. It serves as the baseline in the benchmarks.
- **Ultralytics integration (`LADADetectionTrainer`):**
  - It is a subclass of Ultralytics' `DetectionTrainer` and swaps only the assigner of the loss.
  - Data loading, augmentation, AMP, EMA, validation and checkpointing are the standard Ultralytics code.
  - Validation losses use the same assigner as training.
- **Evidence tools:**
  - `benchmark.py` trains TAL, LADA and LADA+ on the same data and seeds and reports per-seed differences.
  - `tools/assigner_report.py` counts the objects each assigner leaves without positives.
  - `modules/visualize.py` draws the selection stages for one image.
- **Tests:** 32 unit tests (`pytest`) cover the assigner's steps, edge cases and the Ultralytics loss integration.

## Installation

```bash
git clone https://github.com/mevlt01001/LADA-Detection.git
cd LADA-Detection
pip install -r requirements.txt
```

Requires Python 3.10 or newer. The tested versions are Python 3.13, PyTorch 2.15 and Ultralytics 8.4.231.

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
    assigner_kwargs = {"c3k": 30, "min_size": 16}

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

During training, a detector predicts a class and a box at every point of its feature-map grids (strides 8, 16 and
32 in YOLO). The label assigner decides, for every labeled object, which of these points are positives that learn to
predict it. All other points are negatives for every class. Which points become positives determines what the
network learns, so the assigner has a direct effect on accuracy, although it adds nothing at inference time.

![Feature-map grids at three scales](assets/pyramid_grids.png)

Since YOLOv8, Ultralytics uses TAL ([TOOD, Feng et al., 2021](https://arxiv.org/abs/2108.07755)). TAL ranks the
points inside an object by `score^0.5 * IoU^6` of the current prediction and keeps the top 10.

### LADA (Han et al., 2023)

LADA selects positives in stages, using the loss of the current predictions instead of IoU alone. For every object:

0. **Preliminary matching** (following [PAA](https://arxiv.org/abs/2007.08103)): each point gets a square anchor box
   of 8 strides. It belongs to the object whose box overlaps that anchor box most, with IoU ≥ 0.1.
1. **C1, Equal Proportional Center Prior (EPCP):** points inside the object and inside a center region with the
   object's aspect ratio. The region's short side is 2 × 2.5 strides.
2. **Combined Loss of Anchor (CLA):** for each candidate,
   `focal class loss + 1.5 × GIoU loss + 1.0 × max(dev − 1, 0)`, where
   `dev = |l − r| / (l + r) + |t − b| / (t + b)` measures how far the point is from the object's center.
3. **C2 / C3:** the 9 lowest-CLA candidates per pyramid level, then the 20 lowest overall. The per-level top-k
   follows [ATSS](https://arxiv.org/abs/1912.02424), with CLA in place of center distance.
4. **Dynamic Loss Threshold (DLT):** candidates with a CLA below the mean of C3 become positives, with class target 1.

On MS COCO with the same model structure, the paper reports an AP 1.66 points higher than FCOS, 0.76 higher than ATSS
and 0.24 higher than PAA.

### LADA+: what changes and why

LADA was evaluated with FCOS-style detectors. Two properties of YOLO training work against it:

- YOLO has no separate IoU or centerness branch, so its class score also has to rank boxes by quality.
- Datasets such as PPE have many small objects inside large ones, for example a helmet on a person.

LADA+ keeps CLA, the C2/C3 selection and DLT, and changes the following:

| Step | LADA (paper) | LADA+ | Why |
|---|---|---|---|
| Preliminary matching | each point goes to the object with the largest anchor-box IoU | every pair with anchor-box IoU ≥ 0.1 is kept, with no ownership rule; this mainly drops pyramid levels whose anchor boxes are far from the object's size | the largest-IoU rule hands the points of a small object to the large object around it |
| Conflicts | decided by the preliminary matching | a point positive for several objects goes to the lowest-CLA one, **but every object keeps at least one positive** | without this, small objects inside large ones lose all their positives (see [Objects left without a positive](#objects-left-without-a-positive)) |
| Small objects in C1 | box as labeled | sides enlarged to at least 24 px for the inside test | gives small objects candidates on the fine levels (TAL enlarges small objects too) |
| Class target of a positive | 1 | TAL's normalized alignment score | the class score then reflects box quality, and the Ultralytics loss gains are tuned for this scale |

The per-object guarantee does not help on its own. Added to TAL, it rescued only 2 of the 207 objects TAL loses. TAL
gives a point whose predicted box does not overlap the object a score of zero, so such an object has no candidate to
keep. In LADA+ it works because CLA ranks candidates even when their predicted boxes do not overlap the object yet.

<img src="assets/lada_plus_stages.jpg" width="760" alt="LADA+ selection stages, one row per pyramid level">

*LADA+ selection stages on one validation image, one row per pyramid level. Each color is one labeled object; the
dots are its candidates at each stage. Drawn with `python -m modules.visualize`.*

## Results

### Setup

| Item | Value |
|---|---|
| Dataset | [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe): 800 training and 200 validation images, 12 classes, 2961 validation objects (913 of them smaller than 16 px at 416 px input) |
| Models | YOLO11n and YOLOv8n, from COCO-pretrained weights |
| Training | 30 epochs, 416 px, batch 16, Ultralytics defaults otherwise, `deterministic=True` |
| Hardware | CPU (4 cores) |
| Seeds | YOLO11n: TAL and LADA+ 3 seeds each, LADA (paper) 1 seed. YOLOv8n: TAL and LADA+ 2 seeds each |
| Reported values | final validation metrics of `best.pt` |

### Accuracy

| Model | Assigner | Runs | mAP50 | mAP50-95 | Precision | Recall | Minutes per run |
|---|---|---|---|---|---|---|---|
| YOLO11n | TAL (Ultralytics default) | 3 | 0.669 ± 0.002 | **0.456** ± 0.001 | **0.850** | 0.613 | 32.8 |
| YOLO11n | LADA (paper) | 1 | 0.658 | 0.431 | 0.818 | 0.601 | 34.2 |
| YOLO11n | **LADA+** | 3 | **0.680** ± 0.003 | **0.456** ± 0.000 | 0.826 | **0.626** | 33.3 |
| YOLOv8n | TAL (Ultralytics default) | 2 | 0.671 ± 0.004 | 0.454 ± 0.004 | **0.828** | 0.615 | 31.4 |
| YOLOv8n | **LADA+** | 2 | **0.683** ± 0.002 | **0.455** ± 0.003 | 0.823 | **0.633** | 32.4 |

Mean ± standard deviation over seeds.

<img src="assets/results.png" width="560" alt="Final validation mAP per run: one dot per seed for TAL, LADA (paper) and LADA+">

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
- **LADA (paper):** 1.1 points below TAL in mAP50 and 2.6 in mAP50-95 on this dataset.

### Ablation

Each LADA+ change switched off in turn (YOLO11n, seed 0, one run each):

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

### Objects left without a positive

An object that gets no positive anchor contributes nothing to the loss in that iteration. If all its positives have
a zero class target, its box loss weight is zero too. The table below counts both on the 200 validation images,
assigned with the same trained YOLO11n weights (TAL seed 0) for all three assigners:

| Assigner | Objects with no positive | of which smaller than 16 px | Objects with zero loss weight | Positives per object |
|---|---|---|---|---|
| TAL | 207 (7.0%) | 201 of 913 | 224 (7.6%) | 6.69 |
| LADA (paper) | 425 (14.4%) | 410 of 913 | 425 (14.4%) | 4.10 |
| **LADA+** | **1 (0.03%)** | **1 of 913** | **136 (4.6%)** | 6.06 |

![Positives of TAL, LADA and LADA+ on one image](assets/assignment_comparison.jpg)
*The validation image with the largest difference between LADA and LADA+. Dots are positive anchors, colored by
object. Red crossed boxes are objects without a positive: 13 of 37 for TAL, 25 for LADA, 0 for LADA+. Drawn with
`tools/assigner_report.py`. Image: Ultralytics Construction-PPE dataset (CC BY 4.0), cropped and annotated.*

### Cost

- **Training time:** the same within noise: 32.8 (TAL) and 33.3 (LADA+) minutes per YOLO11n run.
- **Assigner call:** at batch size 1 on CPU, 1.8 ms (TAL) and 2.5 ms (LADA+) per image. Both are small next to the
  forward and backward pass.
- **Inference:** nothing changes, since the assigner is only used in training.

### Limitations

- **Scale:** one dataset, nano models, 30 epochs at 416 px on CPU. GPU runs with longer schedules, larger models and
  other datasets (e.g. COCO) are still needed before drawing general conclusions.
- **mAP50-95:** LADA+ improves mAP50 and recall, not mAP50-95.
- **Seeds:** the ablation uses one seed, and the LADA (paper) row has one run.
- **Reproducibility:** the runs above were made with an experiment script that calls the same trainers as
  `benchmark.py` with the same settings. `benchmark.py` itself was checked only with short runs.

## Reproducing the results

```bash
# accuracy table: Construction-PPE is downloaded by Ultralytics on first use
python benchmark.py --data construction-ppe.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 2 --assigners tal lada lada+ --devices cpu
python benchmark.py --summary   # mean ± std and per-seed differences

# objects without positives, and the comparison figure
python tools/assigner_report.py --weights runs/benchmark/yolo11n_tal_s0/weights/best.pt \
    --images path/to/construction-ppe/images/val --imgsz 416 --figure assignment.png

# selection stages for one image
python -m modules.visualize --weights runs/benchmark/yolo11n_tal_s0/weights/best.pt --imgsz 416 \
    --image path/to/construction-ppe/images/val/ultralytics-ppe-nov2026-100.jpg --out stages.png

# unit tests
pytest tests
```

On GPUs, `--devices 0 1` runs one training per GPU in parallel (e.g. Kaggle 2× T4).

## Repository structure

```
modules/
  assigner.py             LADAAssigner (paper) and LADAPlusAssigner (LADA+)
  ultralytics_trainer.py  LADADetectionTrainer (LADA+) and LADAPaperDetectionTrainer
  visualize.py            selection-stage figure
tools/
  assigner_report.py      objects without positives per assigner, comparison figure
benchmark.py              TAL vs LADA vs LADA+ training benchmark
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
- **Ultralytics YOLO:** https://github.com/ultralytics/ultralytics.

Dataset: Ultralytics Construction-PPE Dataset, Ultralytics team, CC BY 4.0.
