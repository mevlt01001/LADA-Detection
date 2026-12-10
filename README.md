# LADA-Detection: LADA+ label assignment for Ultralytics YOLO

LADA+ is a label assigner for [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO detection models, based
on the **Lightweight Anchor Dynamic Assignment (LADA)** algorithm of
[Han et al., Sensors 2023](https://doi.org/10.3390/s23146306). It replaces Ultralytics' default Task-Aligned Assigner
(TAL) during training, and you enable it by passing one trainer class to `model.train`. The trained weights are plain
Ultralytics checkpoints: prediction and export do not need this repository.

**When to use it:** on datasets with many small objects, LADA+ finds more objects than TAL (about 1 point higher
mAP50). On datasets of large objects it is about 1 point below TAL; there, use the option `reg_weight=3` or keep TAL.

- [Quick start](#quick-start)
- [Results](#results)
- [How it works](#how-it-works)
- [Options](#options)
- [Reproducing](#reproducing)
- [Citation](#citation)
- [License](#license)

## Quick start

```bash
git clone https://github.com/mevlt01001/LADA-Detection.git
cd LADA-Detection
pip install -r requirements.txt
```

```python
from ultralytics import YOLO
from modules.ultralytics_trainer import LADADetectionTrainer

model = YOLO("yolo11n.pt")
model.train(data="dataset.yaml", epochs=100, imgsz=640, trainer=LADADetectionTrainer)

# the trained weights are plain Ultralytics checkpoints
model = YOLO("runs/detect/train/weights/best.pt")
model.predict("image.jpg")
model.export(format="onnx")
```

- Run it from the repository root, so that `modules` can be imported.
- Any dataset in the Ultralytics format works.
- Needs Ultralytics 8.4 or newer. Tested with Python 3.13, PyTorch 2.15 and Ultralytics 8.4.231; a short training
  run was also checked with 8.4.0.
- The training log prints `LADAPlusAssigner enabled (...)` to confirm the assigner.

**Supported models:** detection models that use Ultralytics' `v8DetectionLoss`.

- **Trained and tested:** YOLOv8 and YOLO11.
- **Same loss, not tested:** YOLOv3u, YOLOv5u, YOLOv6, YOLOv9 and YOLO12.
- **Not supported:** YOLOv10 and YOLO26 (end-to-end loss), RT-DETR, and segmentation, pose and OBB models.

## Results

Nano models trained from COCO weights for 30 epochs at 416 × 416 on CPU. The values are validation mAP50 / mAP50-95
of `best.pt`, as a mean over 2 to 4 training seeds.

| Dataset | Model | TAL (default) | LADA+ | LADA+ with `reg_weight=3` |
|---|---|---|---|---|
| Construction-PPE: mostly small objects | YOLO11n | 0.669 / 0.456 | **0.680** / 0.456 | **0.681** / **0.457** |
| Construction-PPE | YOLOv8n | 0.671 / 0.454 | **0.683** / **0.455** | 0.678 / 0.452 |
| African Wildlife: large objects | YOLO11n | **0.944** / **0.771** | 0.934 / 0.765 | 0.942 / **0.771** |

- **[Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe)** (workers and protective
  equipment on construction sites): 31% of the objects are smaller than 16 px.\* LADA+ raises mAP50 over TAL in all 5 paired runs,
  by 0.9 to 1.3 points. mAP50-95 stays the same: LADA+ finds more objects, but does not box them more tightly.
- **[African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife)**: no object is smaller than
  16 px, and the median is 184 px.\* Here LADA+ is below TAL. `reg_weight=3` brings it level with TAL.
- **LADA as in the paper** is below TAL on Construction-PPE: 0.658 / 0.431 with YOLO11n.
- **Cost:** training takes as long as with TAL, and inference does not change.

\* Longer side of the box on the 416 × 416 network input: the image is resized so that its longer side is 416 px,
then padded to a square.

<img src="assets/results.png" width="760" alt="Validation mAP50 and mAP50-95 per epoch for TAL, LADA (paper) and LADA+, YOLO11n on Construction-PPE">

*Validation mAP after every epoch on Construction-PPE with YOLO11n. Lines are the mean of 3 seeds; bands span the
lowest to the highest seed.*

These results are small-scale: two datasets, nano models and short CPU training. Longer GPU training, larger models
and more datasets are still needed. Per-seed results, the ablation, every option tried and all commands are in
[docs/experiments.md](docs/experiments.md). The raw result of every run is in [`results/`](results).

## How it works

### Label assignment

YOLO predicts boxes on three grids laid over the input image, with cells of 8, 16 and 32 pixels (the *strides*). The
center of every cell is an **anchor point**: it predicts one box and one score per class.

![YOLO's three detection grids on a 416 × 416 input, with the anchor points inside one helmet](assets/pyramid_grids.jpg)

During training, the **label assigner** decides which anchor points are the **positives** of each labeled object.
Positives learn to predict that object's class and box; every other anchor point learns "background". An object that
gets no positive is therefore learned as background. The assigner only runs in training, but it directly affects
accuracy.

Ultralytics uses TAL ([TOOD, Feng et al., 2021](https://arxiv.org/abs/2108.07755)). For each object, TAL ranks the
anchor points inside its box by `score^0.5 × IoU^6` of their current prediction and keeps the best 10.

### LADA

LADA ranks candidates by the loss of their current prediction. For each object:

1. **Candidates:** anchor points on the grid levels that fit the object's size, inside a center region of its box.
2. **Cost (CLA):** for each candidate, `class loss + 1.5 × box (GIoU) loss + a penalty for being off-center`.
3. **Selection:** the 9 cheapest candidates per grid level, then the 20 cheapest overall.
4. **Threshold:** candidates cheaper than the mean of those 20 become positives.

On MS COCO, the paper reports 1.66 AP over FCOS, 0.76 over ATSS and 0.24 over PAA with the same model structure.

### LADA+

LADA was built for FCOS-style detectors. LADA+ keeps its cost and selection, and changes four things for YOLO:

- **Every object keeps at least one positive.** When several objects compete for an anchor point, the object with
  the fewest alternatives gets it first; the remaining points go to the object with the lowest cost. Without this,
  small objects inside large ones, such as a helmet on a person, lose all their positives.
- **Overlapping objects share candidates.** LADA first hands each anchor point to the single object it overlaps most,
  which gives a helmet's points to the person around it. LADA+ keeps every object as a candidate.
- **Small boxes count as at least 24 px** when deciding which anchor points are inside them, so small objects get
  candidates on the finer grids.
- **Class target from TAL.** LADA trains a positive's class score toward 1; LADA+ uses TAL's target, which is lower
  for worse boxes. The class score then also reflects box quality, which YOLO needs because it has no separate quality
  branch. This is the largest single gain in the ablation.

On Construction-PPE, with the same trained model, LADA leaves 14% of the objects without any positive and TAL 7%.
LADA+ leaves 1 of 2961.

<img src="assets/assignment_comparison.jpg" width="560" alt="Positives of TAL, LADA and LADA+ on one image">

*Positive anchor points of each assigner on one validation image, colored by object. Red crossed boxes are objects
without a positive: 13 of 37 for TAL, 25 for LADA, 0 for LADA+. Image: Ultralytics Construction-PPE dataset
(CC BY 4.0), cropped and annotated.*

## Options

Set options on a subclass of the trainer:

```python
class MyTrainer(LADADetectionTrainer):
    assigner_kwargs = {"reg_weight": 3.0}

model.train(data="dataset.yaml", trainer=MyTrainer)
```

| Option | What it does | Measured effect |
|---|---|---|
| `reg_weight=3` | doubles the weight of the box loss in the cost | level with TAL on large objects, still above TAL in mAP50 on small ones |
| `select="dynamic_k"` | number of positives per object from its IoUs ([OTA](https://arxiv.org/abs/2103.14259)) | 0.1 to 0.3 points more mAP50-95 on Construction-PPE, no gain on African Wildlife |
| `box_floor=0.1` (trainer attribute) | minimum box loss weight for a positive | more recall, less precision, same mAP |

None is on by default. The other options tried did not help; they are listed in
[docs/experiments.md](docs/experiments.md#options-tried). `LADAPaperDetectionTrainer` trains with LADA as in the
paper.

## Reproducing

```bash
# train TAL, LADA and LADA+ on Construction-PPE with three seeds, then summarize
python benchmark.py --data construction-ppe.yaml --model yolo11n.pt --epochs 30 --imgsz 416 \
    --seeds 0 1 2 --assigners tal lada lada+ --devices cpu
python benchmark.py --summary

# summarize the raw results in this repository
python benchmark.py --summary --project results/construction-ppe-yolo11n

# unit tests
pytest tests
```

The other commands are in [docs/experiments.md](docs/experiments.md#reproducing).

**Repository structure**

```
modules/assigner.py             LADAAssigner (paper) and LADAPlusAssigner (LADA+)
modules/ultralytics_trainer.py  LADADetectionTrainer and LADAPaperDetectionTrainer
modules/visualize.py            figure of the selection stages
tools/assigner_report.py        objects without positives per assigner
benchmark.py                    training benchmark: TAL vs LADA vs LADA+
results/                        raw results of every reported run
docs/experiments.md             detailed results and commands
tests/                          unit tests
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
on which LADA builds; and [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). The papers behind the
options are cited in [docs/experiments.md](docs/experiments.md#options-tried).

Datasets: Ultralytics Construction-PPE and African Wildlife datasets, CC BY 4.0.

## License

This repository is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), the license of
Ultralytics, on which it builds.
