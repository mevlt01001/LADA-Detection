"""
Compares the label assignment of TAL (the Ultralytics default) and EveryBox on a labeled image folder, using the
predictions of a trained model:

    python tools/assigner_report.py --weights best.pt --images datasets/ppe/images/val --imgsz 416
    python tools/assigner_report.py --weights best.pt --images datasets/ppe/images/val --figure assignment.png
    python tools/assigner_report.py --weights best.pt --images datasets/ppe/images/val --stages stages.png \
        --image datasets/ppe/images/val/x.jpg

For each assigner it counts the objects that get no positive anchor point (no loss at all) and the objects whose
positives all have a zero class target (no box loss weight either, as the Ultralytics loss weights boxes by the class
target). `--figure` draws the positives of both side by side on the image where TAL leaves the most objects without
one (or on `--image`). `--stages` draws the steps of EveryBox on `--image` (or the first image), one row per grid level.
Labels are read from the YOLO txt next to each image (`images/x.jpg` -> `labels/x.txt`).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.utils import IMG_FORMATS, img2label_paths

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from everybox.assigner import EveryBoxAssigner  # noqa: E402
from everybox.ultralytics_trainer import EveryBoxTrainer, match_dfl  # noqa: E402

SMALL = 16  # px, longest side on the letterboxed image
STAGES = ("candidates", "per_level", "overall", "positives")
TITLES = ("Candidates", "9 cheapest per level", "20 cheapest", "Positives")


def letterbox(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s, left, top


def read_labels(path, w, h, s, left, top, size):
    """YOLO txt (cls cx cy w h, normalized to the original image) -> cls [N], normalized cxcywh on the letterbox."""
    rows = np.loadtxt(path, ndmin=2, dtype=np.float32) if Path(path).exists() else np.zeros((0, 5), np.float32)
    rows = rows[:, :5].reshape(-1, 5)
    boxes = rows[:, 1:].copy()
    boxes[:, [0, 2]] *= w * s / size
    boxes[:, [1, 3]] *= h * s / size
    boxes[:, 0] += left / size
    boxes[:, 1] += top / size
    return torch.from_numpy(rows[:, 0]), torch.from_numpy(boxes)


def load(weights, imgsz):
    model = YOLO(weights).model.float()
    model.args = get_cfg(overrides={"imgsz": imgsz})
    model.train()
    for m in model.modules():  # raw head outputs, but running BN statistics
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
    model.criterion = criterion = match_dfl(model.init_criterion(), model)  # decode boxes with the model's bins
    stride, nc = criterion.stride.tolist(), criterion.nc
    plus = EveryBoxTrainer.SINGLE_LEVEL_KWARGS if len(stride) == 1 else {}  # as the trainer would
    assigners = {"TAL": criterion.assigner, "EveryBox": EveryBoxAssigner(stride, nc, **plus)}
    return model, assigners


@torch.no_grad()
def assigner_inputs(model, image, imgsz):
    """Letterboxed image and the arguments the loss passes to its assigner, or None for an unlabeled image."""
    img0 = cv2.imread(str(image))
    img, s, left, top = letterbox(img0, imgsz)
    cls, boxes = read_labels(img2label_paths([str(image)])[0], img0.shape[1], img0.shape[0], s, left, top, imgsz)
    if len(cls) == 0:
        return None
    x = torch.from_numpy(img[..., ::-1].copy()).permute(2, 0, 1).float().unsqueeze(0) / 255
    captured = {}
    hook = model.criterion.assigner.register_forward_pre_hook(lambda m, args: captured.setdefault("args", args))
    try:
        model.loss({"img": x, "batch_idx": torch.zeros(len(cls)), "cls": cls.view(-1, 1), "bboxes": boxes})
    finally:
        hook.remove()
    return img, captured["args"][:6]


@torch.no_grad()
def assign(assigner, args):
    """Per gt: number of positives and summed class target, and the positives (anchor index -> gt index)."""
    t = time.perf_counter()
    _, _, target_scores, fg, gt_idx = assigner(*args)
    ms = (time.perf_counter() - t) * 1000
    fg, gt_idx, weight = fg[0], gt_idx[0], target_scores[0].sum(-1)
    n_gt = args[4].shape[1]
    count = torch.zeros(n_gt).index_add_(0, gt_idx[fg], torch.ones(int(fg.sum())))
    w = torch.zeros(n_gt).index_add_(0, gt_idx[fg], weight[fg].float())
    return count, w, fg, gt_idx, ms


def report(model, assigners, images, imgsz):
    stats = {k: dict(none=0, no_weight=0, small_none=0, positives=0, ms=0.0) for k in assigners}
    n_gt = n_small = n_img = 0
    best = (-1, None)
    for image in images:
        out = assigner_inputs(model, image, imgsz)
        if out is None:
            continue
        _, args = out
        gt = args[4][0]
        small = (gt[:, 2:] - gt[:, :2]).max(-1).values < SMALL
        n_gt, n_small, n_img = n_gt + len(gt), n_small + int(small.sum()), n_img + 1
        lost = {}
        for name, assigner in assigners.items():
            count, w, _, _, ms = assign(assigner, args)
            s = stats[name]
            s["none"] += int((count == 0).sum())
            s["no_weight"] += int((w <= 1e-6).sum())
            s["small_none"] += int(((count == 0) & small).sum())
            s["positives"] += int(count.sum())
            s["ms"] += ms
            lost[name] = int((count == 0).sum())
        if lost["EveryBox"] == 0 and lost["TAL"] > best[0]:
            best = (lost["TAL"], image)

    print(f"{n_img} images, {n_gt} objects, {n_small} smaller than {SMALL} px (imgsz={imgsz})\n")
    print("| Assigner | Objects with no positive | ... smaller than 16 px | Objects with zero loss weight "
          "| Positives per object | ms per image |")
    print("|---|---|---|---|---|---|")
    for name, s in stats.items():
        print(f"| {name} | {s['none']} ({100 * s['none'] / n_gt:.1f}%) | {s['small_none']} of {n_small} "
              f"| {s['no_weight']} ({100 * s['no_weight'] / n_gt:.1f}%) | {s['positives'] / n_gt:.2f} "
              f"| {s['ms'] / n_img:.1f} |")
    return best[1]


def figure(model, assigners, image, imgsz, out, width=1400, margin=12):
    """Positives of each assigner, cropped to the labeled objects; stacked vertically for wide crops."""
    img, args = assigner_inputs(model, image, imgsz)
    gt, anc = args[4][0], args[2]
    x1, y1 = (gt[:, :2].min(0).values - margin).clamp(min=0).int().tolist()
    x2, y2 = (gt[:, 2:].max(0).values + margin).clamp(max=imgsz).int().tolist()
    vertical = (x2 - x1) > 1.5 * (y2 - y1)
    scale = (width if vertical else width / 2) / (x2 - x1)
    crop = cv2.resize(img[y1:y2, x1:x2], None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    origin = torch.tensor([x1, y1, x1, y1], dtype=gt.dtype)
    rng = np.random.default_rng(3)
    colors = [tuple(int(c) for c in rng.integers(80, 256, 3)) for _ in range(len(gt))]
    r, lw = max(2, round(scale)), max(1, round(scale / 3))
    panels = []
    for name, assigner in assigners.items():
        count, _, fg, gt_idx, _ = assign(assigner, args)
        p = (crop * 0.55).astype(np.uint8)
        for g, box in enumerate(gt):
            bx1, by1, bx2, by2 = ((box - origin) * scale).round().int().tolist()
            if count[g]:
                cv2.rectangle(p, (bx1, by1), (bx2, by2), colors[g], lw)
            else:  # no positive: red box with a cross
                for a, b in (((bx1, by1), (bx2, by2)), ((bx1, by2), (bx2, by1))):
                    cv2.line(p, a, b, (0, 0, 255), lw + 1)
                cv2.rectangle(p, (bx1, by1), (bx2, by2), (0, 0, 255), lw + 1)
        for i in fg.nonzero().view(-1).tolist():
            cx, cy = ((anc[i] - origin[:2]) * scale).round().int().tolist()
            cv2.circle(p, (cx, cy), r, colors[int(gt_idx[i])], -1)
        bar = np.zeros((44, p.shape[1], 3), np.uint8)
        text = f"{name}: {int((count == 0).sum())} of {len(gt)} objects without a positive"
        cv2.putText(bar, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(np.vstack([bar, p]))
    if vertical:
        gap = np.full((8, panels[0].shape[1], 3), 255, np.uint8)
        grid = np.vstack([panels[0], gap, panels[1]])
    else:
        gap = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
        grid = np.hstack([panels[0], gap, panels[1]])
    cv2.imwrite(str(out), grid)
    print(f"\nfigure: {out} ({Path(image).name})")


def stages(model, assigners, image, imgsz, out):
    img, args = assigner_inputs(model, image, imgsz)
    asg = assigners["EveryBox"]
    st = asg.stages(*args)
    _, stride_a = asg._levels(args[2].float())
    cv2.imwrite(str(out), draw_stages(img, args[4][0], args[2], stride_a, {k: st[k][0] for k in STAGES}))
    print(f"\nstages: {out} ({Path(image).name})")


def draw_stages(img, gt, anc, stride_a, stages, cell=480, min_width=280):
    """EveryBox steps for one image: one row per grid level, one column per step. The letterbox padding is cropped
    away."""
    content = (img != 114).any(-1)
    ys, xs = content.any(1).nonzero()[0], content.any(0).nonzero()[0]
    y0, y1, x0, x1 = (ys[0], ys[-1] + 1, xs[0], xs[-1] + 1) if len(ys) else (0, img.shape[0], 0, img.shape[1])
    scale = max(cell / (y1 - y0), min_width / (x1 - x0))
    base = cv2.resize(img[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    base = (base * 0.6).astype(np.uint8)  # dimmed, so the anchors stand out

    def pt(x, y):
        return int(round((x - x0) * scale)), int(round((y - y0) * scale))

    def label(text, width, height, scale_=0.6):
        bar = np.zeros((height, width, 3), np.uint8)
        cv2.putText(bar, text, (10, height // 2 + 7), cv2.FONT_HERSHEY_SIMPLEX, scale_, (255, 255, 255), 1, cv2.LINE_AA)
        return bar

    colors = [tuple(int(c) for c in np.random.default_rng(i).integers(64, 256, 3)) for i in range(len(gt))]
    h, w = base.shape[:2]
    side, gap = 110, 6
    vgap = np.full((h + 30, gap, 3), 255, np.uint8)
    header = [label("", side, 36)]
    for title in TITLES:
        header += [np.full((36, gap, 3), 255, np.uint8), label(title, w, 36)]
    rows = [np.hstack(header)]
    for st in sorted(set(stride_a.tolist())):
        row = [label(f"stride {int(st)}", side, h + 30)]
        for key in STAGES:
            canvas = base.copy()
            for g, box in enumerate(gt.tolist()):
                cv2.rectangle(canvas, pt(*box[:2]), pt(*box[2:]), colors[g], 2)
            mask = stages[key] & (stride_a == st)
            for g, a in mask.nonzero().tolist():
                cv2.circle(canvas, pt(*anc[a].tolist()), max(3, round(st * scale / 6)), colors[g], -1)
            row += [vgap, np.vstack([canvas, label(f"{int(mask.sum())} points", w, 30, 0.5)])]
        rows += [np.full((gap, rows[0].shape[1], 3), 255, np.uint8), np.hstack(row)]
    return np.vstack(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="trained detection weights, e.g. runs/detect/train/weights/best.pt")
    p.add_argument("--images", required=True, help="folder of labeled images, e.g. the validation split")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--figure", help="also save a side-by-side figure of the positives to this path")
    p.add_argument("--stages", help="also save the EveryBox steps for one image to this path")
    p.add_argument("--image", help="image for --figure (default: where TAL leaves the most objects without a "
                                   "positive) and --stages (default: the first image)")
    a = p.parse_args()

    torch.set_grad_enabled(False)
    model, assigners = load(a.weights, a.imgsz)
    images = sorted(f for f in Path(a.images).iterdir() if f.suffix[1:].lower() in IMG_FORMATS)
    pick = report(model, assigners, images, a.imgsz)
    if a.figure:
        image = a.image or pick or images[0]
        figure(model, assigners, image, a.imgsz, a.figure)
    if a.stages:
        stages(model, assigners, a.image or images[0], a.imgsz, a.stages)


if __name__ == "__main__":
    main()
