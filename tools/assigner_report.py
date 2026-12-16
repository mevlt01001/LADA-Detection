"""
Compares the label assignment of TAL (the Ultralytics default), LADA (as in the paper) and LADA+ on a labeled image
folder, using the predictions of a trained model:

    python tools/assigner_report.py --weights best.pt --images datasets/ppe/images/val --imgsz 416
    python tools/assigner_report.py --weights best.pt --images datasets/ppe/images/val --figure assignment.png

For each assigner it counts the objects that get no positive anchor (no loss at all) and the objects whose positives
all have a zero class target (no box loss weight either, as the Ultralytics loss weights boxes by the class target).
`--figure` draws the positives of the three assigners side by side on the image where LADA and LADA+ differ most
(or on `--image`). Labels are read from the YOLO txt next to each image (`images/x.jpg` -> `labels/x.txt`).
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
from modules.assigner import LADAAssigner, LADAPlusAssigner  # noqa: E402
from modules.ultralytics_trainer import LADADetectionTrainer, match_dfl  # noqa: E402
from modules.visualize import letterbox, read_labels  # noqa: E402

SMALL = 16  # px, longest side on the letterboxed image


def load(weights, imgsz):
    model = YOLO(weights).model.float()
    model.args = get_cfg(overrides={"imgsz": imgsz})
    model.train()
    for m in model.modules():  # raw head outputs, but running BN statistics
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
    model.criterion = criterion = match_dfl(model.init_criterion(), model)  # decode boxes with the model's bins
    stride, nc = criterion.stride.tolist(), criterion.nc
    plus = LADADetectionTrainer.SINGLE_LEVEL_KWARGS if len(stride) == 1 else {}  # as the trainer would
    assigners = {"TAL": criterion.assigner, "LADA": LADAAssigner(stride, nc),
                 "LADA+": LADAPlusAssigner(stride, nc, **plus)}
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
        if lost["LADA+"] == 0 and lost["LADA"] - lost["LADA+"] > best[0]:
            best = (lost["LADA"] - lost["LADA+"], image)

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
    scale = (width if vertical else width / 3) / (x2 - x1)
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
        grid = np.vstack([panels[0], gap, panels[1], gap, panels[2]])
    else:
        gap = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
        grid = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    cv2.imwrite(str(out), grid)
    print(f"\nfigure: {out} ({Path(image).name})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="trained detection weights, e.g. runs/detect/train/weights/best.pt")
    p.add_argument("--images", required=True, help="folder of labeled images, e.g. the validation split")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--figure", help="also save a side-by-side figure of the positives to this path")
    p.add_argument("--image", help="image for --figure (default: where LADA and LADA+ differ most)")
    a = p.parse_args()

    torch.set_grad_enabled(False)
    model, assigners = load(a.weights, a.imgsz)
    images = sorted(f for f in Path(a.images).iterdir() if f.suffix[1:].lower() in IMG_FORMATS)
    pick = report(model, assigners, images, a.imgsz)
    if a.figure:
        image = a.image or pick or images[0]
        figure(model, assigners, image, a.imgsz, a.figure)


if __name__ == "__main__":
    main()
