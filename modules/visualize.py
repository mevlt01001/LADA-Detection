"""
Draws the assignment stages (C1 -> C2 -> C3 -> final positives) of LADA+ or LADA for one image, one row per pyramid
level.

    python -m modules.visualize --weights yolo11n.pt --image img.jpg --out lada_plus.png
    python -m modules.visualize --weights yolo11n.pt --image img.jpg --assigner lada --out lada.png

The labels are read from the YOLO txt next to the image (`images/x.jpg` -> `labels/x.txt`) unless `--label` is given.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.utils import img2label_paths

from .ultralytics_trainer import apply_assigner

STAGES = ("c1", "c2", "c3", "final")
TITLES = ("C1 (EPCP)", "C2 (top-k per level)", "C3 (top-m)", "Final (DLT)")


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


@torch.no_grad()
def assignment_stages(weights, image, label=None, imgsz=640, assigner="lada+", **kwargs):
    """Returns (letterboxed BGR image, gt xyxy [G,4], anchors [A,2], per-anchor stride [A], stage masks [G,A])."""
    yolo = YOLO(weights)
    model = yolo.model.float()
    model.args = get_cfg(overrides={"imgsz": imgsz})
    apply_assigner(model, assigner, verbose=False, **kwargs)
    asg = model.criterion.assigner
    model.train()
    for m in model.modules():  # raw head outputs, but running BN statistics
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()

    img0 = cv2.imread(str(image))
    if img0 is None:
        raise FileNotFoundError(image)
    img, s, left, top = letterbox(img0, imgsz)
    label = label or img2label_paths([str(image)])[0]
    cls, boxes = read_labels(label, img0.shape[1], img0.shape[0], s, left, top, imgsz)
    x = torch.from_numpy(img[..., ::-1].copy()).permute(2, 0, 1).float().unsqueeze(0) / 255
    device = next(model.parameters()).device
    batch = {"img": x.to(device), "batch_idx": torch.zeros(len(cls), device=device),
             "cls": cls.view(-1, 1).to(device), "bboxes": boxes.to(device)}

    captured = {}
    hook = asg.register_forward_pre_hook(lambda m, args: captured.setdefault("args", args))
    try:
        model.loss(batch)
    finally:
        hook.remove()
    pd_scores, pd_bboxes, anc, gt_labels, gt_bboxes, mask_gt = captured["args"][:6]
    stages = asg.stages(pd_scores, pd_bboxes, anc, gt_labels, gt_bboxes, mask_gt)
    _, stride_a = asg._levels(anc.float())
    return img, gt_bboxes[0].cpu(), anc.cpu(), stride_a.cpu(), {k: stages[k][0].cpu() for k in STAGES}


def draw(img, gt, anc, stride_a, stages, cell=480, min_width=280):
    """One row per pyramid level, one column per stage. The letterbox padding is cropped away."""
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
            row += [vgap, np.vstack([canvas, label(f"{int(mask.sum())} anchors", w, 30, 0.5)])]
        rows += [np.full((gap, rows[0].shape[1], 3), 255, np.uint8), np.hstack(row)]
    return np.vstack(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--image", required=True)
    p.add_argument("--label", default=None)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--assigner", default="lada+", choices=["lada+", "lada"])
    p.add_argument("--out", default="assignment.png")
    a = p.parse_args()
    out = draw(*assignment_stages(a.weights, a.image, a.label, a.imgsz, a.assigner))
    cv2.imwrite(a.out, out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
