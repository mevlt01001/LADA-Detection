"""Recall at IoU 0.5 by the number of grid points (default stride 16) inside each gt box.

Boxes are taken on the letterboxed predict input (longer side imgsz, padded to a multiple of 32), with grid points at
(i + 0.5) * stride. Predictions use the validation settings (conf 0.001, NMS IoU 0.7, at most 300 boxes) and are
matched greedily by score, as in COCO. Also splits objects by whether another object has its center in the same grid
cell. Shows where a single-level model loses objects.

    python research/single_level/recall_by_points.py --weights best.pt --images path/to/images/val --imgsz 416
"""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

BINS = [(0, 0), (1, 1), (2, 3), (4, 8), (9, 10**9)]


def label_path(img):
    parts = str(img).rsplit("/images/", 1)
    return Path(parts[0] + "/labels/" + parts[1]).with_suffix(".txt")


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None] - inter + 1e-9)


def points_inside(box, stride, pad):
    x1, y1, x2, y2 = box
    def n(lo, hi, p):  # grid points (i + 0.5) * stride + p strictly inside (lo, hi)
        return max(0, math.ceil((hi - p) / stride - 0.5) - math.floor((lo - p) / stride - 0.5) - 1)
    return n(x1, x2, pad[0]) * n(y1, y2, pad[1])


def run(weights, images, imgsz, stride):
    files = sorted(p for p in Path(images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    model = YOLO(weights)
    pts_all, hit_all, best_all, size_all, shared_all = [], [], [], [], []
    for i in range(0, len(files), 16):
        chunk = files[i:i + 16]
        for f, r in zip(chunk, model.predict([str(f) for f in chunk], imgsz=imgsz, conf=0.001, iou=0.7,
                                             max_det=300, verbose=False)):
            w, h = Image.open(f).size
            s = imgsz / max(w, h)
            nw, nh = round(w * s), round(h * s)
            pad = (((imgsz - nw) % 32) / 2, ((imgsz - nh) % 32) / 2)
            lp = label_path(f)
            rows = [l.split() for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
            if not rows:
                continue
            g = np.array([[float(v) for v in r_[:5]] for r_ in rows])
            gc = g[:, 0].astype(int)
            gb = np.stack([(g[:, 1] - g[:, 3] / 2) * w, (g[:, 2] - g[:, 4] / 2) * h,
                           (g[:, 1] + g[:, 3] / 2) * w, (g[:, 2] + g[:, 4] / 2) * h], 1)
            pb, pc, ps = r.boxes.xyxy.numpy(), r.boxes.cls.numpy().astype(int), r.boxes.conf.numpy()
            order = np.argsort(-ps); pb, pc = pb[order], pc[order]
            hit = np.zeros(len(gb), bool); best = np.zeros(len(gb))
            if len(pb):
                m = iou(pb, gb) * (pc[:, None] == gc[None])
                best = m.max(0)
                for k in range(len(pb)):  # greedy, by score, like COCO
                    cand = np.where(~hit & (m[k] >= 0.5))[0]
                    if len(cand):
                        hit[cand[m[k, cand].argmax()]] = True
            inp = gb * s + np.array([pad[0], pad[1], pad[0], pad[1]])  # boxes on the network input
            cell = np.floor(np.stack([(inp[:, 0] + inp[:, 2]) / 2 - pad[0], (inp[:, 1] + inp[:, 3]) / 2 - pad[1]], 1)
                            / stride)
            same = (cell[:, None] == cell[None]).all(-1).sum(1) > 1  # another gt has its center in the same cell
            for b, ok, bi, sh in zip(inp, hit, best, same):
                pts_all.append(points_inside(b, stride, pad)); hit_all.append(ok); best_all.append(bi)
                size_all.append(max(b[2] - b[0], b[3] - b[1])); shared_all.append(sh)
    return tuple(map(np.array, (pts_all, hit_all, best_all, size_all, shared_all)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--stride", type=float, default=16)
    a = ap.parse_args()
    for w in a.weights:
        pts, hit, best, size, shared = run(w, a.images, a.imgsz, a.stride)
        print(f"== {w}")
        print(f"{'points inside':>14} {'objects':>8} {'recall@0.5':>10} {'median best IoU':>16} {'median size px':>15}")
        for lo, hi in BINS:
            k = (pts >= lo) & (pts <= hi)
            print(f"{(str(lo) if lo == hi else f'{lo}-{hi}' if hi < 10**9 else f'{lo}+'):>14} {k.sum():>8} "
                  f"{hit[k].mean():>10.3f} {np.median(best[k]):>16.3f} {np.median(size[k]):>15.1f}")
        print(f"{'all':>14} {len(hit):>8} {hit.mean():>10.3f} {np.median(best):>16.3f}")
        for name, k in (("own center cell", ~shared), ("shared cell", shared)):
            print(f"{name:>14} {k.sum():>8} {hit[k].mean():>10.3f} {np.median(best[k]):>16.3f} {np.median(size[k]):>15.1f}")
