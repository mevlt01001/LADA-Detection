"""mAP by object size, with the COCO evaluator and the size definition used in this repository.

An object's size is the longer side of its box on the square network input (the image is resized so that its longer
side is imgsz, then padded). Buckets: small (< 16 px), medium (16-64 px), large (>= 64 px). Predictions use the
Ultralytics validation settings (conf 0.001, NMS IoU 0.7, at most 300 boxes).

    python research/single_level/size_ap.py --weights best.pt --images path/to/images/val --imgsz 416
    python research/single_level/size_ap.py ... --edges 0 8 16 32 64 128   # finer buckets
    python research/single_level/size_ap.py ... --imgsz 352 --size-imgsz 416  # sizes as they are at 416 px
"""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

BUCKETS = [("all", 0, 1e5), ("small", 0, 16), ("medium", 16, 64), ("large", 64, 1e5)]


def label_path(img):
    parts = str(img).rsplit("/images/", 1)
    return Path(parts[0] + "/labels/" + parts[1]).with_suffix(".txt")


def coco(images, anns, cats):
    c = COCO()
    c.dataset = {"images": images, "annotations": anns, "categories": cats}
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def buckets(edges):
    """[0, 16, 64] -> all, 0-16, 16-64, 64+ (pixels, longer side on the network input)."""
    edges = list(edges) + [1e5]
    return [("all", 0, 1e5)] + [(f"{lo:g}-{hi:g}" if hi < 1e5 else f"{lo:g}+", lo, hi)
                                for lo, hi in zip(edges[:-1], edges[1:])]


def evaluate(weights, images, imgsz=416, batch=16, bucket_list=BUCKETS, size_imgsz=None):
    files = sorted(p for p in Path(images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    model = YOLO(weights)
    nc = len(model.names)
    imgs, gts, dets = [], [], []
    for i in range(0, len(files), batch):
        chunk = files[i:i + batch]
        results = model.predict([str(f) for f in chunk], imgsz=imgsz, conf=0.001, iou=0.7, max_det=300,
                                verbose=False)
        for f, r in zip(chunk, results):
            iid = len(imgs) + 1
            w, h = Image.open(f).size
            scale = (size_imgsz or imgsz) / max(w, h)  # pixels on the (reference) network input per image pixel
            imgs.append({"id": iid, "width": w, "height": h})
            lp = label_path(f)
            rows = [l.split() for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
            for row in rows:
                c, cx, cy, bw, bh = int(row[0]), *map(float, row[1:5])
                bw, bh = bw * w, bh * h
                gts.append({"id": len(gts) + 1, "image_id": iid, "category_id": c + 1, "iscrowd": 0,
                            "bbox": [cx * w - bw / 2, cy * h - bh / 2, bw, bh],
                            "area": (max(bw, bh) * scale) ** 2})
            for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                bw, bh = x2 - x1, y2 - y1
                dets.append({"id": len(dets) + 1, "image_id": iid, "category_id": int(c) + 1, "score": s,
                             "bbox": [x1, y1, bw, bh], "area": (max(bw, bh) * scale) ** 2, "iscrowd": 0})
    cats = [{"id": k + 1} for k in range(nc)]
    gt, dt = coco(imgs, gts, cats), coco(imgs, dets, cats)
    e = COCOeval(gt, dt, "bbox")
    e.params.areaRng = [[lo ** 2, hi ** 2] for _, lo, hi in bucket_list]
    e.params.areaRngLbl = [b[0] for b in bucket_list]
    e.params.maxDets = [1, 10, 300]
    with contextlib.redirect_stdout(io.StringIO()):
        e.evaluate()
        e.accumulate()
    prec, rec = e.eval["precision"], e.eval["recall"]  # [iou, recall, class, area, maxdet], [iou, class, area, maxdet]
    sizes = np.array([np.sqrt(g["area"]) for g in gts])
    out = {}
    for a, (name, lo, hi) in enumerate(bucket_list):
        p, p50, r50 = prec[:, :, :, a, -1], prec[0, :, :, a, -1], rec[0, :, a, -1]
        out[name] = {"objects": int(((sizes >= lo) & (sizes < hi)).sum()),
                     "AP50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else float("nan"),
                     "AP50-95": float(p[p > -1].mean()) if (p > -1).any() else float("nan"),
                     "AR50": float(r50[r50 > -1].mean()) if (r50 > -1).any() else float("nan")}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--edges", type=float, nargs="+", help="bucket edges in px, e.g. 0 8 16 32 64 128")
    ap.add_argument("--size-imgsz", type=int, help="measure object sizes at this input size (default: --imgsz)")
    a = ap.parse_args()
    bl = buckets(a.edges) if a.edges else BUCKETS
    print(f"{'weights':<40} {'size':>7} {'objects':>8} {'AP50':>6} {'AP50-95':>8} {'AR50':>6}")
    for w in a.weights:
        for name, m in evaluate(w, a.images, a.imgsz, bucket_list=bl, size_imgsz=a.size_imgsz).items():
            print(f"{w[-40:]:<40} {name:>7} {m['objects']:>8} {m['AP50']:>6.3f} {m['AP50-95']:>8.3f} {m['AR50']:>6.3f}")
