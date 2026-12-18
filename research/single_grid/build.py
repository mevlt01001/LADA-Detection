"""
Builds a single-grid research model from a COCO-pretrained YOLO checkpoint and a model yaml.

Every layer whose spec is the same at the same index in both models keeps its weights. The detection head starts from
one level of the source head (`--level`: 0 for stride 8, 1 for stride 16), one-to-one branches included (YOLO26).
Ultralytics sizes the head's hidden layers from the channels of its first input, so a head on P4 is wider than the
stride-16 branch of a three-grid head; tensors whose shapes differ start fresh. Training on a dataset with another
class count rebuilds the head the same way, so this mostly matters for zero-shot checks.
With DFL (YOLO11), `--dfl-offset` shifts the bins so a point up to that many strides outside a box can predict it;
YOLO26 regresses raw distances, which can already be negative.

    python research/single_grid/build.py --weights yolo26n.pt --cfg research/single_grid/cfg/yolo26-p4.yaml --level 1
"""
import argparse
import datetime
from pathlib import Path

import torch
from ultralytics import YOLO, __version__
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import YAML
from ultralytics.utils.torch_utils import get_flops


def layers(y):
    norm = lambda x: [norm(v) for v in x] if isinstance(x, list) else (None if x == "None" else x)  # noqa: E731
    return [norm(layer) for layer in y["backbone"] + y["head"]]


def build(weights, cfg, level, out=None, dfl_offset=1.0, imgsz=416):
    old = YOLO(weights).model.float()
    y = YAML.load(cfg)
    y["scale"], y["nc"] = old.yaml.get("scale", "n"), old.yaml["nc"]
    new = DetectionModel(y, verbose=False)
    same = {i for i, (a, b) in enumerate(zip(layers(old.yaml), layers(y))) if a == b}
    head, new_head = len(old.model) - 1, len(new.model) - 1
    src, dst, copied = old.state_dict(), new.state_dict(), {}
    for k, v in src.items():
        i = int(k.split(".")[1])
        nk = None
        if i < head:
            nk = k if i in same else None
        else:
            for br in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
                p = f"model.{head}.{br}.{level}."
                if k.startswith(p):
                    nk = k.replace(p, f"model.{new_head}.{br}.0.")
            if k.startswith(f"model.{head}.dfl."):
                nk = k.replace(f"model.{head}.", f"model.{new_head}.")
        if nk in dst and dst[nk].shape == v.shape:
            copied[nk] = v
    new.load_state_dict(copied, strict=False)
    det = new.model[-1]
    if det.reg_max > 1:
        w = det.dfl.conv.weight
        w.data[:] = (torch.arange(w.shape[1], dtype=torch.float) - dfl_offset).view(w.shape)
    new.names = old.names
    out = Path(out or f"{Path(weights).stem}-{Path(cfg).stem.split('-', 1)[1]}.pt")
    torch.save({"model": new.half(), "train_args": {}, "date": datetime.datetime.now().isoformat(),
                "version": __version__}, out)
    n = sum(p.numel() for p in new.parameters())
    print(f"{out}: stride {det.stride.tolist()}, {n / 1e6:.2f} M parameters, {get_flops(new, imgsz):.2f} GFLOPs at "
          f"{imgsz} px, {len(copied)} of {len(dst)} tensors from {weights}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--level", type=int, required=True, help="source head level: 0 stride 8, 1 stride 16, 2 stride 32")
    ap.add_argument("--out")
    ap.add_argument("--dfl-offset", type=float, default=1.0)
    ap.add_argument("--imgsz", type=int, default=416)
    a = ap.parse_args()
    build(a.weights, a.cfg, a.level, a.out, a.dfl_offset, a.imgsz)
