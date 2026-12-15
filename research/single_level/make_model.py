"""Build a COCO-pretrained YOLO11 with a single detection level (P4, stride 16).

Layers that the new model has unchanged (same index, inputs, module and arguments) are copied from the 3-level
checkpoint. The detection head gets the weights of the old stride 16 head
where the shapes match (the box branch fully, the class branch partly). `--dfl-offset` shifts the DFL bins down by
that many strides, so an anchor point up to that far outside a box can regress it; `--dfl-bins` sets any increasing
bins, in strides (see `dfl_bins` in modules/ultralytics_trainer.py; the trainers there follow the bins).

    python research/single_level/make_model.py --weights yolo11n.pt --out yolo11n-p4.pt
    python research/single_level/make_model.py --weights yolo11n.pt --out yolo11n-p4-o05.pt --dfl-offset 0.5
    python research/single_level/make_model.py --weights yolo11n.pt --out yolo11n-p4x3.pt --cfg yolo11-p4x3.yaml

With several branches on P4 (yolo11-p4x3.yaml) each branch gets the old stride 16 head's weights.
"""
import argparse
import datetime
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO, __version__
from ultralytics.nn.tasks import DetectionModel

HERE = Path(__file__).parent


def build(weights, out, cfg=HERE / "yolo11-p4.yaml", dfl_offset=0.0, dfl_bins=None):
    old = YOLO(weights).model.float()
    d = yaml.safe_load(Path(cfg).read_text())
    d["scale"], d["nc"] = old.yaml.get("scale", "n"), old.yaml["nc"]  # same size and classes as the old model
    new = DetectionModel(d, verbose=False)
    head, new_head = len(old.model) - 1, len(new.model) - 1  # indices of the old and new Detect layers
    level = 1  # the old head's stride 16 branch
    branches = len(new.model[-1].cv2)
    src, dst = old.state_dict(), new.state_dict()
    layers = lambda y: y["backbone"] + y["head"]
    same = {i for i, (a, b) in enumerate(zip(layers(old.yaml), layers(d))) if a == b}  # neck layers kept as they are
    copied = {}
    for k, v in src.items():
        i = int(k.split(".")[1])
        if i < head:
            nk = k if i in same else None
        else:
            nk = None
            for branch in ("cv2", "cv3"):
                if k.startswith(f"model.{head}.{branch}.{level}."):
                    nk = [k.replace(f"model.{head}.{branch}.{level}.", f"model.{new_head}.{branch}.{j}.")
                          for j in range(branches)]
            if k.startswith(f"model.{head}.dfl."):
                nk = k.replace(f"model.{head}.", f"model.{new_head}.")
        for key in nk if isinstance(nk, list) else [nk]:
            if key in dst and dst[key].shape == v.shape:
                copied[key] = v
    new.load_state_dict(copied, strict=False)
    dfl = new.model[-1].dfl.conv
    bins = torch.arange(dfl.in_channels, dtype=torch.float) - dfl_offset if dfl_bins is None else torch.tensor(dfl_bins)
    if bins.numel() != dfl.in_channels or not bool((bins[1:] > bins[:-1]).all()):
        raise ValueError(f"need {dfl.in_channels} increasing DFL bins, got {bins.tolist()}")
    dfl.weight.data[:] = bins.view(dfl.weight.shape)
    new.names = old.names
    torch.save({"model": new.half(), "train_args": {}, "date": datetime.datetime.now().isoformat(),
                "version": __version__}, out)
    print(f"{out}: copied {len(copied)} of {len(dst)} tensors from {weights}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--out", default="yolo11n-p4.pt")
    p.add_argument("--cfg", default="yolo11-p4.yaml", help="model yaml, in this folder or a path")
    p.add_argument("--dfl-offset", type=float, default=0.0)
    p.add_argument("--dfl-bins", type=lambda x: [float(v) for v in x.split(",")], help="comma separated, in strides")
    a = p.parse_args()
    cfg = a.cfg if Path(a.cfg).exists() else HERE / a.cfg
    build(a.weights, a.out, cfg=cfg, dfl_offset=a.dfl_offset, dfl_bins=a.dfl_bins)
