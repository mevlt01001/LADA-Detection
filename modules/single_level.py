"""
YOLO11 with a single detection grid (stride 16) instead of three (strides 8, 16 and 32).

    from modules.single_level import single_level_model
    from modules.ultralytics_trainer import LADADetectionTrainer

    model = single_level_model("yolo11n.pt")           # COCO-pretrained, saved as yolo11n-p4.pt
    model.train(data="dataset.yaml", imgsz=640, trainer=LADADetectionTrainer)

The model keeps the COCO weights of every layer it shares with YOLO11, and its head starts from the stride 16 branch
of the original head. Its box regression uses signed distances (DFL bins -1 .. 14 strides by default), so a grid point
just outside a small box can still predict it. The bins are stored in the model's own weights: trained checkpoints
predict and export with plain Ultralytics. Train it with the trainers of this repository, whose loss follows the bins.
"""
import datetime
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO, __version__
from ultralytics.nn.tasks import DetectionModel

CFG = Path(__file__).parent / "cfg"


def _layers(y):
    """Layer specs of a model yaml; "None" and None compare equal (checkpoints and yaml files spell it differently)."""
    norm = lambda x: [norm(v) for v in x] if isinstance(x, list) else (None if x == "None" else x)  # noqa: E731
    return [norm(layer) for layer in y["backbone"] + y["head"]]


def single_level_model(weights="yolo11n.pt", out=None, fuse_p5: bool = False, dfl_offset: float = 1.0,
                       verbose: bool = True) -> YOLO:
    """
    Builds the single-level version of a YOLO11 detection model, saves it and returns it as a `YOLO` model.

    Args:
        weights (str | Path | YOLO): a YOLO11 detection checkpoint (n, s, m, l or x), e.g. "yolo11n.pt", or a YOLO
            model.
        out (str | Path | None): where to save the new checkpoint. Default: "<name>-p4.pt" ("-p4f.pt" with
            fuse_p5) in the current directory.
        fuse_p5 (bool): also feed the stride 32 (P5) features back into the stride 16 output. Costs about 16 % more
            compute and tightens the boxes of large objects; better on datasets of large objects.
        dfl_offset (float): how far, in strides, a grid point may lie outside a box and still predict it. 0 gives
            the standard bins 0 .. 15.
    """
    source = weights if isinstance(weights, YOLO) else YOLO(weights)
    old = source.model.float()
    cfg = yaml.safe_load((CFG / ("yolo11-p4f.yaml" if fuse_p5 else "yolo11-p4.yaml")).read_text())
    cfg["scale"], cfg["nc"] = old.yaml.get("scale", "n"), old.yaml["nc"]  # same size and classes as the source
    new = DetectionModel(cfg, verbose=False)
    keep = len(cfg["backbone"]) + (12 if fuse_p5 else 9)  # leading layers that are the same as in YOLO11
    same = {i for i, (a, b) in enumerate(zip(_layers(old.yaml), _layers(cfg))) if a == b}
    if not set(range(keep)) <= same or not hasattr(old.model[-1], "cv2") or len(old.model[-1].cv2) != 3:
        raise ValueError("single_level_model needs a YOLO11 detection model with three output levels")
    head, new_head = len(old.model) - 1, len(new.model) - 1  # indices of the Detect layers
    src, dst = old.state_dict(), new.state_dict()
    copied = {}
    for k, v in src.items():
        i = int(k.split(".")[1])
        if i < head:
            nk = k if i in same else None
        elif k.startswith(f"model.{head}.cv2.1.") or k.startswith(f"model.{head}.cv3.1."):  # the stride 16 branch
            nk = k.replace(f"model.{head}.cv2.1.", f"model.{new_head}.cv2.0.").replace(
                f"model.{head}.cv3.1.", f"model.{new_head}.cv3.0.")
        else:
            nk = k.replace(f"model.{head}.", f"model.{new_head}.") if k.startswith(f"model.{head}.dfl.") else None
        if nk in dst and dst[nk].shape == v.shape:
            copied[nk] = v
    new.load_state_dict(copied, strict=False)
    dfl = new.model[-1].dfl.conv
    dfl.weight.data[:] = (torch.arange(dfl.in_channels, dtype=torch.float) - dfl_offset).view(dfl.weight.shape)
    new.names = old.names

    name = Path(getattr(source, "ckpt_path", None) or f"yolo11{cfg['scale']}.pt").stem
    out = Path(out or f"{name}-{'p4f' if fuse_p5 else 'p4'}.pt")
    torch.save({"model": new.half(), "train_args": {}, "date": datetime.datetime.now().isoformat(),
                "version": __version__}, out)
    if verbose:
        print(f"{out}: single-level model (stride 16{', with P5' if fuse_p5 else ''}), "
              f"{len(copied)} of {len(dst)} tensors from {name}")
    return YOLO(out)
