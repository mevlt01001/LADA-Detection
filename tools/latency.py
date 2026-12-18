"""CPU latency of detection models exported to ONNX, run with ONNX Runtime, and the time of their NMS.

Each model is exported at its input size, then all models are timed in alternating rounds so that load from other
processes affects them alike. NMS (Ultralytics `non_max_suppression`, IoU 0.7, at most 300 boxes) is timed on the raw
outputs for real validation images, at the deployment threshold (conf 0.25) and the validation one (conf 0.001).

    python tools/latency.py --models 3lvl.pt:416 p4.pt:416 p4.pt:480 --images path/to/images/val

Add `:e2e` to time a YOLO26 model with its NMS-free head (`yolo26n.pt:416:e2e`); its outputs are then only filtered
by confidence instead of NMS.
"""
import argparse
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression


def load(images, imgsz, n):
    files = sorted(p for p in Path(images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:n]
    out = []
    for f in files:
        im = cv2.resize(cv2.imread(str(f)), (imgsz, imgsz))[:, :, ::-1].transpose(2, 0, 1)
        out.append(np.ascontiguousarray(im[None], dtype=np.float32) / 255)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="weights:imgsz or weights:imgsz:e2e")
    ap.add_argument("--images", required=True)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=25)
    a = ap.parse_args()

    entries = []
    for spec in a.models:
        w, sz, *mode = spec.split(":")
        sz, e2e = int(sz), mode == ["e2e"]
        y = YOLO(w)
        onnx = y.export(format="onnx", imgsz=sz, simplify=True, verbose=False, **({"nms": False} if e2e else {}))
        label = Path(w).parent.parent.name if Path(w).stem in ("best", "last") else Path(w).stem  # run name
        label += " e2e" if e2e else ""
        stem = Path(onnx).with_name(f"{label.replace(' ', '_')}_{sz}.onnx")
        Path(onnx).rename(stem)
        entries.append({"name": f"{label} @{sz}", "onnx": str(stem), "imgsz": sz, "e2e": e2e,
                        "outputs": None, "times": {t: [] for t in a.threads}})

    for t in a.threads:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = t, 1
        sessions = [ort.InferenceSession(e["onnx"], opts, providers=["CPUExecutionProvider"]) for e in entries]
        for e, s in zip(entries, sessions):
            x = np.random.rand(1, 3, e["imgsz"], e["imgsz"]).astype(np.float32)
            for _ in range(5):
                y = s.run(None, {s.get_inputs()[0].name: x})
            e["outputs"] = y[0].shape
        for _ in range(a.rounds):  # alternate models so background load hits all of them
            for e, s in zip(entries, sessions):
                x = np.random.rand(1, 3, e["imgsz"], e["imgsz"]).astype(np.float32)
                name = s.get_inputs()[0].name
                for _ in range(a.iters):
                    t0 = time.perf_counter()
                    s.run(None, {name: x})
                    e["times"][t].append(1000 * (time.perf_counter() - t0))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    for e in entries:
        s = ort.InferenceSession(e["onnx"], opts, providers=["CPUExecutionProvider"])
        name = s.get_inputs()[0].name
        raw = [torch.from_numpy(s.run(None, {name: x})[0]) for x in load(a.images, e["imgsz"], 20)]
        for conf in (0.25, 0.001):
            ts, kept = [], []
            for r in raw:
                for _ in range(5):
                    t0 = time.perf_counter()
                    out = non_max_suppression(r, conf_thres=conf, iou_thres=0.7, max_det=300,
                                              **({"end2end": True} if e["e2e"] else {}))
                    ts.append(1000 * (time.perf_counter() - t0))
                kept.append(len(out[0]))
            e[f"nms{conf}"] = (statistics.median(ts), statistics.mean(kept))

    print(f"{'model':<34} {'outputs':>14} " + " ".join(f"{f'{t} thr ms':>10}" for t in a.threads)
          + f" {'NMS@0.25 ms':>12} {'NMS@0.001 ms':>13}")
    for e in entries:
        print(f"{e['name']:<34} {str(tuple(e['outputs'][1:])):>14} "
              + " ".join(f"{statistics.median(e['times'][t]):>10.1f}" for t in a.threads)
              + f" {e['nms0.25'][0]:>12.2f} {e['nms0.001'][0]:>13.2f}")


if __name__ == "__main__":
    main()
