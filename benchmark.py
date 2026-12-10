"""
Trains the same model with Ultralytics' TaskAlignedAssigner (TAL), LADA+ and optionally LADA (as in the paper) on
the same data and seeds, then prints mean ± std of the final validation metrics (best.pt).

    python benchmark.py --data dataset.yaml --model yolo11n.pt --epochs 50 --seeds 0 1 2
    python benchmark.py --data dataset.yaml --devices 0 1        # one run per GPU at a time (e.g. Kaggle T4 x2)
    python benchmark.py --data dataset.yaml --assigners tal lada lada+

Results are appended to <project>/results.jsonl, so an interrupted benchmark can be summarized with --summary.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORDER = ["tal", "lada", "lada+"]
METRICS = {"P": "metrics/precision(B)", "R": "metrics/recall(B)", "mAP50": "metrics/mAP50(B)",
           "mAP50-95": "metrics/mAP50-95(B)"}


def train_one(job):
    """Runs in a child process: one training run, prints its result as a JSON line."""
    sys.path.insert(0, str(ROOT))
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    from modules.ultralytics_trainer import TRAINERS

    trainer = TRAINERS.get(job["assigner"], DetectionTrainer)
    t0 = time.time()
    metrics = YOLO(job["model"]).train(data=job["data"], epochs=job["epochs"], imgsz=job["imgsz"],
                                       batch=job["batch"], device=job["device"], workers=job["workers"],
                                       seed=job["seed"], deterministic=True, project=job["project"],
                                       name=job["name"], exist_ok=True, trainer=trainer, **job["extra"])
    row = {k: job[k] for k in ("assigner", "seed", "model", "data", "epochs", "imgsz", "name")}
    row.update({k: float(metrics.results_dict[v]) for k, v in METRICS.items()})
    row["minutes"] = round((time.time() - t0) / 60, 2)
    Path(job["result"]).write_text(json.dumps(row))


def summarize(path):
    rows = [json.loads(line) for line in open(path)] if Path(path).exists() else []
    if not rows:
        print("no results yet")
        return
    print(f"\n{'assigner':<9}{'runs':>5}" + "".join(f"{k:>18}" for k in [*METRICS, "minutes"]))
    for assigner in sorted({r["assigner"] for r in rows}, key=ORDER.index):
        rs = [r for r in rows if r["assigner"] == assigner]
        cells = []
        for k in [*METRICS, "minutes"]:
            v = [r[k] for r in rs]
            sd = statistics.stdev(v) if len(v) > 1 else 0.0
            cells.append(f"{statistics.mean(v):.4f} ± {sd:.4f}" if k != "minutes" else f"{statistics.mean(v):.1f}")
        print(f"{assigner:<9}{len(rs):>5}" + "".join(f"{c:>18}" for c in cells))
    by = {(r["assigner"], r["seed"]): r for r in rows}
    for assigner in ORDER[1:]:
        seeds = sorted({s for a, s in by if a == "tal"} & {s for a, s in by if a == assigner})
        if not seeds:
            continue
        print()
        for k in METRICS:
            d = [by[assigner, s][k] - by["tal", s][k] for s in seeds]
            print(f"{assigner} - tal {k:<9} per seed: " + ", ".join(f"{x:+.4f}" for x in d))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=False)
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--assigners", nargs="+", default=["tal", "lada+"], choices=ORDER)
    p.add_argument("--devices", nargs="+", default=["0"], help="one concurrent run per device, e.g. 0 1 or cpu")
    p.add_argument("--project", default="runs/benchmark")
    p.add_argument("--extra", default="{}", help="extra YOLO.train arguments as JSON, e.g. '{\"plots\": false}'")
    p.add_argument("--summary", action="store_true", help="only print the table of saved results")
    p.add_argument("--job", help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.job:
        return train_one(json.loads(a.job))
    results = Path(a.project) / "results.jsonl"
    if a.summary:
        return summarize(results)
    if not a.data:
        p.error("--data is required")
    results.parent.mkdir(parents=True, exist_ok=True)

    model_name = Path(a.model).stem
    queue = [dict(assigner=asg, seed=seed, model=a.model, data=a.data, epochs=a.epochs, imgsz=a.imgsz,
                  batch=a.batch, workers=a.workers, project=str(Path(a.project).resolve()),
                  name=f"{model_name}_{asg.replace('+', 'plus')}_s{seed}", extra=json.loads(a.extra))
             for seed in a.seeds for asg in a.assigners]
    running = {}  # slot -> (process, job, log); a device listed twice runs two jobs at once
    while queue or running:
        for slot, dev in enumerate(a.devices):
            if slot not in running and queue:
                job = dict(queue.pop(0), device=dev)
                job["result"] = str(Path(a.project).resolve() / f"{job['name']}.json")
                Path(job["result"]).unlink(missing_ok=True)
                log = open(Path(a.project) / f"{job['name']}.log", "w")
                proc = subprocess.Popen([sys.executable, __file__, "--job", json.dumps(job)], stdout=log,
                                        stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
                running[slot] = (proc, job, log)
                print(f"started {job['name']} on device {dev}", flush=True)
        for slot, (proc, job, log) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[slot]
            row = json.loads(Path(job["result"]).read_text()) if Path(job["result"]).exists() else None
            if row is None:
                print(f"FAILED {job['name']} (exit {proc.returncode}), see {log.name}", flush=True)
                continue
            with open(results, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"done {job['name']}: mAP50={row['mAP50']:.4f} mAP50-95={row['mAP50-95']:.4f}", flush=True)
        time.sleep(5)
    summarize(results)


if __name__ == "__main__":
    main()
