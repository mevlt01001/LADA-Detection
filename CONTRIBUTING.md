# Contributing

## Share a result

The most useful contribution is a result on your own data, good or bad. Train the same model with TAL and with
EveryBox on the same seeds:

```bash
python benchmark.py --data your_data.yaml --model yolo11n.pt --epochs 100 --imgsz 640 \
    --seeds 0 1 --assigners tal everybox --devices 0
python benchmark.py --summary
```

and paste the summary into a [result issue](https://github.com/mevlt01001/EveryBox/issues/new?template=result.yml),
with the dataset and the typical object size.

## Report a bug

Open a [bug report](https://github.com/mevlt01001/EveryBox/issues/new?template=bug.yml) with the command or code you
ran, the full error and the versions of EveryBox, Ultralytics and PyTorch.

## Pull requests

```bash
git clone https://github.com/mevlt01001/EveryBox.git
cd EveryBox
pip install -e ".[dev]"
pytest tests
```

Keep a pull request to one change, and add a test when you change behavior. A change to the assigner or the trainer
needs a before/after `benchmark.py` result on the same seeds; put its `results.jsonl` under `results/`. Open items are
on the [roadmap](https://github.com/mevlt01001/EveryBox/milestones); issues marked `help wanted` are a good start.

The title of a merged pull request becomes a line of the next release notes, so make it say what changed.

## Releases

Releases are made by the maintainers. Nobody types a version number: in **Actions > publish > Run workflow**, pick
the kind of change since the last release, and the workflow does the rest.

| Choice | When | Example |
|---|---|---|
| `patch` | bug fixes only | 0.2.0 → 0.2.1 |
| `minor` | new features that keep existing code working | 0.2.1 → 0.3.0 |
| `major` | changes that can break existing code | 0.3.0 → 1.0.0 |

The workflow tags `main` with the new version, builds the package (its version comes from the tag), publishes it to
PyPI and creates the GitHub release with notes from the merged pull requests.
