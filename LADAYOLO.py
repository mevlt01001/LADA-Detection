from ultralytics import YOLO
from modules.ultralytics_trainer import TRAINERS


class LADAYOLO(YOLO):
    """
    `ultralytics.YOLO` that trains with LADA+ (default) or with LADA as in the paper (`assigner="lada"`). Everything
    else (predict, val, export, ...) is the unmodified Ultralytics behavior and trained weights are standard
    checkpoints (`YOLO("best.pt")` works).

    Example:
        model = LADAYOLO("yolo11n.pt")
        model.train(data="dataset.yaml", epochs=100, batch=24, imgsz=640)
        model.train(data="dataset.yaml", epochs=100, assigner="lada")  # paper LADA
    """

    def train(self, assigner: str = "lada+", **kwargs):
        kwargs.setdefault("trainer", TRAINERS[assigner.lower()])
        return super().train(**kwargs)
