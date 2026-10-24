from ultralytics import YOLO
from modules.ultralytics_trainer import LADADetectionTrainer


class LADAYOLO(YOLO):
    """
    `ultralytics.YOLO` that trains with LADA anchor assignment. Everything else (predict, val, export, ...) is the
    unmodified Ultralytics behavior and trained weights are standard checkpoints (`YOLO("best.pt")` works).

    Example:
        model = LADAYOLO("yolo11n.pt")
        model.train(data="dataset.yaml", epochs=100, batch=24, imgsz=640)
    """

    def train(self, **kwargs):
        kwargs.setdefault("trainer", LADADetectionTrainer)
        return super().train(**kwargs)
