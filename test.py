import os
from ultralytics import YOLO
from modules.ultralytics_trainer import LADADetectionTrainer


def main():
    model = YOLO("yolo11s.pt")

    results = model.train(
        data="dataset/data.yaml",
        epochs=50,
        batch=8,
        imgsz=640,
        device=0,
        workers=2,
        # trainer=LADADetectionTrainer,
        # name="yolo11s_lada",
        plots=True,
    )

    results = model.train(
        data="dataset/data.yaml",
        epochs=50,
        batch=8,
        imgsz=640,
        device=0,
        workers=2,
        trainer=LADADetectionTrainer,
        name="yolo11s_lada",
        plots=True,
    )

if __name__ == "__main__":
    main()
