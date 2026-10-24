try:
    from ultralytics.utils.torch_utils import unwrap_model as de_parallel
except ImportError:  # older ultralytics
    from ultralytics.utils.torch_utils import de_parallel
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss

from .assigner import LADAAssigner


def apply_lada(model, c2k: int = 9, c3k: int = 20, soft_target: bool = True):
    """Replaces the TaskAlignedAssigner of an Ultralytics detection model's loss with `LADAAssigner`."""
    model = de_parallel(model)
    criterion = model.init_criterion()
    if not isinstance(criterion, v8DetectionLoss):
        raise NotImplementedError(
            f"LADA assignment supports v8DetectionLoss based models only, got {type(criterion).__name__}.")
    criterion.assigner = LADAAssigner(
        strides=criterion.stride.tolist(),
        nc=criterion.nc,
        c2k=c2k,
        c3k=c3k,
        soft_target=soft_target,
    )
    model.criterion = criterion
    LOGGER.info(f"LADA assigner enabled (c2k={c2k}, c3k={c3k}, soft_target={soft_target})")


class LADADetectionTrainer(DetectionTrainer):
    """
    Standard Ultralytics `DetectionTrainer` whose loss uses `LADAAssigner` instead of `TaskAlignedAssigner`.
    Dataloader, augmentation, AMP, EMA, validation (mAP), checkpoints (`best.pt`, `last.pt`) are untouched, so the
    resulting weights are ordinary Ultralytics checkpoints.

        model = YOLO("yolo11n.pt")
        model.train(data="dataset.yaml", trainer=LADADetectionTrainer)

    LADA options can be given as class attributes: `c2k`, `c3k`, `soft_target`.
    """
    c2k = 9
    c3k = 20
    soft_target = False

    def _setup_train(self, *args, **kwargs):
        super()._setup_train(*args, **kwargs)
        apply_lada(self.model, self.c2k, self.c3k, self.soft_target)


def enable_lada(model, c2k: int = 9, c3k: int = 20, soft_target: bool = True):
    """
    Attaches LADA to a plain `YOLO` object through an Ultralytics callback, so `model.train(...)` needs no extra
    argument. Returns the same `model`.

        model = enable_lada(YOLO("yolo11n.pt"))
        model.train(data="dataset.yaml", epochs=100)

    Note: callbacks are not carried to DDP (multi-GPU) subprocesses; use `trainer=LADADetectionTrainer` there.
    """
    model.add_callback("on_train_start", lambda trainer: apply_lada(trainer.model, c2k, c3k, soft_target))
    return model
