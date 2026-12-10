try:
    from ultralytics.utils.torch_utils import unwrap_model as de_parallel
except ImportError:  # older ultralytics
    from ultralytics.utils.torch_utils import de_parallel
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss

from .assigner import LADAAssigner


def apply_lada(model, c2k: int = 9, c3k: int = 20, soft_target: bool | str = "align", verbose: bool = True,
               **kwargs):
    """
    Replaces the TaskAlignedAssigner of an Ultralytics detection model's loss with `LADAAssigner`.
    Extra keyword arguments are passed to `LADAAssigner`. Returns the new criterion.
    """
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
        **kwargs,
    )
    model.criterion = criterion
    if verbose:
        LOGGER.info(f"LADA assigner enabled ({criterion.assigner.extra_repr()})")
    return criterion


def _uses_lada(model) -> bool:
    criterion = getattr(de_parallel(model), "criterion", None)
    return isinstance(getattr(criterion, "assigner", None), LADAAssigner)


def _attach(trainer, verbose: bool = True, **cfg):
    """Puts LADA on the trained model and on its EMA copy, which computes the validation losses."""
    if not _uses_lada(trainer.model):
        apply_lada(trainer.model, verbose=verbose, **cfg)
    ema = getattr(getattr(trainer, "ema", None), "ema", None)
    if ema is not None and not _uses_lada(ema):
        apply_lada(ema, verbose=False, **cfg)


class LADADetectionTrainer(DetectionTrainer):
    """
    Standard Ultralytics `DetectionTrainer` whose loss uses `LADAAssigner` instead of `TaskAlignedAssigner`.
    Dataloader, augmentation, AMP, EMA, validation (mAP), checkpoints (`best.pt`, `last.pt`) are untouched, so the
    resulting weights are ordinary Ultralytics checkpoints.

        model = YOLO("yolo11n.pt")
        model.train(data="dataset.yaml", trainer=LADADetectionTrainer)

    LADA options are class attributes: `c2k`, `c3k`, `soft_target` and `lada_kwargs` (other `LADAAssigner`
    arguments). Subclass to change them, e.g. the paper's assignment:

        class PaperTrainer(LADADetectionTrainer):
            soft_target = False
            lada_kwargs = {"min_size": 0, "match": "iou"}
    """
    c2k = 9
    c3k = 20
    soft_target = "align"
    lada_kwargs = {}

    def _lada_cfg(self):
        return dict(c2k=self.c2k, c3k=self.c3k, soft_target=self.soft_target, **self.lada_kwargs)

    def _setup_train(self, *args, **kwargs):
        super()._setup_train(*args, **kwargs)
        _attach(self, **self._lada_cfg())

    def validate(self):
        _attach(self, verbose=False, **self._lada_cfg())  # the EMA copy can be rebuilt (e.g. on resume)
        return super().validate()


def enable_lada(model, c2k: int = 9, c3k: int = 20, soft_target: bool | str = "align", **kwargs):
    """
    Attaches LADA to a plain `YOLO` object through Ultralytics callbacks, so `model.train(...)` needs no extra
    argument. Returns the same `model`.

        model = enable_lada(YOLO("yolo11n.pt"))
        model.train(data="dataset.yaml", epochs=100)

    Note: callbacks are not carried to DDP (multi-GPU) subprocesses; use `trainer=LADADetectionTrainer` there.
    """
    cfg = dict(c2k=c2k, c3k=c3k, soft_target=soft_target, **kwargs)
    model.add_callback("on_train_start", lambda trainer: _attach(trainer, **cfg))
    model.add_callback("on_train_epoch_end", lambda trainer: _attach(trainer, verbose=False, **cfg))
    return model
