try:
    from ultralytics.utils.torch_utils import unwrap_model as de_parallel
except ImportError:  # older ultralytics
    from ultralytics.utils.torch_utils import de_parallel
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss

from .assigner import LADAAssigner, LADAPlusAssigner

ASSIGNERS = {"lada": LADAAssigner, "lada+": LADAPlusAssigner}


def _assigner_cls(assigner):
    if isinstance(assigner, str):
        if assigner.lower() not in ASSIGNERS:
            raise ValueError(f"Unknown assigner {assigner!r}, expected one of {list(ASSIGNERS)}.")
        return ASSIGNERS[assigner.lower()]
    return assigner


def apply_assigner(model, assigner="lada+", verbose: bool = True, **kwargs):
    """
    Replaces the TaskAlignedAssigner of an Ultralytics detection model's loss with LADA+ ("lada+", default), LADA as
    in the paper ("lada") or an assigner class with the same interface. Extra keyword arguments are passed to the
    assigner. Returns the new criterion. Used by the trainers below and by `modules.visualize`; train through
    `trainer=LADADetectionTrainer` or `trainer=LADAPlusDetectionTrainer`.
    """
    cls = _assigner_cls(assigner)
    model = de_parallel(model)
    criterion = model.init_criterion()
    if not isinstance(criterion, v8DetectionLoss):
        raise NotImplementedError(
            f"{cls.__name__} supports v8DetectionLoss based models only, got {type(criterion).__name__}.")
    criterion.assigner = cls(strides=criterion.stride.tolist(), nc=criterion.nc, **kwargs)
    model.criterion = criterion
    if verbose:
        LOGGER.info(f"{cls.__name__} enabled ({criterion.assigner.extra_repr()})")
    return criterion


def _uses(model, cls) -> bool:
    criterion = getattr(de_parallel(model), "criterion", None)
    return type(getattr(criterion, "assigner", None)) is cls


def _attach(trainer, assigner, verbose: bool = True, **kwargs):
    """Puts the assigner on the trained model and on its EMA copy, which computes the validation losses."""
    cls = _assigner_cls(assigner)
    if not _uses(trainer.model, cls):
        apply_assigner(trainer.model, cls, verbose=verbose, **kwargs)
    ema = getattr(getattr(trainer, "ema", None), "ema", None)
    if ema is not None and not _uses(ema, cls):
        apply_assigner(ema, cls, verbose=False, **kwargs)


class LADADetectionTrainer(DetectionTrainer):
    """
    Standard Ultralytics `DetectionTrainer` whose loss uses `LADAAssigner` (LADA as in the paper) instead of
    `TaskAlignedAssigner`. Dataloader, augmentation, AMP, EMA, validation (mAP), checkpoints (`best.pt`, `last.pt`)
    are untouched, so the resulting weights are ordinary Ultralytics checkpoints.

        model = YOLO("yolo11n.pt")
        model.train(data="dataset.yaml", epochs=100, batch=24, imgsz=640, trainer=LADADetectionTrainer)
        model.predict("image.jpg")

        model = YOLO("runs/detect/train/weights/best.pt")  # loads without this repository
        model.export(format="onnx")

    The assigner is set by class attributes: `assigner` ("lada", "lada+" or an assigner class) and
    `assigner_kwargs` (its arguments). Subclass to change them:

        class MyTrainer(LADAPlusDetectionTrainer):
            assigner_kwargs = {"c3k": 30}
    """
    assigner = "lada"
    assigner_kwargs = {}

    def _setup_train(self, *args, **kwargs):
        super()._setup_train(*args, **kwargs)
        _attach(self, self.assigner, **self.assigner_kwargs)

    def validate(self):
        _attach(self, self.assigner, verbose=False, **self.assigner_kwargs)  # the EMA copy can be rebuilt (resume)
        return super().validate()


class LADAPlusDetectionTrainer(LADADetectionTrainer):
    """`LADADetectionTrainer` with `LADAPlusAssigner` (LADA+)."""
    assigner = "lada+"


TRAINERS = {"lada": LADADetectionTrainer, "lada+": LADAPlusDetectionTrainer}
