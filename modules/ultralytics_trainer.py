try:
    from ultralytics.utils.torch_utils import unwrap_model as de_parallel
except ImportError:  # older ultralytics
    from ultralytics.utils.torch_utils import de_parallel
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss

import torch

from .assigner import LADAAssigner, LADAPlusAssigner

ASSIGNERS = {"lada": LADAAssigner, "lada+": LADAPlusAssigner}


class VarifocalBCE(torch.nn.Module):
    """
    Varifocal loss (VFNet, https://arxiv.org/abs/2008.13367) with the interface of
    `BCEWithLogitsLoss(reduction="none")`, so it can replace the class loss of `v8DetectionLoss`: positives are
    weighted by their soft target, negatives by alpha * p^gamma.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, target):
        pos = (target > 0).to(logits.dtype)
        weight = self.alpha * logits.sigmoid().pow(self.gamma) * (1 - pos) + target * pos
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight


CLS_LOSSES = {"bce": None, "vfl": VarifocalBCE}


def _assigner_cls(assigner):
    if isinstance(assigner, str):
        if assigner.lower() not in ASSIGNERS:
            raise ValueError(f"Unknown assigner {assigner!r}, expected one of {list(ASSIGNERS)}.")
        return ASSIGNERS[assigner.lower()]
    return assigner


def apply_assigner(model, assigner="lada+", verbose: bool = True, cls_loss: str = "bce", **kwargs):
    """
    Replaces the TaskAlignedAssigner of an Ultralytics detection model's loss with LADA+ ("lada+", default), LADA as
    in the paper ("lada") or an assigner class with the same interface. Extra keyword arguments are passed to the
    assigner. `cls_loss="vfl"` replaces the BCE class loss by the varifocal loss (experimental). Returns the new
    criterion. Used by the trainers below and by `modules.visualize`; train through `trainer=LADADetectionTrainer`.
    """
    cls = _assigner_cls(assigner)
    model = de_parallel(model)
    criterion = model.init_criterion()
    if not isinstance(criterion, v8DetectionLoss):
        raise NotImplementedError(
            f"{cls.__name__} supports v8DetectionLoss based models only, got {type(criterion).__name__}.")
    criterion.assigner = cls(strides=criterion.stride.tolist(), nc=criterion.nc, **kwargs)
    if cls_loss not in CLS_LOSSES:
        raise ValueError(f"Unknown cls_loss {cls_loss!r}, expected one of {list(CLS_LOSSES)}.")
    if CLS_LOSSES[cls_loss] is not None:
        criterion.bce = CLS_LOSSES[cls_loss]()
    model.criterion = criterion
    if verbose:
        loss = "" if cls_loss == "bce" else f", class loss {cls_loss}"
        LOGGER.info(f"{cls.__name__} enabled ({criterion.assigner.extra_repr()}){loss}")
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
    Standard Ultralytics `DetectionTrainer` whose loss uses `LADAPlusAssigner` (LADA+) instead of
    `TaskAlignedAssigner`. Dataloader, augmentation, AMP, EMA, validation (mAP), checkpoints (`best.pt`, `last.pt`)
    are untouched, so the resulting weights are ordinary Ultralytics checkpoints.

        model = YOLO("yolo11n.pt")
        model.train(data="dataset.yaml", epochs=100, batch=24, imgsz=640, trainer=LADADetectionTrainer)
        model.predict("image.jpg")

        model = YOLO("runs/detect/train/weights/best.pt")  # loads without this repository
        model.export(format="onnx")

    The assigner is set by class attributes: `assigner` ("lada+", "lada" or an assigner class),
    `assigner_kwargs` (its arguments) and `cls_loss` ("bce" or "vfl"). Subclass to change them:

        class MyTrainer(LADADetectionTrainer):
            assigner_kwargs = {"c3k": 30}
    """
    assigner = "lada+"
    assigner_kwargs = {}
    cls_loss = "bce"

    def _setup_train(self, *args, **kwargs):
        super()._setup_train(*args, **kwargs)
        _attach(self, self.assigner, cls_loss=self.cls_loss, **self.assigner_kwargs)

    def validate(self):  # the EMA copy can be rebuilt (resume)
        _attach(self, self.assigner, verbose=False, cls_loss=self.cls_loss, **self.assigner_kwargs)
        return super().validate()


class LADAPaperDetectionTrainer(LADADetectionTrainer):
    """`LADADetectionTrainer` with `LADAAssigner`, LADA as in the paper. The reference for `benchmark.py`."""
    assigner = "lada"


TRAINERS = {"lada+": LADADetectionTrainer, "lada": LADAPaperDetectionTrainer}
