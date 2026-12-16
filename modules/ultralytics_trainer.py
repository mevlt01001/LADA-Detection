try:
    from ultralytics.utils.torch_utils import unwrap_model as de_parallel
except ImportError:  # older ultralytics
    from ultralytics.utils.torch_utils import de_parallel
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.block import DFL
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist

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


class QualityFocalBCE(torch.nn.Module):
    """
    Quality focal loss (GFL, https://arxiv.org/abs/2006.04388) with the interface of
    `BCEWithLogitsLoss(reduction="none")`: BCE on the soft target, scaled by |sigmoid(logit) - target|^beta, so
    well calibrated scores add little loss. beta=0 is the plain BCE of `v8DetectionLoss`.
    """

    def __init__(self, beta: float = 2.0):
        super().__init__()
        self.beta = beta

    def forward(self, logits, target):
        scale = (logits.sigmoid() - target).abs().pow(self.beta)
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none") * scale


class FlooredBboxLoss(torch.nn.Module):
    """
    Wraps the `BboxLoss` of `v8DetectionLoss`, whose weight per positive is its class target. A positive whose target
    is below `floor` gets the weight `floor` for the box and DFL losses only (as in DDOD, the box branch gets its own
    weights); the class targets and the normalizer are unchanged.
    """

    def __init__(self, inner, floor: float):
        super().__init__()
        self.inner, self.floor = inner, floor

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
                fg_mask, *args, **kwargs):
        deficit = (self.floor - target_scores.sum(-1)).clamp(min=0) * fg_mask
        target_scores = target_scores.clone()
        target_scores[..., 0] += deficit  # BboxLoss only uses the sum over classes
        return self.inner(pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
                          fg_mask, *args, **kwargs)


CLS_LOSSES = {"bce": None, "vfl": VarifocalBCE, "qfl": QualityFocalBCE}


def dfl_bins(model):
    """
    The distance, in strides, of each DFL bin of the model's head, read from its frozen DFL weights. None for the
    standard bins 0 .. reg_max - 1. Other bins change what the head can predict without changing its size, e.g.
    `arange(reg_max) - 0.5`: signed distances, so an anchor point up to half a stride outside a box (the nearest point
    of a box smaller than the stride) can predict it. Because the bins are the model's own weights, its checkpoints
    predict and export with plain Ultralytics; the trainers here make the loss follow them.
    """
    dfl = getattr(de_parallel(model).model[-1], "dfl", None)
    if not isinstance(dfl, DFL):
        return None
    bins = dfl.conv.weight.detach().flatten().float().cpu()
    return None if torch.equal(bins, torch.arange(len(bins), dtype=torch.float)) else bins


class BinnedDFLoss(torch.nn.Module):
    """Ultralytics' `DFLoss` for any increasing bins: the target is split between the two bins around it, in
    proportion to its distance to each. For bins 0 .. reg_max - 1 it equals `DFLoss`."""

    def __init__(self, bins: torch.Tensor):
        super().__init__()
        if not bool((bins[1:] > bins[:-1]).all()):
            raise ValueError(f"DFL bins must increase, got {bins.tolist()}")
        self.register_buffer("bins", bins.float())
        self.reg_max = len(bins)

    def forward(self, pred_dist, target):
        b = self.bins.to(target.device)
        t = target.clamp(float(b[0]), float(b[-1] - 0.01 * (b[-1] - b[-2]))).contiguous()
        tl = (torch.searchsorted(b, t, right=True) - 1).clamp_(0, len(b) - 2)
        wl = (b[tl + 1] - t) / (b[tl + 1] - b[tl])
        logp = torch.nn.functional.log_softmax(pred_dist, dim=1)
        return -(logp.gather(1, tl.view(-1, 1)).view(tl.shape) * wl
                 + logp.gather(1, (tl + 1).view(-1, 1)).view(tl.shape) * (1 - wl)).mean(-1, keepdim=True)


class BinnedBboxLoss(torch.nn.Module):
    """`BboxLoss` (CIoU and DFL) for a head with other DFL bins (see `dfl_bins`): the DFL targets are the signed
    distances, not clamped at 0."""

    def __init__(self, bins: torch.Tensor):
        super().__init__()
        self.dfl_loss = BinnedDFLoss(bins)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
                fg_mask, *args, **kwargs):
        fg = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg].sum(-1, keepdim=True)
        iou = bbox_iou(pred_bboxes[fg], target_bboxes[fg], xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum
        target = bbox2dist(anchor_points, target_bboxes)[fg]
        loss_dfl = self.dfl_loss(pred_dist[fg].view(-1, self.dfl_loss.reg_max), target) * weight
        return loss_iou, loss_dfl.sum() / target_scores_sum


def match_dfl(criterion, model, verbose: bool = False):
    """Makes a `v8DetectionLoss` decode and supervise boxes with the model's DFL bins (see `dfl_bins`)."""
    bins = dfl_bins(model)
    if bins is not None:
        criterion.proj = bins.to(criterion.proj.device)
        criterion.bbox_loss = BinnedBboxLoss(bins).to(criterion.proj.device)
        if verbose:
            kind = "Signed box distances: " if bins[0] < 0 else ""
            LOGGER.info(f"{kind}DFL bins start at {float(bins[0])} strides and end at {float(bins[-1])}")
    return criterion


def _assigner_cls(assigner):
    if isinstance(assigner, str):
        if assigner.lower() not in ASSIGNERS:
            raise ValueError(f"Unknown assigner {assigner!r}, expected one of {list(ASSIGNERS)}.")
        return ASSIGNERS[assigner.lower()]
    return assigner


def apply_assigner(model, assigner="lada+", verbose: bool = True, cls_loss: str = "bce", box_floor: float = 0.0,
                   **kwargs):
    """
    Replaces the TaskAlignedAssigner of an Ultralytics detection model's loss with LADA+ ("lada+", default), LADA as
    in the paper ("lada") or an assigner class with the same interface. Extra keyword arguments are passed to the
    assigner. `cls_loss` ("bce", "vfl" or "qfl") picks the class loss and `box_floor` the smallest box loss weight
    of a positive (both experimental). Returns the new criterion. Used by the trainers below and by
    `modules.visualize`; train through `trainer=LADADetectionTrainer`.
    """
    cls = _assigner_cls(assigner)
    model = de_parallel(model)
    criterion = model.init_criterion()
    if not isinstance(criterion, v8DetectionLoss):
        raise NotImplementedError(
            f"{cls.__name__} supports v8DetectionLoss based models only, got {type(criterion).__name__}.")
    match_dfl(criterion, model, verbose)
    criterion.assigner = cls(strides=criterion.stride.tolist(), nc=criterion.nc, **kwargs)
    if cls_loss not in CLS_LOSSES:
        raise ValueError(f"Unknown cls_loss {cls_loss!r}, expected one of {list(CLS_LOSSES)}.")
    if CLS_LOSSES[cls_loss] is not None:
        criterion.bce = CLS_LOSSES[cls_loss]()
    if box_floor > 0:
        criterion.bbox_loss = FlooredBboxLoss(criterion.bbox_loss, box_floor)
    model.criterion = criterion
    if verbose:
        loss = "" if cls_loss == "bce" else f", class loss {cls_loss}"
        loss += f", box weight floor {box_floor}" if box_floor > 0 else ""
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
    `assigner_kwargs` (its arguments), `cls_loss` ("bce", "vfl" or "qfl"), `box_floor` and `prior_epochs`.
    A model with a single output level (`modules.single_level`) trained with LADA+ and no `assigner_kwargs` gets
    `SINGLE_LEVEL_KWARGS`. Subclass to change them:

        class MyTrainer(LADADetectionTrainer):
            assigner_kwargs = {"c3k": 30}
    """
    assigner = "lada+"
    assigner_kwargs = {}
    SINGLE_LEVEL_KWARGS = {"min_size": 40.0}  # small boxes count as 40 px when picking their candidate points
    cls_loss = "bce"
    box_floor = 0.0
    prior_epochs = 0  # > 0: blend the prior IoU into the assigner's IoUs, fading out over this many epochs

    def _options(self):
        kwargs = self.assigner_kwargs
        single = len(de_parallel(self.model).stride) == 1
        if not kwargs and single and _assigner_cls(self.assigner) is LADAPlusAssigner:
            kwargs = self.SINGLE_LEVEL_KWARGS
        return dict(cls_loss=self.cls_loss, box_floor=self.box_floor, **kwargs)

    def _prior_weight(self):
        if self.prior_epochs <= 0:
            return 0.0
        return max(0.0, 1.0 - self.epoch / self.prior_epochs)

    def _setup_train(self, *args, **kwargs):
        super()._setup_train(*args, **kwargs)
        _attach(self, self.assigner, **self._options())
        if self.prior_epochs > 0:
            self.add_callback("on_train_epoch_start", lambda t: _set_prior_weight(t.model, t._prior_weight()))
            LOGGER.info(f"Prior IoU warm-up over {self.prior_epochs} epochs")

    def validate(self):  # the EMA copy can be rebuilt (resume)
        _attach(self, self.assigner, verbose=False, **self._options())
        ema = getattr(getattr(self, "ema", None), "ema", None)
        if ema is not None:
            _set_prior_weight(ema, self._prior_weight())
        return super().validate()


def _set_prior_weight(model, weight: float):
    assigner = getattr(getattr(de_parallel(model), "criterion", None), "assigner", None)
    if assigner is not None and hasattr(assigner, "prior_weight"):
        assigner.prior_weight = weight


class LADAPaperDetectionTrainer(LADADetectionTrainer):
    """`LADADetectionTrainer` with `LADAAssigner`, LADA as in the paper. The reference for `benchmark.py`."""
    assigner = "lada"


class TALDetectionTrainer(DetectionTrainer):
    """Ultralytics' own training (TaskAlignedAssigner); its loss only follows the model's DFL bins (`dfl_bins`). For a
    standard head it is the plain `DetectionTrainer`. The TAL reference for `benchmark.py`."""

    def _match(self):
        for i, m in enumerate((self.model, getattr(getattr(self, "ema", None), "ema", None))):
            m = de_parallel(m) if m is not None else None
            if m is not None and dfl_bins(m) is not None and not isinstance(
                    getattr(getattr(m, "criterion", None), "bbox_loss", None), BinnedBboxLoss):
                m.criterion = match_dfl(m.init_criterion(), m, verbose=i == 0)

    def _setup_train(self, *args, **kwargs):
        super()._setup_train(*args, **kwargs)
        self._match()

    def validate(self):
        self._match()
        return super().validate()


TRAINERS = {"tal": TALDetectionTrainer, "lada+": LADADetectionTrainer, "lada": LADAPaperDetectionTrainer}
