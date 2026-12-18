"""
Ultralytics trainers. `EveryBoxTrainer` trains with EveryBox, `TALTrainer` with Ultralytics' own assigner
(TAL). Both make the loss follow the model's DFL bins, so they also train the single-grid models of
`everybox.single_level`.
"""
import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.block import DFL
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist
from ultralytics.utils.torch_utils import unwrap_model

from .assigner import EveryBoxAssigner


def dfl_bins(model):
    """
    The distance, in strides, of each DFL bin of the model's head, read from its frozen DFL weights. None for the
    standard bins 0 .. reg_max - 1. Other bins change what the head can predict without changing its size, e.g.
    `arange(reg_max) - 0.5`: signed distances, so an anchor point up to half a stride outside a box (the nearest point
    of a box smaller than the stride) can predict it. Because the bins are the model's own weights, its checkpoints
    predict and export with plain Ultralytics; the trainers here make the loss follow them.
    """
    dfl = getattr(unwrap_model(model).model[-1], "dfl", None)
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


def detection_losses(criterion):
    """
    The `v8DetectionLoss` parts of a criterion and the ones whose assigner EveryBox replaces, as two lists. A detection
    loss is both. An end-to-end loss (YOLO26, YOLOv10) has two branches: EveryBox replaces the assigner of the
    one-to-many branch; the one-to-one branch keeps TAL, which gives each object one point, as NMS-free inference needs.
    """
    if isinstance(criterion, v8DetectionLoss):
        return [criterion], [criterion]
    o2m, o2o = getattr(criterion, "one2many", None), getattr(criterion, "one2one", None)
    if isinstance(o2m, v8DetectionLoss) and isinstance(o2o, v8DetectionLoss):
        return [o2m, o2o], [o2m]
    return [], []


def uses_everybox(criterion) -> bool:
    replaced = detection_losses(criterion)[1]
    return bool(replaced) and all(isinstance(c.assigner, EveryBoxAssigner) for c in replaced)


def apply_assigner(model, verbose: bool = True, **kwargs):
    """
    Replaces the TaskAlignedAssigner of an Ultralytics detection model's loss with EveryBox (for an end-to-end model,
    in its one-to-many branch); keyword arguments go to `EveryBoxAssigner`. Returns the new criterion. Train through
    `trainer=EveryBoxTrainer`.
    """
    model = unwrap_model(model)
    old = getattr(model, "criterion", None)
    criterion = model.init_criterion()
    parts, replaced = detection_losses(criterion)
    if not replaced:
        raise NotImplementedError(f"EveryBox supports v8DetectionLoss based models only, "
                                  f"got {type(criterion).__name__}.")
    for c in parts:
        match_dfl(c, model, verbose)
    for c in replaced:
        c.assigner = EveryBoxAssigner(strides=c.stride.tolist(), nc=c.nc, **kwargs)
    for k in ("updates", "o2m", "o2o"):  # the schedule of an end-to-end loss, kept on resume
        if hasattr(old, k) and hasattr(criterion, k):
            setattr(criterion, k, getattr(old, k))
    model.criterion = criterion
    if verbose:
        where = " in the one-to-many branch" if replaced[0] is not criterion else ""
        LOGGER.info(f"EveryBox enabled{where} ({replaced[0].assigner.extra_repr()})")
    return criterion


def _attach(trainer, verbose: bool = True, **kwargs):
    """Puts EveryBox on the trained model and on its EMA copy, which computes the validation losses."""
    ema = getattr(getattr(trainer, "ema", None), "ema", None)
    for i, m in enumerate((trainer.model, ema)):
        if m is not None and not uses_everybox(getattr(unwrap_model(m), "criterion", None)):
            apply_assigner(m, verbose=verbose and i == 0, **kwargs)


class EveryBoxTrainer(DetectionTrainer):
    """
    Standard Ultralytics `DetectionTrainer` whose loss uses `EveryBoxAssigner` instead of
    `TaskAlignedAssigner`. Dataloader, augmentation, AMP, EMA, validation (mAP), checkpoints (`best.pt`, `last.pt`)
    are untouched, so the resulting weights are ordinary Ultralytics checkpoints.

        model = YOLO("yolo11n.pt")
        model.train(data="dataset.yaml", epochs=100, imgsz=640, trainer=EveryBoxTrainer)

        model = YOLO("runs/detect/train/weights/best.pt")  # loads without this repository
        model.export(format="onnx")

    `assigner_kwargs` are the arguments of `EveryBoxAssigner`. A single-grid model (`everybox.single_level`) with no
    `assigner_kwargs` gets `SINGLE_LEVEL_KWARGS`. Subclass to change them:

        class MyTrainer(EveryBoxTrainer):
            assigner_kwargs = {"reg_weight": 3.0}
    """
    assigner_kwargs = {}
    SINGLE_LEVEL_KWARGS = {"min_size": 40.0}  # small boxes count as 40 px when picking their candidate points

    def _options(self):
        if not self.assigner_kwargs and len(unwrap_model(self.model).stride) == 1:
            return self.SINGLE_LEVEL_KWARGS
        return self.assigner_kwargs

    def _setup_train(self, *args, **kwargs):
        super()._setup_train(*args, **kwargs)
        _attach(self, **self._options())

    def validate(self):  # the EMA copy can be rebuilt (resume)
        _attach(self, verbose=False, **self._options())
        return super().validate()


class TALTrainer(DetectionTrainer):
    """Ultralytics' own training (TaskAlignedAssigner), with a loss that follows the model's DFL bins (`dfl_bins`).
    For a standard head it is the plain `DetectionTrainer`. The TAL reference of `benchmark.py`."""

    def _match(self):
        for i, m in enumerate((self.model, getattr(getattr(self, "ema", None), "ema", None))):
            m = unwrap_model(m) if m is not None else None
            if m is not None and dfl_bins(m) is not None and not isinstance(
                    getattr(getattr(m, "criterion", None), "bbox_loss", None), BinnedBboxLoss):
                m.criterion = match_dfl(m.init_criterion(), m, verbose=i == 0)

    def _setup_train(self, *args, **kwargs):
        super()._setup_train(*args, **kwargs)
        self._match()

    def validate(self):
        self._match()
        return super().validate()


TRAINERS = {"tal": TALTrainer, "everybox": EveryBoxTrainer}
