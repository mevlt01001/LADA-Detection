import pytest
import torch
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import make_anchors

from everybox.assigner import EveryBoxAssigner

STRIDES = [8, 16, 32]
NC = 5


def anchors(imgsz=640):
    feats = [torch.zeros(1, 1, imgsz // s, imgsz // s) for s in STRIDES]
    points, stride = make_anchors(feats, torch.tensor(STRIDES, dtype=torch.float), 0.5)
    return points * stride


def predictions(anc, batch=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand(batch, anc.shape[0], NC, generator=g) * 0.2
    wh = torch.rand(batch, anc.shape[0], 2, generator=g) * 80 + 4
    center = anc.unsqueeze(0).expand(batch, -1, -1)
    return scores, torch.cat([center - wh / 2, center + wh / 2], -1)


def run(assigner, boxes, labels=None, mask=None, seed=0):
    anc = anchors()
    gt = torch.tensor(boxes, dtype=torch.float).view(1, -1, 4)
    G = gt.shape[1]
    lb = torch.tensor(labels if labels is not None else [0] * G, dtype=torch.float).view(1, G, 1)
    mk = torch.tensor(mask if mask is not None else [1] * G, dtype=torch.float).view(1, G, 1)
    scores, bboxes = predictions(anc, seed=seed)
    out = assigner(scores, bboxes, anc, lb, gt, mk)
    return anc, gt, bboxes, out


def stages(assigner, boxes):
    anc = anchors()
    G = len(boxes)
    return assigner.stages(*predictions(anc), anc, torch.zeros(1, G, 1), torch.tensor([boxes], dtype=torch.float),
                           torch.ones(1, G, 1))


def positives_per_gt(out, G):
    fg, idx = out[3][0], out[4][0]
    return [int((fg & (idx == g)).sum()) for g in range(G)]


BOXES = [
    [100, 100, 103, 103],   # 3 px
    [200, 50, 212, 62],     # 12 px
    [300, 300, 340, 340],   # 40 px
    [20, 400, 620, 440],    # 600 x 40, elongated
    [60, 60, 600, 600],     # 540 px
]


def test_no_gt():
    anc = anchors()
    scores, bboxes = predictions(anc)
    out = EveryBoxAssigner(STRIDES, NC)(scores, bboxes, anc, torch.zeros(1, 0, 1), torch.zeros(1, 0, 4),
                                        torch.zeros(1, 0, 1))
    assert not out[3].any()
    assert out[2].sum() == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_gt_gets_positives(seed):
    _, _, _, out = run(EveryBoxAssigner(STRIDES, NC), BOXES, seed=seed)
    per = positives_per_gt(out, len(BOXES))
    assert all(1 <= n <= 20 for n in per), per


def test_small_object_inside_large():
    # an 8 px helmet inside a person: its only candidate is the stride 32 anchor at its center, which is also the
    # person's best anchor (it predicts "person" with the person box); the helmet must keep it
    gt = torch.tensor([[100, 60, 400, 600], [236, 300, 244, 308]], dtype=torch.float).view(1, 2, 4)
    anc = anchors()
    scores = predictions(anc)[0]
    scores[0, (anc == torch.tensor([240.0, 304.0])).all(1), 0] = 0.95
    bboxes = gt[:, :1].expand(1, anc.shape[0], 4).clone()
    labels = torch.tensor([0.0, 1.0]).view(1, 2, 1)
    out = EveryBoxAssigner(STRIDES, NC)(scores, bboxes, anc, labels, gt, torch.ones(1, 2, 1))
    assert all(n >= 1 for n in positives_per_gt(out, 2))


def test_objects_share_candidates():
    # overlapping objects keep their shared candidate points; each point then goes to one of them
    boxes = [[100, 100, 300, 300], [150, 150, 400, 350], [120, 90, 180, 160]]
    cand = stages(EveryBoxAssigner(STRIDES, NC), boxes)["candidates"][0]
    assert (cand.sum(0) > 1).sum() > 3
    _, _, _, out = run(EveryBoxAssigner(STRIDES, NC), boxes)
    assert all(n >= 1 for n in positives_per_gt(out, 3))


def test_resolve_keeps_one_positive_per_gt():
    # gt 0 has the lowest cost on every anchor it shares with gt 1
    akey, gkey = torch.tensor([0, 1, 2, 0, 1]), torch.tensor([0, 0, 0, 1, 1])
    win = EveryBoxAssigner._resolve(akey, gkey, torch.tensor([1.0, 2.0, 3.0, 5.0, 4.0]), 3, 2)
    assert win.tolist() == [True, False, True, False, True]
    # both gts have their best pair on anchor 0: the loser gets its next best free anchor
    akey, gkey = torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 1, 1])
    win = EveryBoxAssigner._resolve(akey, gkey, torch.tensor([1.0, 2.0, 1.5, 3.0]), 2, 2)
    assert win.tolist() == [True, False, False, True]
    # gt 1 has a single pair, on gt 0's best anchor: it wins it, gt 0 keeps its other anchors
    akey, gkey = torch.tensor([0, 1, 2, 0]), torch.tensor([0, 0, 0, 1])
    win = EveryBoxAssigner._resolve(akey, gkey, torch.tensor([1.0, 2.0, 3.0, 4.0]), 3, 2)
    assert win.tolist() == [False, True, True, True]


def test_padding_is_ignored():
    boxes = BOXES[:2] + [[0, 0, 0, 0]]
    _, _, _, out = run(EveryBoxAssigner(STRIDES, NC), boxes, mask=[1, 1, 0])
    assert positives_per_gt(out, 3)[2] == 0


def test_targets_match_assigned_gt():
    labels = [0, 1, 2, 3, 4]
    _, gt, bboxes, out = run(EveryBoxAssigner(STRIDES, NC), BOXES, labels=labels)
    target_labels, target_bboxes, target_scores, fg, idx = (x[0] for x in out)
    assert torch.equal(target_labels[fg], torch.tensor(labels)[idx[fg]])
    assert torch.equal(target_bboxes[fg], gt[0][idx[fg]])
    assert (target_scores[fg].argmax(-1) == target_labels[fg])[target_scores[fg].sum(-1) > 0].all()
    assert (target_scores[~fg] == 0).all()
    assert (target_labels[~fg] == NC).all()


def test_align_target():
    _, _, bboxes, out = run(EveryBoxAssigner(STRIDES, NC), BOXES)
    _, target_bboxes, target_scores, fg, gt_idx = (x[0] for x in out)
    ciou = bbox_iou(bboxes[0][fg], target_bboxes[fg], xywh=False, CIoU=True).view(-1).clamp(min=0)
    t = target_scores[fg].sum(-1)
    checked = 0
    for g in gt_idx[fg].unique():  # the best aligned positive of a gt gets the gt's best CIoU (as in TAL)
        m = gt_idx[fg] == g
        assert t[m].max() <= ciou[m].max() + 1e-6
        if ciou[m].max() > 0.1:  # below this s^0.5 * u^6 is under eps
            assert torch.isclose(t[m].max(), ciou[m].max(), atol=1e-4)
            checked += 1
    assert checked > 0


def test_positives_inside_gt():
    anc, gt, _, out = run(EveryBoxAssigner(STRIDES, NC), BOXES[2:])
    fg, idx = out[3][0], out[4][0]
    p, box = anc[fg], gt[0][idx[fg]]
    assert ((p > box[:, :2]) & (p < box[:, 2:])).all()


def test_center_region_follows_aspect_ratio():
    cand = anchors()[stages(EveryBoxAssigner(STRIDES, NC), [[20., 400., 620., 440.]])["candidates"][0, 0]]
    span = cand.max(0).values - cand.min(0).values
    assert span[0] > 4 * span[1]


def test_options_change_candidates():
    small = [[300, 300, 306, 306]]
    n = lambda **kw: int(stages(EveryBoxAssigner(STRIDES, NC, **kw), small)["candidates"].sum())
    assert n(min_size=40) > n() > n(min_size=0)
    big = [[60, 60, 600, 600]]
    m = lambda **kw: int(stages(EveryBoxAssigner(STRIDES, NC, **kw), big)["candidates"].sum())
    assert m(r=5) > m()


def test_stages_are_nested():
    st = stages(EveryBoxAssigner(STRIDES, NC), BOXES)
    assert (st["positives"] <= st["overall"]).all() and (st["overall"] <= st["per_level"]).all()
    assert (st["per_level"] <= st["candidates"]).all() and (st["overall"].sum(-1) <= 20).all()


def test_chunked_equals_full():
    anc = anchors()
    scores, bboxes = predictions(anc, batch=4)
    gt = torch.tensor([BOXES] * 4, dtype=torch.float)
    lb = torch.randint(0, NC, (4, len(BOXES), 1)).float()
    mk = torch.ones(4, len(BOXES), 1)
    full = EveryBoxAssigner(STRIDES, NC)(scores, bboxes, anc, lb, gt, mk)
    small = EveryBoxAssigner(STRIDES, NC)
    small.max_pairs = len(BOXES) * anc.shape[0]  # one image per chunk
    chunked = small(scores, bboxes, anc, lb, gt, mk)
    for i, (x, y) in enumerate(zip(full, chunked)):
        assert torch.allclose(x, y, atol=1e-6) if i == 2 else torch.equal(x, y)  # target_scores: float rounding


def test_ultralytics_loss_backward():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    from everybox.ultralytics_trainer import apply_assigner

    model = YOLO("yolo11n.yaml").model
    model.args = get_cfg()
    apply_assigner(model, verbose=False)
    model.train()
    batch = {
        "img": torch.rand(2, 3, 320, 320),
        "batch_idx": torch.tensor([0., 0., 1.]),
        "cls": torch.tensor([[1.], [2.], [3.]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.4], [0.2, 0.2, 0.05, 0.05], [0.6, 0.4, 0.5, 0.2]]),
    }
    loss, _ = model.loss(batch)
    loss.sum().backward()
    assert torch.isfinite(loss).all()
    assert type(model.criterion.assigner) is EveryBoxAssigner



def test_end_to_end_loss():
    """YOLO26: EveryBox in the one-to-many branch, TAL (one point per object) in the one-to-one branch."""
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.tal import TaskAlignedAssigner

    from everybox.ultralytics_trainer import apply_assigner

    model = YOLO("yolo26n.yaml").model
    model.args = get_cfg()
    criterion = apply_assigner(model, verbose=False)
    assert type(criterion.one2many.assigner) is EveryBoxAssigner
    assert type(criterion.one2one.assigner) is TaskAlignedAssigner
    model.train()
    batch = {
        "img": torch.rand(2, 3, 320, 320),
        "batch_idx": torch.tensor([0., 0., 1.]),
        "cls": torch.tensor([[1.], [2.], [3.]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.4], [0.2, 0.2, 0.05, 0.05], [0.6, 0.4, 0.5, 0.2]]),
    }
    loss, _ = model.loss(batch)
    loss.sum().backward()
    assert torch.isfinite(loss).all()

def test_trainers():
    from everybox.ultralytics_trainer import TRAINERS, EveryBoxTrainer, TALTrainer

    assert TRAINERS == {"tal": TALTrainer, "everybox": EveryBoxTrainer}


def test_dfl_bins():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.loss import BboxLoss, DFLoss

    from everybox.ultralytics_trainer import BinnedBboxLoss, BinnedDFLoss, apply_assigner, dfl_bins

    model = YOLO("yolo11n.yaml").model
    model.args = get_cfg()
    assert dfl_bins(model) is None
    assert not isinstance(apply_assigner(model, verbose=False).bbox_loss, BinnedBboxLoss)  # standard head unchanged

    bins = torch.arange(16.0) - 0.5
    dfl = model.model[-1].dfl.conv
    dfl.weight.data[:] = bins.view(dfl.weight.shape)
    criterion = apply_assigner(model, verbose=False)
    assert torch.equal(dfl_bins(model), bins) and isinstance(criterion.bbox_loss, BinnedBboxLoss)
    assert torch.equal(criterion.proj, bins)  # the loss decodes like the model

    # equal to Ultralytics' DFL loss for the standard and the shifted bins
    torch.manual_seed(0)
    pred, target = torch.randn(40, 16), torch.rand(10, 4) * 18 - 1
    assert torch.allclose(BinnedDFLoss(torch.arange(16.0))(pred, target), DFLoss(16)(pred, target.clone()))
    assert torch.allclose(BinnedDFLoss(bins)(pred, target), DFLoss(16)(pred, target + 0.5))
    # uneven bins: a target on a bin puts all weight there
    uneven = torch.tensor([-0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24.0])
    hot = torch.full((4, 16), -30.0)
    hot[torch.arange(4), torch.tensor([1, 6, 10, 13])] = 30.0
    assert BinnedDFLoss(uneven)(hot, torch.tensor([[0.0, 3.0, 8.0, 16.0]])).item() < 1e-6

    # standard bins give Ultralytics' BboxLoss; shifted bins do not clamp an anchor outside its box
    anc = torch.tensor([[2.5, 2.5], [5.5, 5.5]])
    box = torch.tensor([[[1.0, 1.0, 4.0, 4.0], [5.6, 5.0, 6.0, 5.4]]])
    args = (torch.randn(1, 2, 64), box + 0.1, anc, box, torch.ones(1, 2, 1), torch.tensor(2.0),
            torch.ones(1, 2, dtype=torch.bool), torch.tensor([416.0, 416.0]), torch.ones(2, 1))
    for a, b in zip(BinnedBboxLoss(torch.arange(16.0))(*args), BboxLoss(16)(*args)):
        assert torch.allclose(a, b)
    assert BinnedBboxLoss(bins)(*args)[1] != BinnedBboxLoss(torch.arange(16.0))(*args)[1]


@pytest.mark.parametrize("fuse_p5", [False, True])
def test_single_level_model(tmp_path, fuse_p5):
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    from everybox.single_level import single_level_model
    from everybox.ultralytics_trainer import BinnedBboxLoss, EveryBoxTrainer, apply_assigner

    source = YOLO("yolo11n.yaml")
    model = single_level_model(source, out=tmp_path / "p4.pt", fuse_p5=fuse_p5, verbose=False).model.float()
    assert model.stride.tolist() == [16.0]
    assert model.model[-1].dfl.conv.weight.flatten()[[0, -1]].tolist() == [-1.0, 14.0]
    a, b = source.model.state_dict(), model.state_dict()  # the checkpoint is saved in half precision
    assert torch.equal(a["model.19.cv1.conv.weight"].half().float(), b["model.19.cv1.conv.weight"])  # P4 kept
    head, new_head = len(source.model.model) - 1, len(model.model) - 1
    assert torch.equal(a[f"model.{head}.cv2.1.2.weight"].half().float(), b[f"model.{new_head}.cv2.0.2.weight"])

    model.eval()
    assert model(torch.zeros(1, 3, 416, 416))[0].shape == (1, 84, 26 * 26)  # one 26 x 26 grid
    model.train()
    model.args = get_cfg()
    trainer = EveryBoxTrainer.__new__(EveryBoxTrainer)
    trainer.model = model
    assert trainer._options()["min_size"] == 40.0  # the single-level default
    criterion = apply_assigner(model, verbose=False, **trainer._options())
    assert isinstance(criterion.bbox_loss, BinnedBboxLoss) and criterion.assigner.min_size == 40.0
    batch = {"img": torch.rand(1, 3, 320, 320), "batch_idx": torch.zeros(2), "cls": torch.tensor([[0.0], [1.0]]),
             "bboxes": torch.tensor([[0.3, 0.3, 0.05, 0.05], [0.6, 0.6, 0.5, 0.4]])}
    loss, _ = model.loss(batch)
    loss.sum().backward()


def test_single_level_model_needs_yolo11(tmp_path):
    from ultralytics import YOLO

    from everybox.single_level import single_level_model

    with pytest.raises(ValueError):
        single_level_model(YOLO("yolov8n.yaml"), out=tmp_path / "x.pt", verbose=False)
