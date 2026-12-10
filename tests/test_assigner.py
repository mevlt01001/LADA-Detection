import pytest
import torch
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import make_anchors

from modules.assigner import LADAAssigner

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
    out = LADAAssigner(STRIDES, NC)(scores, bboxes, anc, torch.zeros(1, 0, 1), torch.zeros(1, 0, 4),
                                    torch.zeros(1, 0, 1))
    assert not out[3].any()
    assert out[2].sum() == 0


PAPER = dict(soft_target=False, min_size=0, match="iou")


@pytest.mark.parametrize("kw", [{}, PAPER])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_gt_gets_positives(seed, kw):
    _, _, _, out = run(LADAAssigner(STRIDES, NC, **kw), BOXES, seed=seed)
    per = positives_per_gt(out, len(BOXES))
    assert all(n >= 1 for n in per), per
    assert all(n <= 20 for n in per), per


@pytest.mark.parametrize("kw", [{}, PAPER])
def test_small_object_inside_large_keeps_positives(kw):
    # an 8 px helmet inside a person: with the default settings its only candidate is the stride 32 anchor at its
    # center, which is also the person's best anchor (it predicts "person" with the person box)
    gt = torch.tensor([[100, 60, 400, 600], [236, 300, 244, 308]], dtype=torch.float).view(1, 2, 4)
    anc = anchors()
    scores = predictions(anc)[0]
    scores[0, (anc == torch.tensor([240.0, 304.0])).all(1), 0] = 0.95
    bboxes = gt[:, :1].expand(1, anc.shape[0], 4).clone()
    labels = torch.tensor([0.0, 1.0]).view(1, 2, 1)
    out = LADAAssigner(STRIDES, NC, **kw)(scores, bboxes, anc, labels, gt, torch.ones(1, 2, 1))
    per = positives_per_gt(out, 2)
    assert all(n >= 1 for n in per), per


def test_resolve_keeps_one_positive_per_gt():
    # gt 0 has the lowest cost on every anchor it shares with gt 1
    akey, gkey = torch.tensor([0, 1, 2, 0, 1]), torch.tensor([0, 0, 0, 1, 1])
    win = LADAAssigner._resolve(akey, gkey, torch.tensor([1.0, 2.0, 3.0, 5.0, 4.0]), 3, 2)
    assert win.tolist() == [True, False, True, False, True]
    # both gts have their best pair on anchor 0: the loser gets its next best free anchor
    akey, gkey = torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 1, 1])
    win = LADAAssigner._resolve(akey, gkey, torch.tensor([1.0, 2.0, 1.5, 3.0]), 2, 2)
    assert win.tolist() == [True, False, False, True]
    # gt 1 has a single pair, on gt 0's best anchor: it wins it, gt 0 keeps its other anchors
    akey, gkey = torch.tensor([0, 1, 2, 0]), torch.tensor([0, 0, 0, 1])
    win = LADAAssigner._resolve(akey, gkey, torch.tensor([1.0, 2.0, 3.0, 4.0]), 3, 2)
    assert win.tolist() == [False, True, True, True]


def test_padding_is_ignored():
    boxes = BOXES[:2] + [[0, 0, 0, 0]]
    _, _, _, out = run(LADAAssigner(STRIDES, NC), boxes, mask=[1, 1, 0])
    assert positives_per_gt(out, 3)[2] == 0


def test_targets_match_assigned_gt():
    labels = [0, 1, 2, 3, 4]
    _, gt, bboxes, out = run(LADAAssigner(STRIDES, NC, soft_target=False), BOXES, labels=labels)
    target_labels, target_bboxes, target_scores, fg, idx = (x[0] for x in out)
    assert torch.equal(target_labels[fg], torch.tensor(labels)[idx[fg]])
    assert torch.equal(target_bboxes[fg], gt[0][idx[fg]])
    assert torch.equal(target_scores[fg].sum(-1), torch.ones(int(fg.sum())))
    assert (target_scores[~fg] == 0).all()
    assert (target_labels[~fg] == NC).all()


def test_soft_target_is_iou():
    _, _, bboxes, out = run(LADAAssigner(STRIDES, NC, soft_target=True), BOXES)
    _, target_bboxes, target_scores, fg, _ = (x[0] for x in out)
    iou = bbox_iou(bboxes[0][fg], target_bboxes[fg], xywh=False).view(-1).clamp(min=0)
    assert torch.allclose(target_scores[fg].sum(-1), iou, atol=1e-6)


def test_align_target():
    _, _, bboxes, out = run(LADAAssigner(STRIDES, NC, soft_target="align"), BOXES)
    _, _, _, fg_iou, gt_iou = (x[0] for x in run(LADAAssigner(STRIDES, NC, soft_target=True), BOXES)[3])
    _, target_bboxes, target_scores, fg, gt_idx = (x[0] for x in out)
    assert torch.equal(fg, fg_iou) and torch.equal(gt_idx[fg], gt_iou[fg])  # same positives, only targets differ
    ciou = bbox_iou(bboxes[0][fg], target_bboxes[fg], xywh=False, CIoU=True).view(-1).clamp(min=0)
    t = target_scores[fg].sum(-1)
    assert (t <= ciou.max() + 1e-6).all()
    checked = 0
    for g in gt_idx[fg].unique():  # the best aligned positive of a gt gets the gt's best CIoU (as in TAL)
        m = gt_idx[fg] == g
        assert t[m].max() <= ciou[m].max() + 1e-6
        if ciou[m].max() > 0.1:  # below this s^0.5 * u^6 is under eps
            assert torch.isclose(t[m].max(), ciou[m].max(), atol=1e-4)
            checked += 1
    assert checked > 0


def test_dlt_std_widens_threshold():
    a = run(LADAAssigner(STRIDES, NC), BOXES)
    st0 = LADAAssigner(STRIDES, NC).stages(*predictions(a[0]), a[0], torch.zeros(1, len(BOXES), 1), a[1],
                                           torch.ones(1, len(BOXES), 1))
    st1 = LADAAssigner(STRIDES, NC, dlt_std=1.0).stages(*predictions(a[0]), a[0], torch.zeros(1, len(BOXES), 1),
                                                         a[1], torch.ones(1, len(BOXES), 1))
    assert torch.equal(st0["c3"], st1["c3"])
    assert (st1["final"] | ~st0["final"]).all() and st1["final"].sum() > st0["final"].sum()


def test_positives_inside_gt():
    anc, gt, _, out = run(LADAAssigner(STRIDES, NC), BOXES[2:])
    fg, idx = out[3][0], out[4][0]
    p, box = anc[fg], gt[0][idx[fg]]
    assert ((p > box[:, :2]) & (p < box[:, 2:])).all()


def test_epcp_follows_aspect_ratio():
    st = LADAAssigner(STRIDES, NC).stages(*predictions(anchors()), anchors(),
                                          torch.zeros(1, 1, 1), torch.tensor([[[20., 400., 620., 440.]]]),
                                          torch.ones(1, 1, 1))
    c1 = anchors()[st["c1"][0, 0]]
    span = c1.max(0).values - c1.min(0).values
    assert span[0] > 4 * span[1]


def test_stages_are_nested():
    st = LADAAssigner(STRIDES, NC).stages(*predictions(anchors()), anchors(),
                                          torch.zeros(1, len(BOXES), 1), torch.tensor([BOXES], dtype=torch.float),
                                          torch.ones(1, len(BOXES), 1))
    assert (st["final"] <= st["c3"]).all() and (st["c3"] <= st["c2"]).all() and (st["c2"] <= st["c1"]).all()
    assert (st["c3"].sum(-1) <= 20).all()


def test_chunked_equals_full():
    anc = anchors()
    scores, bboxes = predictions(anc, batch=4)
    gt = torch.tensor([BOXES] * 4, dtype=torch.float)
    lb = torch.randint(0, NC, (4, len(BOXES), 1)).float()
    mk = torch.ones(4, len(BOXES), 1)
    full = LADAAssigner(STRIDES, NC)(scores, bboxes, anc, lb, gt, mk)
    small = LADAAssigner(STRIDES, NC)
    small.max_pairs = len(BOXES) * anc.shape[0]  # one image per chunk
    chunked = small(scores, bboxes, anc, lb, gt, mk)
    for i, (x, y) in enumerate(zip(full, chunked)):
        assert torch.allclose(x, y, atol=1e-6) if i == 2 else torch.equal(x, y)  # target_scores: float rounding


def test_ultralytics_loss_backward():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    from modules.ultralytics_trainer import apply_lada

    model = YOLO("yolo11n.yaml").model
    model.args = get_cfg()
    apply_lada(model, verbose=False)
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
    assert isinstance(model.criterion.assigner, LADAAssigner)
