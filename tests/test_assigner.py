import pytest
import torch
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import make_anchors

from modules.assigner import LADAAssigner, LADAPlusAssigner

STRIDES = [8, 16, 32]
NC = 5
BOTH = [LADAAssigner, LADAPlusAssigner]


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


def helmet_on_person(cls):
    # an 8 px helmet inside a person: with LADA+ its only candidate is the stride 32 anchor at its center, which is
    # also the person's best anchor (it predicts "person" with the person box)
    gt = torch.tensor([[100, 60, 400, 600], [236, 300, 244, 308]], dtype=torch.float).view(1, 2, 4)
    anc = anchors()
    scores = predictions(anc)[0]
    scores[0, (anc == torch.tensor([240.0, 304.0])).all(1), 0] = 0.95
    bboxes = gt[:, :1].expand(1, anc.shape[0], 4).clone()
    labels = torch.tensor([0.0, 1.0]).view(1, 2, 1)
    return positives_per_gt(cls(STRIDES, NC)(scores, bboxes, anc, labels, gt, torch.ones(1, 2, 1)), 2)


@pytest.mark.parametrize("cls", BOTH)
def test_no_gt(cls):
    anc = anchors()
    scores, bboxes = predictions(anc)
    out = cls(STRIDES, NC)(scores, bboxes, anc, torch.zeros(1, 0, 1), torch.zeros(1, 0, 4), torch.zeros(1, 0, 1))
    assert not out[3].any()
    assert out[2].sum() == 0


def test_lada_plus_is_lada_with_four_changes():
    plus = dict(soft_target="align", min_size=24, match="cla", keep_all_gts=True)
    a = run(LADAPlusAssigner(STRIDES, NC), BOXES)[3]
    b = run(LADAAssigner(STRIDES, NC, **plus), BOXES)[3]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    c = run(LADAAssigner(STRIDES, NC), BOXES)[3]
    assert not torch.equal(a[3], c[3])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lada_plus_every_gt_gets_positives(seed):
    _, _, _, out = run(LADAPlusAssigner(STRIDES, NC), BOXES, seed=seed)
    per = positives_per_gt(out, len(BOXES))
    assert all(1 <= n <= 20 for n in per), per


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lada_small_gts(seed):
    # paper: no anchor center inside the 3 px box, so no candidates; the 12 px box keeps its low quality match
    _, _, _, out = run(LADAAssigner(STRIDES, NC), BOXES, seed=seed)
    per = positives_per_gt(out, len(BOXES))
    assert per[0] == 0 and per[1] >= 1 and all(1 <= n <= 20 for n in per[1:]), per


def test_small_object_inside_large():
    assert all(n >= 1 for n in helmet_on_person(LADAPlusAssigner))
    assert helmet_on_person(LADAAssigner)[1] == 0  # the paper's assignment loses the helmet


def test_lada_anchor_belongs_to_one_gt():
    # preliminary matching: an anchor is a candidate of the gt whose box has the largest IoU with its anchor box
    # (only a gt's own best IoU anchors, its low quality matches, can be shared); LADA+ keeps the shared candidates
    boxes = [[100, 100, 300, 300], [150, 150, 400, 350], [120, 90, 180, 160]]
    lada = stages(LADAAssigner(STRIDES, NC), boxes)["c1"][0]
    plus = stages(LADAPlusAssigner(STRIDES, NC), boxes)["c1"][0]
    assert (lada.sum(0) > 1).sum() <= 3 < (plus.sum(0) > 1).sum()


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


def test_lowest_one_winner_per_anchor():
    akey, gkey = torch.tensor([0, 1, 2, 0, 1]), torch.tensor([0, 0, 0, 1, 1])
    win = LADAAssigner._lowest(akey, gkey, torch.tensor([1.0, 2.0, 3.0, 5.0, 2.0]), 3, 2)
    assert win.tolist() == [True, True, True, False, False]  # tie on anchor 1 goes to the first pair


@pytest.mark.parametrize("cls", BOTH)
def test_padding_is_ignored(cls):
    boxes = BOXES[:2] + [[0, 0, 0, 0]]
    _, _, _, out = run(cls(STRIDES, NC), boxes, mask=[1, 1, 0])
    assert positives_per_gt(out, 3)[2] == 0


def test_targets_match_assigned_gt():
    labels = [0, 1, 2, 3, 4]
    _, gt, bboxes, out = run(LADAAssigner(STRIDES, NC), BOXES, labels=labels)  # paper: class target 1
    target_labels, target_bboxes, target_scores, fg, idx = (x[0] for x in out)
    assert torch.equal(target_labels[fg], torch.tensor(labels)[idx[fg]])
    assert torch.equal(target_bboxes[fg], gt[0][idx[fg]])
    assert torch.equal(target_scores[fg].sum(-1), torch.ones(int(fg.sum())))
    assert (target_scores[~fg] == 0).all()
    assert (target_labels[~fg] == NC).all()


def test_soft_target_is_iou():
    _, _, bboxes, out = run(LADAPlusAssigner(STRIDES, NC, soft_target=True), BOXES)
    _, target_bboxes, target_scores, fg, _ = (x[0] for x in out)
    iou = bbox_iou(bboxes[0][fg], target_bboxes[fg], xywh=False).view(-1).clamp(min=0)
    assert torch.allclose(target_scores[fg].sum(-1), iou, atol=1e-6)


def test_align_target():
    _, _, bboxes, out = run(LADAPlusAssigner(STRIDES, NC), BOXES)
    _, _, _, fg_iou, gt_iou = (x[0] for x in run(LADAPlusAssigner(STRIDES, NC, soft_target=True), BOXES)[3])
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


@pytest.mark.parametrize("cls", BOTH)
def test_dlt_std_widens_threshold(cls):
    st0, st1 = stages(cls(STRIDES, NC), BOXES), stages(cls(STRIDES, NC, dlt_std=1.0), BOXES)
    assert torch.equal(st0["c3"], st1["c3"])
    assert (st1["final"] | ~st0["final"]).all() and st1["final"].sum() > st0["final"].sum()


@pytest.mark.parametrize("cls", BOTH)
def test_positives_inside_gt(cls):
    anc, gt, _, out = run(cls(STRIDES, NC), BOXES[2:])
    fg, idx = out[3][0], out[4][0]
    p, box = anc[fg], gt[0][idx[fg]]
    assert ((p > box[:, :2]) & (p < box[:, 2:])).all()


@pytest.mark.parametrize("cls", BOTH)
def test_epcp_follows_aspect_ratio(cls):
    c1 = anchors()[stages(cls(STRIDES, NC), [[20., 400., 620., 440.]])["c1"][0, 0]]
    span = c1.max(0).values - c1.min(0).values
    assert span[0] > 4 * span[1]


@pytest.mark.parametrize("cls", BOTH)
def test_stages_are_nested(cls):
    st = stages(cls(STRIDES, NC), BOXES)
    assert (st["final"] <= st["c3"]).all() and (st["c3"] <= st["c2"]).all() and (st["c2"] <= st["c1"]).all()
    assert (st["c3"].sum(-1) <= 20).all()


@pytest.mark.parametrize("cls", BOTH)
def test_chunked_equals_full(cls):
    anc = anchors()
    scores, bboxes = predictions(anc, batch=4)
    gt = torch.tensor([BOXES] * 4, dtype=torch.float)
    lb = torch.randint(0, NC, (4, len(BOXES), 1)).float()
    mk = torch.ones(4, len(BOXES), 1)
    full = cls(STRIDES, NC)(scores, bboxes, anc, lb, gt, mk)
    small = cls(STRIDES, NC)
    small.max_pairs = len(BOXES) * anc.shape[0]  # one image per chunk
    chunked = small(scores, bboxes, anc, lb, gt, mk)
    for i, (x, y) in enumerate(zip(full, chunked)):
        assert torch.allclose(x, y, atol=1e-6) if i == 2 else torch.equal(x, y)  # target_scores: float rounding


@pytest.mark.parametrize("name, cls", [("lada+", LADAPlusAssigner), ("lada", LADAAssigner)])
def test_ultralytics_loss_backward(name, cls):
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    from modules.ultralytics_trainer import apply_assigner

    model = YOLO("yolo11n.yaml").model
    model.args = get_cfg()
    apply_assigner(model, name, verbose=False)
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
    assert type(model.criterion.assigner) is cls


def test_unknown_assigner():
    from modules.ultralytics_trainer import apply_assigner

    with pytest.raises(ValueError):
        apply_assigner(None, "atss")


def test_trainers_use_lada_plus_by_default():
    from modules.ultralytics_trainer import TRAINERS, LADADetectionTrainer, LADAPaperDetectionTrainer, _assigner_cls

    assert _assigner_cls(LADADetectionTrainer.assigner) is LADAPlusAssigner
    assert _assigner_cls(LADAPaperDetectionTrainer.assigner) is LADAAssigner
    assert TRAINERS["lada+"] is LADADetectionTrainer and TRAINERS["lada"] is LADAPaperDetectionTrainer


def _random_batch(seed=0, B=2, G=6, imgsz=320, nc=4):
    torch.manual_seed(seed)
    strides = [8, 16, 32]
    feats = [torch.zeros(1, 1, imgsz // s, imgsz // s) for s in strides]
    anc, st = make_anchors(feats, torch.tensor(strides, dtype=torch.float), 0.5)
    anc = anc * st
    A = anc.shape[0]
    scores = torch.rand(B, A, nc) * 0.5
    wh = torch.rand(B, A, 2) * 60 + 4
    pd = torch.cat([anc - wh / 2, anc + wh / 2], -1)
    c = torch.rand(B, G, 2) * imgsz
    s = torch.rand(B, G, 1) * 120 + 3
    gt = torch.cat([c - s / 2, c + s / 2], -1).clamp(0, imgsz)
    labels = torch.randint(0, nc, (B, G, 1)).float()
    mask = torch.ones(B, G, 1)
    return strides, nc, (scores, pd, anc, labels, gt, mask)


def test_dynamic_k_every_gt_positive_and_bounded():
    strides, nc, args = _random_batch()
    asg = LADAPlusAssigner(strides, nc, select="dynamic_k")
    _, _, _, fg, idx = asg(*args)
    B, G = args[4].shape[:2]
    for b in range(B):
        n = torch.bincount(idx[b][fg[b]], minlength=G)
        assert (n >= 1).all() and (n <= asg.c3k).all()


def test_dynamic_k_uses_iou_sum():
    """With perfect predictions (IoU 1) k = min(dk_topq, |C3|); with no overlap k = 1."""
    strides, nc, (scores, pd, anc, labels, gt, mask) = _random_batch(G=1, B=1)
    gt[0, 0] = torch.tensor([100., 100., 220., 220.])
    good = gt[0, 0].expand_as(pd[0]).clone().unsqueeze(0)
    far = torch.tensor([0., 0., 2., 2.]).expand_as(pd[0]).clone().unsqueeze(0)
    asg = LADAAssigner(strides, nc, select="dynamic_k", dk_topq=5)
    assert int(asg(scores, good, anc, labels, gt, mask)[3].sum()) == 5
    assert int(asg(scores, far, anc, labels, gt, mask)[3].sum()) == 1


def test_target_floor_gives_every_gt_box_weight():
    strides, nc, (scores, pd, anc, labels, gt, mask) = _random_batch(seed=1)
    far = torch.tensor([0., 0., 2., 2.]).expand_as(pd).clone()  # no overlap: align targets are all 0
    plain = LADAPlusAssigner(strides, nc)(scores, far, anc, labels, gt, mask)
    floor = LADAPlusAssigner(strides, nc, target_floor=0.1)(scores, far, anc, labels, gt, mask)
    assert plain[2].sum() == 0
    w = floor[2].sum(-1)
    assert torch.allclose(w[floor[3]], torch.full_like(w[floor[3]], 0.1))
    good = LADAPlusAssigner(strides, nc)(*_random_batch(seed=1)[2])
    same = LADAPlusAssigner(strides, nc, target_floor=1e-6)(*_random_batch(seed=1)[2])
    assert torch.equal(good[3], same[3])


def test_varifocal_class_loss_backward():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    from modules.ultralytics_trainer import VarifocalBCE, apply_assigner

    model = YOLO("yolo11n.yaml").model
    model.args = get_cfg()
    apply_assigner(model, "lada+", verbose=False, cls_loss="vfl")
    assert isinstance(model.criterion.bce, VarifocalBCE)
    model.train()
    batch = {"img": torch.rand(2, 3, 320, 320), "batch_idx": torch.tensor([0., 1.]),
             "cls": torch.tensor([[1.], [2.]]), "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.4], [0.3, 0.3, 0.1, 0.1]])}
    loss, _ = model.loss(batch)
    loss.sum().backward()
    assert torch.isfinite(loss).all()


def _yolo_batch():
    return {"img": torch.rand(2, 3, 320, 320), "batch_idx": torch.tensor([0., 1.]),
            "cls": torch.tensor([[1.], [2.]]), "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.4], [0.3, 0.3, 0.1, 0.1]])}


def test_quality_focal_loss():
    from modules.ultralytics_trainer import QualityFocalBCE

    logits = torch.tensor([0.0, 2.0, -3.0])
    target = torch.sigmoid(logits)
    assert torch.allclose(QualityFocalBCE()(logits, target), torch.zeros(3), atol=1e-6)  # calibrated: no loss
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    t = torch.tensor([1.0, 0.0, 0.5])
    assert torch.allclose(QualityFocalBCE(beta=0)(logits, t), bce(logits, t))


def _loss_items(items):
    """Loss items as a dict: newer Ultralytics returns a dict, 8.4.0 a tensor of box, cls and dfl loss."""
    return items if isinstance(items, dict) else dict(zip(("box_loss", "cls_loss", "dfl_loss"), items))


def test_box_floor_changes_box_weights_only():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    from modules.ultralytics_trainer import FlooredBboxLoss, apply_assigner

    losses = []
    for floor in (0.0, 1.0):
        torch.manual_seed(0)
        model = YOLO("yolo11n.yaml").model
        model.args = get_cfg()
        apply_assigner(model, "lada+", verbose=False, box_floor=floor, cls_loss="qfl")
        assert isinstance(model.criterion.bbox_loss, FlooredBboxLoss) == (floor > 0)
        model.train()
        torch.manual_seed(0)
        loss, items = model.loss(_yolo_batch())
        loss.sum().backward()
        losses.append(_loss_items(items))
    plain, floored = losses
    assert all(torch.isfinite(v) for v in floored.values())
    assert plain["cls_loss"] == floored["cls_loss"]  # class loss unchanged
    assert floored["box_loss"] > plain["box_loss"]  # every positive's box weight raised to 1


def test_prior_weight():
    strides, nc, (scores, pd, anc, labels, gt, mask) = _random_batch(seed=2)
    far = torch.tensor([0., 0., 2., 2.]).expand_as(pd).clone()  # no overlap: align targets are all 0
    plain = LADAPlusAssigner(strides, nc)(scores, far, anc, labels, gt, mask)
    warm = LADAPlusAssigner(strides, nc, prior_weight=1.0)(scores, far, anc, labels, gt, mask)
    assert plain[2].sum() == 0 and warm[2].sum() > 0
    w = warm[2].sum(-1)[warm[3]]
    assert (w > 0).all() and (w <= 1).all()
    off = LADAPlusAssigner(strides, nc, prior_weight=0.0)(*_random_batch(seed=2)[2])
    ref = LADAPlusAssigner(strides, nc)(*_random_batch(seed=2)[2])
    assert all(torch.equal(x, y) for x, y in zip(off, ref))


def test_prior_epochs_fade():
    from modules.ultralytics_trainer import LADADetectionTrainer

    t = LADADetectionTrainer.__new__(LADADetectionTrainer)
    t.prior_epochs = 4
    weights = []
    for t.epoch in range(6):
        weights.append(t._prior_weight())
    assert weights == [1.0, 0.75, 0.5, 0.25, 0.0, 0.0]


def test_soft_class_cost():
    strides, nc, args = _random_batch(seed=3, G=8)
    asg = LADAPlusAssigner(strides, nc, cls_cost="soft")
    _, _, scores, fg, idx = asg(*args)
    B, G = args[4].shape[:2]
    for b in range(B):
        assert (torch.bincount(idx[b][fg[b]], minlength=G) >= 1).all()  # LADA+ still keeps every gt
    assert "cls_cost=soft" in asg.extra_repr()
    with pytest.raises(AssertionError):
        LADAPlusAssigner(strides, nc, cls_cost="other")


def test_dynamic_k_min():
    """With no overlap k = 1, or dk_min."""
    strides, nc, (scores, pd, anc, labels, gt, mask) = _random_batch(G=1, B=1)
    gt[0, 0] = torch.tensor([100., 100., 220., 220.])
    far = torch.tensor([0., 0., 2., 2.]).expand_as(pd[0]).clone().unsqueeze(0)
    asg = LADAAssigner(strides, nc, select="dynamic_k", dk_min=4)
    assert int(asg(scores, far, anc, labels, gt, mask)[3].sum()) == 4
    assert "dk_min=4" in asg.extra_repr()


def test_dfl_bins():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.loss import BboxLoss, DFLoss

    from modules.ultralytics_trainer import BinnedBboxLoss, BinnedDFLoss, apply_assigner, dfl_bins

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


def test_repeated_stride_levels():
    anc, _ = make_anchors([torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4)], torch.tensor([16.0, 16.0]), 0.5)
    anc = anc * 16
    bounds, stride_a = LADAPlusAssigner([16, 16], nc=2)._levels(anc)
    assert bounds == [(0, 16, 16.0), (16, 32, 16.0)] and stride_a.shape == (32,)


@pytest.mark.parametrize("fuse_p5", [False, True])
def test_single_level_model(tmp_path, fuse_p5):
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    from modules.single_level import single_level_model
    from modules.ultralytics_trainer import BinnedBboxLoss, LADADetectionTrainer, apply_assigner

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
    trainer = LADADetectionTrainer.__new__(LADADetectionTrainer)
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

    from modules.single_level import single_level_model

    with pytest.raises(ValueError):
        single_level_model(YOLO("yolov8n.yaml"), out=tmp_path / "x.pt", verbose=False)
