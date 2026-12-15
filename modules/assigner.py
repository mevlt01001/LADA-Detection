import torch
from ultralytics.utils.metrics import bbox_iou


class LADAAssigner(torch.nn.Module):
    """
    Lightweight Anchor Dynamic Assignment (LADA, https://doi.org/10.3390/s23146306) as described in the paper, for
    Ultralytics detection models. Drop-in replacement of `ultralytics.utils.tal.TaskAlignedAssigner`, batched over
    images and gt boxes.

    For every gt box:
        0. Preliminary matching (Sec. 3.4, as in PAA/ATSS): each anchor gets a square box of side
           `anchor_scale * stride` and belongs to the gt, of all gts in the image, whose box has the largest IoU
           with it. Pairs with IoU < `iou_thr` are dropped. As in PAA's max IoU matching, a gt also keeps its
           highest IoU candidates (low quality matches), so small gts are not dropped entirely.
        1. C1, EPCP (Eq. 1-2): anchors inside the gt box and inside a center region with the gt's aspect ratio whose
           short side is 2 * r * stride.
        2. CLA (Eq. 3-7): focal class loss + λ1 * GIoU loss + λ2 * deviation loss of the current predictions.
        3. C2: `c2k` lowest CLA anchors per pyramid level. C3: `c3k` lowest CLA anchors of C2.
        4. DLT: C3 anchors with CLA below the C3 mean are positives, with class target 1. The lowest CLA one is
           always kept (when all C3 CLAs are equal, e.g. a single candidate, none would be below the mean).

    `LADAPlusAssigner` (LADA+) changes four of these steps; its options (`soft_target`, `min_size`, `match`,
    `keep_all_gts`) are available here too.

    Args:
        strides (list[float]): model strides, e.g. [8, 16, 32]
        nc (int): number of classes
        c2k (int): k, candidates kept per level
        c3k (int): m, candidates kept over all levels
        soft_target (bool | str): False: class target 1 (paper), True: IoU(pred, gt), "align": TAL's normalized
            alignment metric (s^0.5 * u^6 scaled so a gt's best positive gets its best CIoU)
        r (float): EPCP radius in strides
        anchor_scale (float): side of the preliminary anchor box in strides
        iou_thr (float): preliminary matching IoU threshold
        reg_weight (float): λ1, weight of the GIoU loss in CLA
        dev_weight (float): λ2, weight of the deviation loss in CLA
        min_size (float): if > 0, gt sides are enlarged to at least max(stride, min_size) pixels for the C1 inside
            test (paper: 0, no enlargement)
        match (str): "iou": an anchor belongs to the gt whose box has the largest IoU with its anchor box (paper),
            "cla": every gt keeps its candidates, an anchor positive for several gts goes to the lowest CLA one
        keep_all_gts (bool): no gt is left without positives: a gt that loses all candidates in step 0 keeps them
            and on shared anchors every gt keeps at least one (paper: False)
        dlt_std (float): DLT threshold is mean + dlt_std * std of the C3 CLA (paper: 0)
        select (str): how the positives are picked from C3: "dlt" (paper) or "dynamic_k": the `dk_topq` highest
            IoU(pred, gt) of C3 are summed and floored to k >= 1 (SimOTA), and the k lowest CLA anchors are kept
        dk_topq (int): number of IoUs summed for "dynamic_k"
        dk_min (int): smallest k of "dynamic_k" (early in training the IoUs of small objects sum to ~1)
        prior_weight (float): w > 0 replaces the IoUs of the predicted boxes in the CLA box term and in the class
            target by max(IoU, w * prior IoU), the IoU of a box of the gt's size centred on the anchor. Set by
            `LADADetectionTrainer.prior_epochs` to fade from 1 to 0 at the start of training, when predicted boxes
            are still poor (a warm-up like TOOD's and PP-YOLOE's static assigner epochs)
        cls_cost (str): class term of CLA. "focal" (paper): focal loss with target 1 for the gt class and 0 for the
            others. "soft" (RTMDet): BCE with the IoU as the gt class target, scaled by |target - p|^2, so anchors
            whose score already matches their IoU cost less
        target_floor (float): soft targets only; an object whose best positive's class target is below this value
            gets its positives' targets raised to it, so its box loss weight is not zero (default 0: off)
        level_sizes (list[float] | None): object size bounds in pixels, one fewer than the levels: level k only takes
            gts whose longer side is in [level_sizes[k - 1], level_sizes[k]). For heads whose levels share a stride,
            e.g. three branches on the stride 16 features. Default None: every level takes every gt.
    """

    def __init__(self, strides, nc: int, c2k: int = 9, c3k: int = 20, soft_target: bool | str = False,
                 r: float = 2.5, anchor_scale: float = 8.0, iou_thr: float = 0.1, reg_weight: float = 1.5,
                 dev_weight: float = 1.0, min_size: float = 0.0, match: str = "iou", keep_all_gts: bool = False,
                 dlt_std: float = 0.0, select: str = "dlt", dk_topq: int = 10, dk_min: int = 1,
                 target_floor: float = 0.0, prior_weight: float = 0.0, cls_cost: str = "focal",
                 focal_alpha: float = 0.25, focal_gamma: float = 2.0, level_sizes=None, eps: float = 1e-9):
        super().__init__()
        self.strides = [float(s) for s in strides]
        if level_sizes is not None and len(level_sizes) != len(self.strides) - 1:
            raise ValueError(f"level_sizes needs {len(self.strides) - 1} bounds for strides {self.strides}")
        self.level_sizes = [float(x) for x in level_sizes] if level_sizes is not None else None
        self.nc = nc
        self.c2k = c2k
        self.c3k = c3k
        self.soft_target = soft_target
        self.r = r
        self.anchor_scale = anchor_scale
        self.iou_thr = iou_thr
        self.min_size = min_size
        self.keep_all_gts = keep_all_gts
        self.dlt_std = dlt_std
        assert select in {"dlt", "dynamic_k"}, select
        self.select = select
        self.dk_topq = dk_topq
        self.dk_min = dk_min
        self.target_floor = target_floor
        self.prior_weight = prior_weight
        self.cls_cost = cls_cost
        assert cls_cost in {"focal", "soft"}, cls_cost
        assert soft_target in {True, False, "iou", "align"}, soft_target
        assert match in {"iou", "cla"}, match
        self.match = match
        self.reg_weight = reg_weight
        self.dev_weight = dev_weight
        self.alpha = focal_alpha
        self.gamma = focal_gamma
        self.eps = eps
        self.max_pairs = 1 << 25  # images are assigned in chunks above this many (image, gt, anchor) pairs
        self._level_cache = {}

    def extra_repr(self):
        return (f"c2k={self.c2k}, c3k={self.c3k}, soft_target={self.soft_target}, r={self.r}, "
                f"anchor_scale={self.anchor_scale}, iou_thr={self.iou_thr}, min_size={self.min_size}, "
                f"match={self.match}, keep_all_gts={self.keep_all_gts}, dlt_std={self.dlt_std}"
                + (f", level_sizes={self.level_sizes}" if self.level_sizes else "")
                + (f", select={self.select}" if self.select != "dlt" else "")
                + (f", dk_min={self.dk_min}" if self.select == "dynamic_k" and self.dk_min != 1 else "")
                + (f", target_floor={self.target_floor}" if self.target_floor else "")
                + (f", cls_cost={self.cls_cost}" if self.cls_cost != "focal" else "")
                + (f", reg_weight={self.reg_weight}" if self.reg_weight != 1.5 else "")
                + (f", dev_weight={self.dev_weight}" if self.dev_weight != 1.0 else ""))

    def _levels(self, anc_points: torch.Tensor):
        """Per-level (start, end) anchor index and per-anchor stride. Anchors are ordered level by level."""
        key = (anc_points.shape[0], anc_points.device)
        if key in self._level_cache:
            return self._level_cache[key]
        starts = []
        for i, s in enumerate(self.strides):  # a level starts at its first point (s / 2, s / 2)
            hit = (((anc_points - s / 2).abs() < 1e-3).all(1)).nonzero().flatten()
            same = [starts[j] for j in range(i) if self.strides[j] == s]  # a repeated stride: the next such level
            hit = hit[hit > max(same)] if same else hit
            if hit.numel() == 0:
                raise RuntimeError(f"Could not locate stride {s} anchors, check strides={self.strides}")
            starts.append(int(hit[0]))
        order = sorted(range(len(starts)), key=lambda i: starts[i])
        bounds = []
        for n, i in enumerate(order):
            end = starts[order[n + 1]] if n + 1 < len(order) else anc_points.shape[0]
            bounds.append((starts[i], end, self.strides[i]))
        stride_a = torch.cat([anc_points.new_full((e - s,), st) for s, e, st in bounds])
        self._level_cache[key] = (bounds, stride_a)
        return bounds, stride_a

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **kwargs):
        """
        Args:
            pd_scores (B, A, nc): sigmoid class scores
            pd_bboxes (B, A, 4): predicted xyxy (pixels)
            anc_points (A, 2): anchor centers (pixels)
            gt_labels (B, G, 1), gt_bboxes (B, G, 4) xyxy (pixels), mask_gt (B, G, 1)

        Returns:
            target_labels (B, A), target_bboxes (B, A, 4), target_scores (B, A, nc), fg_mask (B, A) bool,
            target_gt_idx (B, A)
        """
        B, A = pd_scores.shape[:2]
        G = gt_bboxes.shape[1]
        if G == 0:
            device = pd_scores.device
            return (torch.full((B, A), self.nc, dtype=torch.long, device=device),
                    torch.zeros((B, A, 4), device=device),
                    torch.zeros((B, A, self.nc), device=device),
                    torch.zeros((B, A), dtype=torch.bool, device=device),
                    torch.zeros((B, A), dtype=torch.long, device=device))
        step = max(1, self.max_pairs // (G * A))
        if B <= step:
            return self._assign(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)[:5]
        outs = [self._assign(pd_scores[i:i + step], pd_bboxes[i:i + step], anc_points, gt_labels[i:i + step],
                             gt_bboxes[i:i + step], mask_gt[i:i + step])[:5] for i in range(0, B, step)]
        return tuple(torch.cat(x) for x in zip(*outs))

    @torch.no_grad()
    def stages(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        """Boolean (B, G, A) masks of every stage: {"c1", "c2", "c3", "final"} and the CLA cost (inf outside C1)."""
        B, A = pd_scores.shape[:2]
        G = gt_bboxes.shape[1]
        b, g, a, cla, masks = self._assign(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)[5]
        out = {}
        for k, m in masks.items():
            out[k] = torch.zeros((B, G, A), dtype=torch.bool, device=pd_scores.device)
            out[k][b[m], g[m], a[m]] = True
        out["cost"] = torch.full((B, G, A), float("inf"), device=pd_scores.device)
        out["cost"][b, g, a] = cla
        return out

    @staticmethod
    def _rank(group: torch.Tensor, value: torch.Tensor):
        """Rank (0 = lowest value) of every element inside its group."""
        if group.numel() == 0:
            return group.clone()
        order = value.argsort()
        order = order[group[order].argsort(stable=True)]
        g = group[order]
        n = torch.arange(len(g), device=g.device)
        start = torch.where(torch.cat([g.new_ones(1, dtype=torch.bool), g[1:] != g[:-1]]), n, torch.zeros_like(n))
        rank = torch.empty_like(n)
        rank[order] = n - start.cummax(0).values
        return rank

    def _owner(self, ib, ia, anc_points, stride_a, gt_bboxes, valid):
        """Index of the valid gt whose box has the largest IoU with the anchor box of anchors (ib, ia); ties go to the
        first gt."""
        area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
        step = max(1, self.max_pairs // (8 * gt_bboxes.shape[1]))
        owner = []
        for i in range(0, len(ib), step):  # [U,G] IoUs, in chunks of anchors
            b, a = ib[i:i + step], ia[i:i + step]
            half = (self.anchor_scale * stride_a[a] / 2).unsqueeze(-1)
            box = torch.cat([anc_points[a] - half, anc_points[a] + half], -1).unsqueeze(1)    # [U,1,4]
            gt = gt_bboxes[b]                                                                 # [U,G,4]
            wh = (torch.minimum(box[..., 2:], gt[..., 2:]) - torch.maximum(box[..., :2], gt[..., :2])).clamp(min=0)
            inter = wh[..., 0] * wh[..., 1]
            iou = inter / (area(box) + area(gt) - inter + self.eps)
            owner.append(iou.masked_fill(~valid[b], -1).argmax(1))
        return torch.cat(owner)

    @staticmethod
    def _lowest(akey, gkey, cost, n_anchor: int, n_gt: int):
        """Mask of the lowest cost pair of every anchor (ties go to the first pair)."""
        dev = cost.device
        best = torch.full((n_anchor,), float("inf"), dtype=cost.dtype, device=dev).scatter_reduce(0, akey, cost, "amin")
        win = cost <= best[akey]
        n = torch.arange(len(cost), device=dev)
        first = torch.full((n_anchor,), len(cost), dtype=torch.long, device=dev)
        first = first.scatter_reduce(0, akey[win], n[win], "amin")
        return win & (n == first[akey])

    @staticmethod
    def _resolve(akey, gkey, cost, n_anchor: int, n_gt: int, rounds: int = 4):
        """
        Pick one gt per anchor among the positive pairs (akey, gkey, cost) so that no gt is left without positives:
        every gt first gets a protected pair, its lowest cost pair on an anchor no other protected pair holds (on a
        shared anchor the gt with fewer pairs, i.e. fewer alternatives, then the lower cost wins). The remaining
        anchors go to the lowest cost gt. Returns the bool mask of the winning pairs.
        """
        dev, inf = cost.device, float("inf")
        cost = cost.double()
        rng = cost.max() - cost.min() + 1
        n_pairs = torch.zeros(n_gt, dtype=cost.dtype, device=dev).index_add_(0, gkey, torch.ones_like(cost))
        prot_key = n_pairs[gkey] * rng + cost
        free_key = (n_pairs.max() + 1) * rng + cost
        low = torch.full((n_gt,), inf, dtype=cost.dtype, device=dev).scatter_reduce(0, gkey, cost, "amin")
        prot = cost <= low[gkey]
        for i in range(rounds + 1):
            c = torch.where(prot, prot_key, free_key)
            best = torch.full((n_anchor,), inf, dtype=cost.dtype, device=dev).scatter_reduce(0, akey, c, "amin")
            win = c <= best[akey]
            n_win = torch.zeros(n_gt, device=dev).index_add_(0, gkey, win.float())
            lost = n_win[gkey] == 0  # pairs of gts left without positives
            if i == rounds or not lost.any():
                break
            held = torch.zeros(n_anchor, dtype=torch.bool, device=dev)
            held[akey[win & prot]] = True
            cand = lost & ~held[akey]
            if not cand.any():
                break
            low = torch.full((n_gt,), inf, dtype=cost.dtype, device=dev)
            low = low.scatter_reduce(0, gkey[cand], cost[cand], "amin")
            prot |= cand & (cost <= low[gkey])
        return win

    def _assign(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        B, A, _ = pd_scores.shape
        G = gt_bboxes.shape[1]
        device, eps = pd_scores.device, self.eps
        pd_scores, pd_bboxes = pd_scores.float(), pd_bboxes.float()
        gt_bboxes, anc_points = gt_bboxes.float(), anc_points.float()
        valid = mask_gt.view(B, G).bool()
        labels = gt_labels.view(B, G).long().clamp(0, self.nc - 1)
        bounds, stride_a = self._levels(anc_points)
        ax, ay = anc_points[:, 0], anc_points[:, 1]

        # C1: inside the gt (sides enlarged to min_size, if set) and inside the EPCP center region, level by level
        x1, y1, x2, y2 = gt_bboxes.unbind(-1)                                     # [B,G]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = (x2 - x1).clamp(min=eps), (y2 - y1).clamp(min=eps)
        short = torch.minimum(w, h)
        pairs = []
        for li, (s, e, st) in enumerate(bounds):
            m = max(st, self.min_size) if self.min_size > 0 else 0.0
            hx = torch.minimum(w.clamp(min=m) / 2, self.r * st * w / short).unsqueeze(-1)  # [B,G,1]
            hy = torch.minimum(h.clamp(min=m) / 2, self.r * st * h / short).unsqueeze(-1)
            inside = ((ax[s:e] - cx.unsqueeze(-1)).abs() < hx) & ((ay[s:e] - cy.unsqueeze(-1)).abs() < hy)
            inside &= valid.unsqueeze(-1)
            if self.level_sizes:  # this level only takes gts of its size range
                big = torch.maximum(w, h)
                lo = self.level_sizes[li - 1] if li > 0 else 0.0
                hi = self.level_sizes[li] if li < len(self.level_sizes) else float("inf")
                inside &= ((big >= lo) & (big < hi)).unsqueeze(-1)
            bl, gl, al = inside.nonzero(as_tuple=True)
            pairs.append((bl, gl, al + s))
        b, g, a = (torch.cat(x) for x in zip(*pairs))                             # candidate pairs [N]

        # Preliminary matching: anchor box of anchor_scale * stride, IoU >= iou_thr
        half = (self.anchor_scale * stride_a[a] / 2).unsqueeze(-1)
        anc_box = torch.cat([anc_points[a] - half, anc_points[a] + half], -1)
        iou = bbox_iou(anc_box, gt_bboxes[b, g], xywh=False).view(-1)
        keep = iou >= self.iou_thr
        gkey = b * G + g
        if self.match == "iou":  # the anchor belongs to the gt, of all gts in the image, with the largest IoU
            key, inv = (b * A + a).unique(return_inverse=True)
            keep &= g == self._owner(key // A, key % A, anc_points, stride_a, gt_bboxes, valid)[inv]
            best = torch.zeros(B * G, device=device).scatter_reduce(0, gkey, iou, "amax")
            keep |= iou >= best[gkey]                                                 # low quality matches
        if self.keep_all_gts:  # a gt that loses all its candidates here keeps them
            n_keep = torch.zeros(B * G, device=device).index_add_(0, gkey, keep.float())
            keep |= n_keep[gkey] == 0
        b, g, a, gkey = b[keep], g[keep], a[keep], gkey[keep]

        # CLA of the C1 pairs
        p = pd_scores.clamp(eps, 1 - eps)
        c = labels[b, g]
        pc = p[b, a, c]
        p_c = pc
        giou = bbox_iou(pd_bboxes[b, a], gt_bboxes[b, g], xywh=False, GIoU=True).view(-1)
        if self.cls_cost == "soft":  # RTMDet: BCE(p, onehot * IoU) * |onehot * IoU - p|^2 over the classes
            neg = -p.pow(2) * (1 - p).log()
            t = bbox_iou(pd_bboxes[b, a], gt_bboxes[b, g], xywh=False).view(-1).clamp(0, 1)
            pos = -(t * pc.log() + (1 - t) * (1 - pc).log()) * (t - pc).pow(2)
        else:  # focal loss, target 1 for the gt class
            neg = -(1 - self.alpha) * p.pow(self.gamma) * (1 - p).log()             # [B,A,nc]
            pos = -self.alpha * (1 - pc).pow(self.gamma) * pc.log()
        l_cls = neg.sum(-1)[b, a] - neg[b, a, c] + pos
        del p, neg
        prior = None
        if self.prior_weight > 0:  # IoU of a gt sized box centred on the anchor
            ox, oy = (ax[a] - cx[b, g]).abs(), (ay[a] - cy[b, g]).abs()
            wb, hb = w[b, g], h[b, g]
            inter = (wb - ox).clamp(min=0) * (hb - oy).clamp(min=0)
            prior = self.prior_weight * inter / (2 * wb * hb - inter + eps)
            giou = torch.maximum(giou, prior)
        dev = 2 * (ax[a] - cx[b, g]).abs() / w[b, g] + 2 * (ay[a] - cy[b, g]).abs() / h[b, g]
        cla = l_cls + self.reg_weight * (1 - giou) + self.dev_weight * (dev - 1).clamp(min=0)
        c1 = torch.ones_like(cla, dtype=torch.bool)

        # C2: lowest CLA per level
        level = torch.bucketize(a, torch.tensor([e for _, e, _ in bounds], device=device), right=True)
        c2 = self._rank(gkey * len(bounds) + level, cla) < self.c2k
        # C3: lowest CLA of C2 over all levels
        i2 = c2.nonzero().view(-1)
        c3 = torch.zeros_like(c2)
        c3[i2] = self._rank(gkey[i2], cla[i2]) < self.c3k
        # DLT: below the mean CLA of C3, the best one always kept
        i3 = c3.nonzero().view(-1)
        k3, v3 = gkey[i3], cla[i3]
        n3 = torch.zeros(B * G, device=device).index_add_(0, k3, torch.ones_like(v3))
        mean = torch.zeros(B * G, device=device).index_add_(0, k3, v3) / n3.clamp(min=1)
        thr = mean
        if self.dlt_std:
            var = torch.zeros(B * G, device=device).index_add_(0, k3, (v3 - mean[k3]) ** 2) / n3.clamp(min=1)
            thr = mean + self.dlt_std * var.sqrt()
        low = torch.full((B * G,), float("inf"), device=device).scatter_reduce(0, k3, v3, "amin")
        final = torch.zeros_like(c3)
        if self.select == "dynamic_k":  # SimOTA: k = floor(sum of the top-q IoUs), the k lowest CLA anchors of C3
            iou3 = bbox_iou(pd_bboxes[b[i3], a[i3]], gt_bboxes[b[i3], g[i3]], xywh=False).view(-1).clamp(min=0)
            top = self._rank(k3, -iou3) < self.dk_topq
            k_dyn = torch.zeros(B * G, device=device).index_add_(0, k3[top], iou3[top]).floor().clamp(min=self.dk_min)
            final[i3] = self._rank(k3, v3) < k_dyn[k3]
        else:
            final[i3] = (v3 < thr[k3]) | (v3 <= low[k3])

        # an anchor positive for several gts goes to the lowest CLA one; with keep_all_gts every gt keeps one
        # (otherwise small objects inside large ones, e.g. a helmet on a person, can lose all their positives)
        f = final.nonzero().view(-1)
        if f.numel():
            resolve = self._resolve if self.keep_all_gts else self._lowest
            f = f[resolve(b[f] * A + a[f], gkey[f], cla[f], B * A, B * G)]
        target_gt_idx = torch.zeros(B * A, dtype=torch.long, device=device)
        target_gt_idx[b[f] * A + a[f]] = g[f]
        fg_mask = torch.zeros(B * A, dtype=torch.bool, device=device)
        fg_mask[b[f] * A + a[f]] = True
        target_gt_idx, fg_mask = target_gt_idx.view(B, A), fg_mask.view(B, A)
        target_labels = labels.gather(1, target_gt_idx)
        target_bboxes = gt_bboxes.gather(1, target_gt_idx.unsqueeze(-1).expand(-1, -1, 4))

        scale = fg_mask.float().view(-1)
        if self.soft_target and f.numel():
            if self.soft_target == "align":  # TAL target: s^0.5 * u^6, rescaled per gt so the best one gets its IoU
                u = bbox_iou(pd_bboxes[b[f], a[f]], gt_bboxes[b[f], g[f]], xywh=False, CIoU=True).view(-1).clamp(min=0)
                if prior is not None:
                    u = torch.maximum(u, prior[f])
                q = p_c[f].pow(0.5) * u.pow(6)
                k = gkey[f]
                qmax = torch.zeros(B * G, device=device).scatter_reduce(0, k, q, "amax")
                umax = torch.zeros(B * G, device=device).scatter_reduce(0, k, u, "amax")
                q = q * umax[k] / (qmax[k] + eps)
            else:
                q = bbox_iou(pd_bboxes[b[f], a[f]], gt_bboxes[b[f], g[f]], xywh=False).view(-1).clamp(min=0)
                if prior is not None:
                    q = torch.maximum(q, prior[f])
            if self.target_floor > 0:  # objects whose positives all have a ~0 target would get no box loss weight
                k = gkey[f]
                best = torch.zeros(B * G, device=device).scatter_reduce(0, k, q, "amax")
                q = torch.where(best[k] < self.target_floor, q.clamp(min=self.target_floor), q)
            scale[b[f] * A + a[f]] = q
        scale = scale.view(B, A)
        target_scores = torch.nn.functional.one_hot(target_labels, self.nc).float() * scale.unsqueeze(-1)
        target_labels = torch.where(fg_mask, target_labels, torch.full_like(target_labels, self.nc))
        pairs = (b, g, a, cla, {"c1": c1, "c2": c2, "c3": c3, "final": final})
        return target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx, pairs


class LADAPlusAssigner(LADAAssigner):
    """
    LADA+: LADA's candidate selection (EPCP, CLA, C2/C3, DLT) with four changes for Ultralytics YOLO models:

        - `soft_target="align"`: YOLO has no IoU branch, so the class target of a positive is TAL's normalized
          alignment metric, the scale the Ultralytics loss gains are tuned for.
        - `min_size=24`: for the C1 inside test gt sides are enlarged to max(stride, 24) px, so small objects get
          candidates on the fine levels (TAL enlarges small gts too).
        - `match="cla"`: preliminary matching only drops the levels whose anchor boxes do not fit the gt; an anchor
          positive for several gts goes to the lowest CLA one.
        - `keep_all_gts=True`: no gt is left without positives. A small object inside a large one, e.g. a helmet on
          a person, would otherwise lose all of them to the large one. On a shared anchor the gt with fewer
          alternatives wins first, the other anchors go to the lowest CLA gt.

    Other arguments as in `LADAAssigner`.
    """

    def __init__(self, strides, nc: int, soft_target: bool | str = "align", min_size: float = 24.0,
                 match: str = "cla", keep_all_gts: bool = True, **kwargs):
        super().__init__(strides, nc, soft_target=soft_target, min_size=min_size, match=match,
                         keep_all_gts=keep_all_gts, **kwargs)
