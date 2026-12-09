import torch
from ultralytics.utils.metrics import bbox_iou


class LADAAssigner(torch.nn.Module):
    """
    Lightweight Anchor Dynamic Assignment (LADA, https://doi.org/10.3390/s23146306) for Ultralytics detection models.
    Drop-in replacement of `ultralytics.utils.tal.TaskAlignedAssigner`, batched over images and gt boxes.

    For every gt box:
        0. Preliminary matching (paper Sec. 3.4, as in PAA/ATSS): each anchor gets a square box of side
           `anchor_scale * stride`. An anchor is matched to the gt with the largest IoU, pairs with IoU < `iou_thr`
           are dropped.
        1. C1, EPCP (Eq. 1-2): anchors inside the gt box and inside a center region with the gt's aspect ratio whose
           short side is 2 * r * stride.
        2. CLA (Eq. 3-7): focal class loss + λ1 * GIoU loss + λ2 * deviation loss of the current predictions.
        3. C2: `c2k` lowest CLA anchors per pyramid level. C3: `c3k` lowest CLA anchors of C2.
        4. DLT: C3 anchors with CLA below the C3 mean are positives.

    Adaptations for YOLO:
        - A gt that loses all candidates in step 0 (objects much smaller than `anchor_scale` strides) keeps its
          unfiltered candidates, and gt sides smaller than a stride are enlarged to one stride for the inside test,
          so every gt has candidates. The best C3 anchor is always a positive.
        - YOLO has no IoU branch, so with `soft_target=True` the class target of a positive is IoU(pred, gt).

    Args:
        strides (list[float]): model strides, e.g. [8, 16, 32]
        nc (int): number of classes
        c2k (int): k, candidates kept per level
        c3k (int): m, candidates kept over all levels
        soft_target (bool): True: class target = IoU(pred, gt), False: 1.0
        r (float): EPCP radius in strides
        anchor_scale (float): side of the preliminary anchor box in strides
        iou_thr (float): preliminary matching IoU threshold
        reg_weight (float): λ1, weight of the GIoU loss in CLA
        dev_weight (float): λ2, weight of the deviation loss in CLA
    """

    def __init__(self, strides, nc: int, c2k: int = 9, c3k: int = 20, soft_target: bool = True, r: float = 2.5,
                 anchor_scale: float = 8.0, iou_thr: float = 0.1, reg_weight: float = 1.5, dev_weight: float = 1.0,
                 focal_alpha: float = 0.25, focal_gamma: float = 2.0, eps: float = 1e-9):
        super().__init__()
        self.strides = [float(s) for s in strides]
        self.nc = nc
        self.c2k = c2k
        self.c3k = c3k
        self.soft_target = soft_target
        self.r = r
        self.anchor_scale = anchor_scale
        self.iou_thr = iou_thr
        self.reg_weight = reg_weight
        self.dev_weight = dev_weight
        self.alpha = focal_alpha
        self.gamma = focal_gamma
        self.eps = eps
        self.max_pairs = 1 << 25  # images are assigned in chunks above this many (image, gt, anchor) pairs
        self._level_cache = {}

    def extra_repr(self):
        return (f"c2k={self.c2k}, c3k={self.c3k}, soft_target={self.soft_target}, r={self.r}, "
                f"anchor_scale={self.anchor_scale}, iou_thr={self.iou_thr}")

    def _levels(self, anc_points: torch.Tensor):
        """Per-level (start, end) anchor index and per-anchor stride. Anchors are ordered level by level."""
        key = (anc_points.shape[0], anc_points.device)
        if key in self._level_cache:
            return self._level_cache[key]
        starts = []
        for s in self.strides:
            hit = (((anc_points - s / 2).abs() < 1e-3).all(1)).nonzero()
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
        return self._assign(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)[5]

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

        # C1: inside the gt (tiny sides enlarged to one stride) and inside the EPCP center region
        x1, y1, x2, y2 = gt_bboxes.unbind(-1)                                     # [B,G]
        cx, cy = ((x1 + x2) / 2).unsqueeze(-1), ((y1 + y2) / 2).unsqueeze(-1)       # [B,G,1]
        w, h = (x2 - x1).clamp(min=eps).unsqueeze(-1), (y2 - y1).clamp(min=eps).unsqueeze(-1)
        short = torch.minimum(w, h)
        dx, dy = (ax - cx).abs(), (ay - cy).abs()                                   # [B,G,A]
        cand = (dx < torch.maximum(w, stride_a) / 2) & (dy < torch.maximum(h, stride_a) / 2)
        cand &= (dx < self.r * stride_a * w / short) & (dy < self.r * stride_a * h / short)
        cand &= valid.unsqueeze(-1)
        del dx, dy
        b, g, a = cand.nonzero(as_tuple=True)                                       # candidate pairs [N]

        # Preliminary matching: anchor box of anchor_scale * stride, max IoU gt owns the anchor, IoU >= iou_thr
        half = (self.anchor_scale * stride_a[a] / 2).unsqueeze(-1)
        anc_box = torch.cat([anc_points[a] - half, anc_points[a] + half], -1)
        iou = bbox_iou(anc_box, gt_bboxes[b, g], xywh=False).view(-1)
        key = b * A + a
        best = torch.full((B * A,), -1.0, device=device).scatter_reduce(0, key, iou, "amax")
        owned = iou >= best[key]
        first = torch.full((B * A,), G, dtype=torch.long, device=device)
        first = first.scatter_reduce(0, key[owned], g[owned], "amin")
        owned &= g == first[key]                                                    # ties go to the first gt
        keep = owned & (iou >= self.iou_thr)
        gkey = b * G + g
        n_keep = torch.zeros(B * G, device=device).index_add_(0, gkey, keep.float())
        n_owned = torch.zeros(B * G, device=device).index_add_(0, gkey, owned.float())
        sel = torch.where(n_keep[gkey] > 0, keep, torch.where(n_owned[gkey] > 0, owned, torch.ones_like(owned)))
        b, g, a = b[sel], g[sel], a[sel]

        # CLA of the C1 pairs
        p = pd_scores.clamp(eps, 1 - eps)
        neg = -(1 - self.alpha) * p.pow(self.gamma) * (1 - p).log()                 # [B,A,nc]
        neg_sum = neg.sum(-1)                                                       # [B,A]
        c = labels[b, g]
        pc = p[b, a, c]
        l_cls = neg_sum[b, a] - neg[b, a, c] - self.alpha * (1 - pc).pow(self.gamma) * pc.log()
        del p, neg
        giou = bbox_iou(pd_bboxes[b, a], gt_bboxes[b, g], xywh=False, GIoU=True).view(-1)
        gw, gh = w.view(B, G)[b, g], h.view(B, G)[b, g]
        dev = 2 * (ax[a] - cx.view(B, G)[b, g]).abs() / gw + 2 * (ay[a] - cy.view(B, G)[b, g]).abs() / gh
        cla = l_cls + self.reg_weight * (1 - giou) + self.dev_weight * (dev - 1).clamp(min=0)

        inf = float("inf")
        cost = torch.full((B, G, A), inf, device=device)
        cost[b, g, a] = cla
        c1 = torch.isfinite(cost)

        # C2: lowest CLA per level
        c2 = torch.zeros_like(c1)
        for s, e, _ in bounds:
            top = cost[..., s:e].topk(min(self.c2k, e - s), dim=-1, largest=False).indices + s
            c2.scatter_(-1, top, True)
        c2 &= c1
        cost2 = torch.where(c2, cost, torch.full_like(cost, inf))

        # C3: lowest CLA over all levels
        top = cost2.topk(min(self.c3k, A), dim=-1, largest=False).indices
        c3 = torch.zeros_like(c1).scatter_(-1, top, True) & c2

        # DLT: below the mean CLA of C3 (the best one always kept)
        cost3 = torch.where(c3, cost, torch.zeros_like(cost))
        mean = cost3.sum(-1, keepdim=True) / c3.sum(-1, keepdim=True).clamp(min=1)
        low = torch.where(c3, cost, torch.full_like(cost, inf)).amin(-1, keepdim=True)
        final = c3 & ((cost < mean) | (cost <= low))                               # [B,G,A]

        # an anchor positive for several gts (only possible for fallback gts) takes the lowest CLA one
        cost_f = torch.where(final, cost, torch.full_like(cost, inf))
        target_gt_idx = cost_f.argmin(1)                                            # [B,A]
        fg_mask = final.any(1)
        target_labels = labels.gather(1, target_gt_idx)
        target_bboxes = gt_bboxes.gather(1, target_gt_idx.unsqueeze(-1).expand(-1, -1, 4))

        scale = fg_mask.float()
        if self.soft_target and fg_mask.any():
            q = bbox_iou(pd_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False).view(-1).clamp(min=0)
            scale[fg_mask] = q
        target_scores = torch.nn.functional.one_hot(target_labels, self.nc).float() * scale.unsqueeze(-1)
        target_labels = torch.where(fg_mask, target_labels, torch.full_like(target_labels, self.nc))
        stages = {"c1": c1, "c2": c2, "c3": c3, "final": final, "cost": cost}
        return target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx, stages
