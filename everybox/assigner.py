import torch
from ultralytics.utils.metrics import bbox_iou


class EveryBoxAssigner(torch.nn.Module):
    """
    EveryBox label assignment for Ultralytics detection models: a drop-in replacement of
    `ultralytics.utils.tal.TaskAlignedAssigner`, batched over images and objects. It decides which grid points
    (anchor points) learn each labeled object. Its cost and candidate selection come from LADA (Han et al., Sensors
    2023, https://doi.org/10.3390/s23146306).

    For every labeled object (gt box):
        1. Candidates: the points inside the box, with its sides enlarged to at least max(stride, min_size), and inside
           a center region with the box's aspect ratio whose short side is 2 * r * stride. A point whose square box of
           side 8 * stride overlaps the object with IoU < 0.1 is dropped, unless the object would have no candidate
           left.
        2. Cost of every candidate, from its current prediction: focal class loss + reg_weight * GIoU loss + distance
           from the center beyond half the box.
        3. The `topk_per_level` cheapest candidates of every grid level, then the `topk` cheapest of those.
        4. Positives: the ones cheaper than the mean cost of step 3, and always the cheapest one.
        5. A point that is positive for several objects goes to one of them, so that every object keeps at least one
           positive: first every object gets its cheapest point that no other object needs more (the object with
           fewer positives wins a shared point), then the remaining points go to their cheapest object. A helmet on a
           person keeps its own points.
        6. Class target of a positive: TAL's alignment metric s^0.5 * u^6, rescaled per object so its best positive
           gets its IoU. Ultralytics weights the box loss of a positive by this target.

    Args:
        strides (list[float]): model strides, e.g. [8, 16, 32]
        nc (int): number of classes
        r (float): radius of the center region, in strides
        min_size (float): smallest box side, in pixels, when picking candidates (0: no enlargement)
        reg_weight (float): weight of the GIoU loss in the cost
        topk_per_level (int): candidates kept per grid level
        topk (int): candidates kept over all levels
    """

    ANCHOR_SCALE = 8.0  # side of a point's square box, in strides (step 1)
    IOU_THR = 0.1       # smallest IoU of that box with the object (step 1)
    DEV_WEIGHT = 1.0    # weight of the distance from the center in the cost (step 2)
    ALPHA, GAMMA = 0.25, 2.0  # focal loss

    def __init__(self, strides, nc: int, r: float = 2.5, min_size: float = 24.0, reg_weight: float = 1.5,
                 topk_per_level: int = 9, topk: int = 20, eps: float = 1e-9):
        super().__init__()
        self.strides = [float(s) for s in strides]
        self.nc = nc
        self.r = r
        self.min_size = min_size
        self.reg_weight = reg_weight
        self.topk_per_level = topk_per_level
        self.topk = topk
        self.eps = eps
        self.max_pairs = 1 << 25  # images are assigned in chunks above this many (image, gt, anchor) pairs
        self._level_cache = {}

    def extra_repr(self):
        return (f"r={self.r}, min_size={self.min_size}, reg_weight={self.reg_weight}, "
                f"topk_per_level={self.topk_per_level}, topk={self.topk}")

    def _levels(self, anc_points: torch.Tensor):
        """Per-level (start, end) anchor index and per-anchor stride. Anchors are ordered level by level."""
        key = (anc_points.shape[0], anc_points.device)
        if key in self._level_cache:
            return self._level_cache[key]
        starts = []
        for s in self.strides:  # a level starts at its first point (s / 2, s / 2)
            hit = (((anc_points - s / 2).abs() < 1e-3).all(1)).nonzero().flatten()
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
        """Boolean (B, G, A) masks of the steps: "candidates" (1), "per_level" and "overall" (3), "positives" (5), and
        the cost (inf for points that are not candidates)."""
        B, A = pd_scores.shape[:2]
        G = gt_bboxes.shape[1]
        b, g, a, cost, masks = self._assign(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)[5]
        out = {}
        for k, m in masks.items():
            out[k] = torch.zeros((B, G, A), dtype=torch.bool, device=pd_scores.device)
            out[k][b[m], g[m], a[m]] = True
        out["cost"] = torch.full((B, G, A), float("inf"), device=pd_scores.device)
        out["cost"][b, g, a] = cost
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

        # 1. candidates: inside the (enlarged) box and its center region, level by level
        x1, y1, x2, y2 = gt_bboxes.unbind(-1)                                     # [B,G]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = (x2 - x1).clamp(min=eps), (y2 - y1).clamp(min=eps)
        short = torch.minimum(w, h)
        pairs = []
        for s, e, st in bounds:
            m = max(st, self.min_size) if self.min_size > 0 else 0.0
            hx = torch.minimum(w.clamp(min=m) / 2, self.r * st * w / short).unsqueeze(-1)  # [B,G,1]
            hy = torch.minimum(h.clamp(min=m) / 2, self.r * st * h / short).unsqueeze(-1)
            inside = ((ax[s:e] - cx.unsqueeze(-1)).abs() < hx) & ((ay[s:e] - cy.unsqueeze(-1)).abs() < hy)
            inside &= valid.unsqueeze(-1)
            bl, gl, al = inside.nonzero(as_tuple=True)
            pairs.append((bl, gl, al + s))
        b, g, a = (torch.cat(x) for x in zip(*pairs))                             # candidate pairs [N]
        half = (self.ANCHOR_SCALE * stride_a[a] / 2).unsqueeze(-1)
        anc_box = torch.cat([anc_points[a] - half, anc_points[a] + half], -1)
        keep = bbox_iou(anc_box, gt_bboxes[b, g], xywh=False).view(-1) >= self.IOU_THR
        gkey = b * G + g
        n_keep = torch.zeros(B * G, device=device).index_add_(0, gkey, keep.float())
        keep |= n_keep[gkey] == 0                                                 # never drop all of an object's
        b, g, a, gkey = b[keep], g[keep], a[keep], gkey[keep]

        # 2. cost of the candidates
        p = pd_scores.clamp(eps, 1 - eps)
        c = labels[b, g]
        pc = p[b, a, c]
        neg = -(1 - self.ALPHA) * p.pow(self.GAMMA) * (1 - p).log()              # [B,A,nc]
        pos = -self.ALPHA * (1 - pc).pow(self.GAMMA) * pc.log()
        l_cls = neg.sum(-1)[b, a] - neg[b, a, c] + pos
        del p, neg
        giou = bbox_iou(pd_bboxes[b, a], gt_bboxes[b, g], xywh=False, GIoU=True).view(-1)
        dev = 2 * (ax[a] - cx[b, g]).abs() / w[b, g] + 2 * (ay[a] - cy[b, g]).abs() / h[b, g]
        cost = l_cls + self.reg_weight * (1 - giou) + self.DEV_WEIGHT * (dev - 1).clamp(min=0)
        candidates = torch.ones_like(cost, dtype=torch.bool)

        # 3. cheapest per level, then cheapest overall
        level = torch.bucketize(a, torch.tensor([e for _, e, _ in bounds], device=device), right=True)
        per_level = self._rank(gkey * len(bounds) + level, cost) < self.topk_per_level
        i2 = per_level.nonzero().view(-1)
        overall = torch.zeros_like(per_level)
        overall[i2] = self._rank(gkey[i2], cost[i2]) < self.topk

        # 4. below the mean cost of step 3, the cheapest one always
        i3 = overall.nonzero().view(-1)
        k3, v3 = gkey[i3], cost[i3]
        n3 = torch.zeros(B * G, device=device).index_add_(0, k3, torch.ones_like(v3))
        mean = torch.zeros(B * G, device=device).index_add_(0, k3, v3) / n3.clamp(min=1)
        low = torch.full((B * G,), float("inf"), device=device).scatter_reduce(0, k3, v3, "amin")
        positives = torch.zeros_like(overall)
        positives[i3] = (v3 < mean[k3]) | (v3 <= low[k3])

        # 5. one object per point, at least one point per object
        f = positives.nonzero().view(-1)
        if f.numel():
            f = f[self._resolve(b[f] * A + a[f], gkey[f], cost[f], B * A, B * G)]
        target_gt_idx = torch.zeros(B * A, dtype=torch.long, device=device)
        target_gt_idx[b[f] * A + a[f]] = g[f]
        fg_mask = torch.zeros(B * A, dtype=torch.bool, device=device)
        fg_mask[b[f] * A + a[f]] = True
        target_gt_idx, fg_mask = target_gt_idx.view(B, A), fg_mask.view(B, A)
        target_labels = labels.gather(1, target_gt_idx)
        target_bboxes = gt_bboxes.gather(1, target_gt_idx.unsqueeze(-1).expand(-1, -1, 4))

        # 6. class target: TAL's s^0.5 * u^6, rescaled per object so its best positive gets its IoU
        scale = fg_mask.float().view(-1)
        if f.numel():
            u = bbox_iou(pd_bboxes[b[f], a[f]], gt_bboxes[b[f], g[f]], xywh=False, CIoU=True).view(-1).clamp(min=0)
            q = pc[f].pow(0.5) * u.pow(6)
            k = gkey[f]
            qmax = torch.zeros(B * G, device=device).scatter_reduce(0, k, q, "amax")
            umax = torch.zeros(B * G, device=device).scatter_reduce(0, k, u, "amax")
            scale[b[f] * A + a[f]] = q * umax[k] / (qmax[k] + eps)
        scale = scale.view(B, A)
        target_scores = torch.nn.functional.one_hot(target_labels, self.nc).float() * scale.unsqueeze(-1)
        target_labels = torch.where(fg_mask, target_labels, torch.full_like(target_labels, self.nc))
        masks = {"candidates": candidates, "per_level": per_level, "overall": overall, "positives": positives}
        return target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx, (b, g, a, cost, masks)
