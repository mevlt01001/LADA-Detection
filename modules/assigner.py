import math
import torch
from ultralytics.utils.metrics import bbox_iou


class LADAAssigner(torch.nn.Module):
    """
    Drop-in replacement of `ultralytics.utils.tal.TaskAlignedAssigner` that uses
    LADA (https://doi.org/10.3390/s23146306) to select positive anchors.
    Everything is batched over [B, G, A] (batch, max gt count, anchors); there are no per-image / per-gt python loops.

    Steps (per image, per gt):
        C1: anchors inside EPCP area (gt box scaled by sqrt(stride/max_stride)) or in the cell holding the gt center
        C2: best `c2k` anchors (lowest CLA) for each stride. An anchor claimed by several gts goes to the lowest CLA one.
        C3: best `c3k` anchors over all strides
        Final: C3 anchors whose CLA is not above the C3 mean (DLT)
    CLA = focal class loss + 1.5 * GIoU loss + deviation loss

    Args:
        strides (list[float]): model strides, e.g. [8, 16, 32]
        nc (int): number of classes
        c2k (int): top-k per stride
        c3k (int): top-k over all strides
        soft_target (bool): True: target score = IoU(pred, gt) (like TAL), False: hard 1.0
    """

    def __init__(self, strides, nc: int, c2k: int = 9, c3k: int = 20, soft_target: bool = True,
                 focal_alpha: float = 0.25, focal_gamma: float = 2.0, eps: float = 1e-9):
        super().__init__()
        self.strides = [float(s) for s in strides]
        self.max_stride = max(self.strides)
        self.nc = nc
        self.c2k = c2k
        self.c3k = c3k
        self.soft_target = soft_target
        self.alpha = focal_alpha
        self.gamma = focal_gamma
        self.eps = eps
        self._level_cache = {}

    def extra_repr(self):
        return f"c2k={self.c2k}, c3k={self.c3k}, soft_target={self.soft_target}"

    def _levels(self, anc_points: torch.Tensor):
        """Returns per-level (start, end) anchor index and per-anchor stride. Anchors are ordered level by level."""
        key = (anc_points.shape[0], anc_points.device)
        if key in self._level_cache:
            return self._level_cache[key]
        starts = []
        for s in self.strides:
            hit = ((anc_points[:, 0] == s / 2) & (anc_points[:, 1] == s / 2)).nonzero()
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

    def _focal(self, p: torch.Tensor):
        p = p.clamp(self.eps, 1 - self.eps)
        pos = -self.alpha * (1 - p) ** self.gamma * p.log()
        neg = -(1 - self.alpha) * p ** self.gamma * (1 - p).log()
        return pos, neg

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **kwargs):
        """
        Args:
            pd_scores (B, A, nc): sigmoid class scores
            pd_bboxes (B, A, 4): predicted xyxy (pixels)
            anc_points (A, 2): anchor centers (pixels)
            gt_labels (B, G, 1), gt_bboxes (B, G, 4) xyxy (pixels), mask_gt (B, G, 1)

        Returns:
            target_labels (B, A), target_bboxes (B, A, 4), target_scores (B, A, nc), fg_mask (B, A) bool, target_gt_idx (B, A)
        """
        B, A = pd_scores.shape[:2]
        G = gt_bboxes.shape[1]
        device = pd_scores.device
        if G == 0:
            return (torch.full((B, A), self.nc, dtype=torch.long, device=device),
                    torch.zeros((B, A, 4), device=device),
                    torch.zeros((B, A, self.nc), device=device),
                    torch.zeros((B, A), dtype=torch.bool, device=device),
                    torch.zeros((B, A), dtype=torch.long, device=device))

        pd_scores, pd_bboxes = pd_scores.float(), pd_bboxes.float()
        gt_bboxes, anc_points = gt_bboxes.float(), anc_points.float()
        valid = mask_gt.squeeze(-1).bool()                      # [B,G]
        labels = gt_labels.squeeze(-1).long()                   # [B,G]
        bounds, stride_a = self._levels(anc_points)
        ax, ay = anc_points[:, 0], anc_points[:, 1]             # [A]

        x1, y1, x2, y2 = [gt_bboxes[..., k].unsqueeze(-1) for k in range(4)]   # [B,G,1]
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1), (y2 - y1)

        # C1: EPCP area (+ the cell holding the gt center, so tiny objects always get a candidate)
        r = (stride_a / self.max_stride).sqrt()                 # [A]
        epcp = ((ax - cx).abs() < w * r / 2) & ((ay - cy).abs() < h * r / 2)
        cell = ((ax - cx).abs() <= stride_a / 2) & ((ay - cy).abs() <= stride_a / 2)
        cand = (epcp | cell) & valid.unsqueeze(-1)              # [B,G,A]

        # CLA
        pos, neg = self._focal(pd_scores)                       # [B,A,nc]
        idx = labels.unsqueeze(-1).expand(-1, -1, A)            # [B,G,A]
        pos_c = pos.transpose(1, 2).gather(1, idx)
        neg_c = neg.transpose(1, 2).gather(1, idx)
        l_cls = pos_c + neg.sum(-1).unsqueeze(1) - neg_c

        giou = bbox_iou(gt_bboxes.unsqueeze(2), pd_bboxes.unsqueeze(1), xywh=False, GIoU=True).squeeze(3)
        l_reg = 1.0 - giou

        dev_h = ((ax - x1) - (x2 - ax)).abs() / ((ax - x1) + (x2 - ax)).abs().clamp(min=self.eps)
        dev_v = ((ay - y1) - (y2 - ay)).abs() / ((ay - y1) + (y2 - ay)).abs().clamp(min=self.eps)
        dev = (dev_h + dev_v - 1.0).clamp(min=0.0)

        cla = l_cls + 1.5 * l_reg + dev
        inf = torch.full_like(cla, float("inf"))
        cost = torch.where(cand, cla, inf)

        # an anchor can serve only one gt: keep the lowest CLA one
        best_g = cost.argmin(1, keepdim=True)
        owner = torch.zeros_like(cand).scatter_(1, best_g, True)
        cost = torch.where(owner, cost, inf)

        # C2: top-k per stride
        c2 = torch.zeros_like(cand)
        for s, e, _ in bounds:
            k = min(self.c2k, e - s)
            top = cost[..., s:e].topk(k, dim=-1, largest=False).indices + s
            c2.scatter_(-1, top, True)
        cost = torch.where(c2 & torch.isfinite(cost), cost, inf)

        # C3: top-k over all strides
        top = cost.topk(min(self.c3k, A), dim=-1, largest=False).indices
        c3 = torch.zeros_like(cand).scatter_(-1, top, True) & torch.isfinite(cost)

        # DLT: not above the C3 mean (per gt)
        mean = torch.where(c3, cost, torch.zeros_like(cost)).sum(-1, keepdim=True) / c3.sum(-1, keepdim=True).clamp(min=1)
        final = c3 & (cost <= mean + 1e-6)                      # [B,G,A]

        fg_mask = final.any(1)                                  # [B,A]
        target_gt_idx = final.float().argmax(1)                 # [B,A]
        target_labels = labels.gather(1, target_gt_idx)         # [B,A]
        target_bboxes = gt_bboxes.gather(1, target_gt_idx.unsqueeze(-1).expand(-1, -1, 4))

        target_scores = torch.nn.functional.one_hot(target_labels.clamp(0, self.nc - 1), self.nc).float()
        if self.soft_target:
            iou = bbox_iou(pd_bboxes, target_bboxes, xywh=False, CIoU=True).squeeze(-1).clamp(min=0)
            target_scores = target_scores * iou.unsqueeze(-1)
        target_scores = target_scores * fg_mask.unsqueeze(-1)
        target_labels = torch.where(fg_mask, target_labels, torch.full_like(target_labels, self.nc))

        return target_labels, target_bboxes, target_scores, fg_mask.bool(), target_gt_idx
