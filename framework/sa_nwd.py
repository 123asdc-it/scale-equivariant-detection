"""
SA-NWD: Scale-Adaptive Normalized Wasserstein Distance

Core innovation of the Scale-Equivariant Detection Framework.
Theoretical foundation: Proposition 1-2 in theory/proofs.tex

  - Proposition 1: Fisher information of IoU scales as 1/s^2
  - Proposition 2: Fisher information of NWD is scale-invariant
  - Theorem 1: SA-NWD achieves Fisher-equivariant detection by
               setting C_adapt = C_base * (1 + k / sqrt(S_bar))
"""

import torch
import torchvision


def bbox_to_gaussian(bboxes: torch.Tensor, eps: float = 1e-7):
    """Convert xyxy bboxes to 2D Gaussian parameters (mu, sigma)."""
    x1, y1, x2, y2 = bboxes[..., 0], bboxes[..., 1], bboxes[..., 2], bboxes[..., 3]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = (x2 - x1).clamp(min=eps)
    h = (y2 - y1).clamp(min=eps)
    mu = torch.stack([cx, cy], dim=-1)
    sigma = torch.stack([w / 6.0, h / 6.0], dim=-1)
    return mu, sigma


def bbox_area(bboxes: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute area of xyxy bboxes."""
    w = (bboxes[..., 2] - bboxes[..., 0]).clamp(min=eps)
    h = (bboxes[..., 3] - bboxes[..., 1]).clamp(min=eps)
    return w * h


def wasserstein_2d(mu1, sigma1, mu2, sigma2) -> torch.Tensor:
    """Squared 2D Wasserstein distance between diagonal-covariance Gaussians.

    W^2(A,B) = ||mu1 - mu2||^2 + ||sigma1 - sigma2||^2
    """
    return ((mu1 - mu2) ** 2).sum(dim=-1) + ((sigma1 - sigma2) ** 2).sum(dim=-1)


def sa_nwd(
    box1: torch.Tensor,
    box2: torch.Tensor,
    c_base: float = 12.0,
    k: float = 2.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Scale-Adaptive NWD (SA-NWD).

    C_adapt = c_base * (1 + k / sqrt(avg_area))

    This is the unique solution to the Fisher-equivariant condition:
        I_SA-NWD(s) = const  for all scales s
    (See Theorem 1 in theory/proofs.tex)

    Args:
        box1, box2: (..., 4) tensors in xyxy format
        c_base: Base normalization constant (default 12.0)
        k: Scale adaptation factor (default 2.0)
    Returns:
        score: (...,) tensor in [0, 1], higher = more similar
    """
    mu1, sigma1 = bbox_to_gaussian(box1, eps)
    mu2, sigma2 = bbox_to_gaussian(box2, eps)
    w2 = wasserstein_2d(mu1, sigma1, mu2, sigma2)

    # Scale-adaptive constant: C \propto 1/sqrt(s) at small s
    avg_area = (bbox_area(box1, eps) + bbox_area(box2, eps)) / 2.0
    c_adapt = c_base * (1.0 + k / torch.sqrt(avg_area + eps))

    return torch.exp(-torch.sqrt(w2 + eps) / c_adapt)


def nwd(
    box1: torch.Tensor,
    box2: torch.Tensor,
    constant: float = 12.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Standard NWD (fixed constant). Baseline for comparison."""
    mu1, sigma1 = bbox_to_gaussian(box1, eps)
    mu2, sigma2 = bbox_to_gaussian(box2, eps)
    w2 = wasserstein_2d(mu1, sigma1, mu2, sigma2)
    return torch.exp(-torch.sqrt(w2 + eps) / constant)


def sa_nwd_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    norm: torch.Tensor,
    c_base: float = 12.0,
    k: float = 2.0,
    alpha: float = 0.5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Hybrid SA-NWD + CIoU loss.

    L = alpha * L_SA-NWD + (1-alpha) * L_CIoU

    The hybrid combination preserves:
    - SA-NWD: scale-equivariant Fisher information (smooth gradients for small objects)
    - CIoU: explicit geometric constraints (center distance + aspect ratio)
    """
    from ultralytics.utils.metrics import bbox_iou

    # SA-NWD component
    score = sa_nwd(pred, target, c_base=c_base, k=k, eps=eps)
    loss_sa = ((1.0 - score).unsqueeze(-1) * weight).sum() / norm

    if alpha >= 1.0:
        return loss_sa

    # CIoU component
    ciou = bbox_iou(pred, target, xywh=False, CIoU=True)
    loss_ciou = ((1.0 - ciou).unsqueeze(-1) * weight).sum() / norm

    return alpha * loss_sa + (1.0 - alpha) * loss_ciou


def sa_nwd_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.7,
    nwd_threshold: float = 0.8,
    c_base: float = 12.0,
    k: float = 2.0,
) -> torch.Tensor:
    """Hybrid IoU + SA-NWD NMS.

    Step 1: Standard IoU-NMS to remove high-overlap duplicates.
    Step 2: SA-NWD suppression to catch near-duplicate small object predictions
            that IoU-NMS misses (because IoU is near-zero for small offset boxes).

    This is the NMS equivalent of scale-equivariant detection.
    """
    keep_iou = torchvision.ops.nms(boxes, scores, iou_threshold)
    if len(keep_iou) <= 1:
        return keep_iou

    kept_boxes = boxes[keep_iou]
    n = len(keep_iou)
    suppressed = torch.zeros(n, dtype=torch.bool, device=boxes.device)
    final_keep = []

    for i in range(n):
        if suppressed[i]:
            continue
        final_keep.append(keep_iou[i].item())
        remaining = ~suppressed & (torch.arange(n, device=boxes.device) > i)
        if remaining.any():
            curr = kept_boxes[i].unsqueeze(0).expand(int(remaining.sum()), -1)
            rem = kept_boxes[remaining]
            nwd_scores = sa_nwd(curr, rem, c_base=c_base, k=k)
            suppress_idx = torch.where(remaining)[0][nwd_scores > nwd_threshold]
            suppressed[suppress_idx] = True

    return torch.tensor(final_keep, dtype=torch.long, device=boxes.device)
