"""
Scale Bias Analysis

Computes and visualises how IoU and SA-NWD respond to object scale,
quantifying the *Scale Bias* of a detector.

Theoretical background
----------------------
For a box with scale s (geometric mean of width and height), the Fisher
information of IoU w.r.t. a small perturbation δ satisfies

    I_IoU(s) ∝ 1 / s²

meaning IoU is inherently more sensitive to large objects.  SA-NWD
corrects this by an adaptive bandwidth σ(s) = (c_base · s) ^ k, making
the metric approximately scale-invariant.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------

_SCALE_BUCKETS: List[Tuple[str, float, float]] = [
    ("tiny",   0.0,  16.0),
    ("small",  16.0, 32.0),
    ("medium", 32.0, 96.0),
    ("large",  96.0, float("inf")),
]


def _box_scale(boxes: Tensor) -> Tensor:
    """
    Geometric mean of width and height for each box.

    Parameters
    ----------
    boxes:
        Shape ``(N, 4)`` in ``xyxy`` format.

    Returns
    -------
    Tensor
        Shape ``(N,)``.
    """
    w = (boxes[:, 2] - boxes[:, 0]).clamp(min=0.0)
    h = (boxes[:, 3] - boxes[:, 1]).clamp(min=0.0)
    return (w * h).sqrt()


def _iou_pairwise(a: Tensor, b: Tensor) -> Tensor:
    """
    Compute pairwise IoU between two sets of boxes.

    Parameters
    ----------
    a:
        Shape ``(N, 4)`` xyxy.
    b:
        Shape ``(M, 4)`` xyxy.

    Returns
    -------
    Tensor
        Shape ``(N, M)``.
    """
    inter_x1 = torch.max(a[:, None, 0], b[None, :, 0])
    inter_y1 = torch.max(a[:, None, 1], b[None, :, 1])
    inter_x2 = torch.min(a[:, None, 2], b[None, :, 2])
    inter_y2 = torch.min(a[:, None, 3], b[None, :, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)

    union = area_a[:, None] + area_b[None, :] - inter_area
    return inter_area / union.clamp(min=1e-7)


def _nwd_pairwise(a: Tensor, b: Tensor, c_base: float, k: float) -> Tensor:
    """
    Compute pairwise Normalised Wasserstein Distance (SA-NWD variant).

    Boxes are modelled as 2-D Gaussians with diagonal covariance:
        μ = (cx, cy),  σ² = (w/2)² + (h/2)²

    The adaptive bandwidth is  σ_norm(s) = (c_base · s) ** k.

    Parameters
    ----------
    a:
        Shape ``(N, 4)`` xyxy.
    b:
        Shape ``(M, 4)`` xyxy.
    c_base:
        Base constant for the bandwidth.
    k:
        Exponent for the bandwidth.

    Returns
    -------
    Tensor
        NWD similarity in ``[0, 1]``, shape ``(N, M)``.
    """
    def _to_gaussian(boxes: Tensor):
        cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
        cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
        w  = (boxes[:, 2] - boxes[:, 0]).clamp(min=1e-3)
        h  = (boxes[:, 3] - boxes[:, 1]).clamp(min=1e-3)
        return cx, cy, w, h

    cx_a, cy_a, w_a, h_a = _to_gaussian(a)   # (N,)
    cx_b, cy_b, w_b, h_b = _to_gaussian(b)   # (M,)

    scale_a = (w_a * h_a).sqrt()              # (N,)
    scale_b = (w_b * h_b).sqrt()              # (M,)
    scale_ab = ((scale_a[:, None] + scale_b[None, :]) / 2.0).clamp(min=1e-3)

    sigma = (c_base * scale_ab) ** k          # (N, M) adaptive bandwidth

    d_cx = cx_a[:, None] - cx_b[None, :]      # (N, M)
    d_cy = cy_a[:, None] - cy_b[None, :]
    d_w  = w_a[:, None]  - w_b[None, :]
    d_h  = h_a[:, None]  - h_b[None, :]

    wasserstein2 = d_cx**2 + d_cy**2 + (d_w**2 + d_h**2) / 4.0
    nwd = torch.exp(-wasserstein2.sqrt() / sigma.clamp(min=1e-7))
    return nwd


def _per_scale_sensitivity(
    iou_matrix: Tensor,
    gt_boxes: Tensor,
) -> Dict[str, float]:
    """
    Average best-match score for GT boxes in each scale bucket.

    Parameters
    ----------
    iou_matrix:
        Pairwise similarity, shape ``(N_pred, M_gt)``.
    gt_boxes:
        Ground-truth boxes, shape ``(M_gt, 4)``.

    Returns
    -------
    dict
        ``{bucket_name: mean_score}``.
    """
    gt_scale = _box_scale(gt_boxes)  # (M,)
    best_per_gt = iou_matrix.max(dim=0).values  # (M,) best pred for each gt
    result: Dict[str, float] = {}
    for name, lo, hi in _SCALE_BUCKETS:
        mask = (gt_scale >= lo) & (gt_scale < hi)
        if mask.any():
            result[name] = best_per_gt[mask].mean().item()
        else:
            result[name] = float("nan")
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class ScaleBiasAnalyzer:
    """
    Quantify and visualise *scale bias* in object detection metrics.

    Scale bias refers to the phenomenon where a metric is systematically
    more (or less) sensitive to objects of a particular size.  This class
    compares IoU and SA-NWD side-by-side to show how the adaptive
    bandwidth of SA-NWD corrects the inherent bias of IoU.

    Parameters
    ----------
    c_base:
        Base constant for the SA-NWD adaptive bandwidth (default ``0.5``).
    k:
        Exponent for the SA-NWD adaptive bandwidth (default ``0.5``).
    device:
        Torch device to use for computations.
    """

    def __init__(
        self,
        c_base: float = 0.5,
        k: float = 0.5,
        device: Optional[torch.device] = None,
    ) -> None:
        self.c_base = c_base
        self.k = k
        self.device = device or torch.device("cpu")

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def compute(
        self,
        pred_boxes: Tensor,
        gt_boxes: Tensor,
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute per-scale sensitivity for both IoU and SA-NWD.

        Parameters
        ----------
        pred_boxes:
            Predicted boxes, shape ``(N, 4)`` in ``xyxy`` format.
        gt_boxes:
            Ground-truth boxes, shape ``(M, 4)`` in ``xyxy`` format.

        Returns
        -------
        dict
            ``{"iou": {bucket: score}, "nwd": {bucket: score}}``.
        """
        pred_boxes = pred_boxes.to(self.device)
        gt_boxes   = gt_boxes.to(self.device)

        iou_mat = _iou_pairwise(pred_boxes, gt_boxes)
        nwd_mat = _nwd_pairwise(pred_boxes, gt_boxes, self.c_base, self.k)

        return {
            "iou": _per_scale_sensitivity(iou_mat, gt_boxes),
            "nwd": _per_scale_sensitivity(nwd_mat, gt_boxes),
        }

    # ------------------------------------------------------------------
    # 方法：在检测全链路（TAL、Loss、NMS）应用 SA-NWD
    # ------------------------------------------------------------------

    def integration_guide(self) -> str:
        """
        Return a human-readable guide on how to integrate SA-NWD into
        every stage of a modern detection pipeline.

        The three stages covered are:

        1. **TAL (Task-Aligned Learning)** — replace the IoU term in the
           alignment score with SA-NWD so that the label assignment
           treats small and large objects equally.

        2. **Loss** — substitute the regression loss metric (e.g.
           CIoU / DIoU) with SA-NWD-based loss, which provides a
           smoother and scale-invariant gradient signal.

        3. **NMS (Non-Maximum Suppression)** — use SA-NWD as the
           suppression criterion instead of IoU so that nearby small
           objects are not incorrectly suppressed.

        Returns
        -------
        str
            Markdown-formatted integration guide.
        """
        return (
            "# 方法：在检测全链路（TAL、Loss、NMS）应用 SA-NWD\n\n"
            "## 1  TAL（Task-Aligned Learning）标签分配\n\n"
            "在 TOOD / RT-DETR 等基于 TAL 的检测器中，对齐分数为\n\n"
            "    t = IoU(pred, gt)^α · cls_score^β\n\n"
            "将 IoU 替换为 SA-NWD：\n\n"
            "    t = SA_NWD(pred, gt)^α · cls_score^β\n\n"
            "SA-NWD 的自适应带宽使小目标获得与大目标相当的匹配分数，\n"
            "从而减少小目标被漏分配的情况。\n\n"
            "## 2  回归损失（Loss）\n\n"
            "直接以 SA-NWD 构造回归损失：\n\n"
            "    L_reg = 1 - SA_NWD(pred, gt)\n\n"
            "相较于 CIoU / DIoU，SA-NWD 损失在目标尺度跨度大时梯度\n"
            "更平滑，不会因目标过小而出现梯度消失。\n\n"
            "## 3  NMS（非极大值抑制）\n\n"
            "在 Soft-NMS 或标准 NMS 中，将抑制判据由 IoU 替换为 SA-NWD：\n\n"
            "    keep = SA_NWD(boxes[i], boxes[j]) < nms_threshold\n\n"
            "对于密集小目标场景（如无人机航拍），SA-NWD 的尺度自适应\n"
            "特性可有效避免相邻小目标被错误抑制。\n"
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def compute_scale_bias(
    pred_boxes: Tensor,
    gt_boxes: Tensor,
    c_base: float = 0.5,
    k: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """
    Convenience wrapper around :class:`ScaleBiasAnalyzer`.

    Parameters
    ----------
    pred_boxes:
        Predicted boxes, shape ``(N, 4)`` xyxy.
    gt_boxes:
        Ground-truth boxes, shape ``(M, 4)`` xyxy.
    c_base:
        Base constant for the SA-NWD bandwidth.
    k:
        Exponent for the SA-NWD bandwidth.

    Returns
    -------
    dict
        ``{"iou": {bucket: score}, "nwd": {bucket: score}}``.
    """
    analyzer = ScaleBiasAnalyzer(c_base=c_base, k=k)
    return analyzer.compute(pred_boxes, gt_boxes)
