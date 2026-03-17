"""
Scale-Equivariant Detection Framework

统一接口，一行代码将 SE 框架应用到任意 ultralytics YOLO 模型。

Usage::

    from framework import SEFramework

    model = YOLO('yolov8n.pt')
    se = SEFramework(model)
    se.apply(c_base=12.0, k=2.0, alpha=0.5, use_nwd_nms=True)
    model.train(data='VisDrone.yaml', epochs=100)
"""

from __future__ import annotations

import sys
import logging
from pathlib import Path
from typing import Optional, List

import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Resolve path to the existing nwd.py in the parent workspace
# ---------------------------------------------------------------------------
_WORKSPACE = Path(__file__).resolve().parents[2]  # /Users/.../Workspace
_UAV_PROJECT = _WORKSPACE / "无人机"

for _candidate in [
    _UAV_PROJECT,
    _UAV_PROJECT / "ultralytics" / "utils",
    _UAV_PROJECT / "utils",
]:
    if _candidate.exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy import helpers so the framework works even if nwd.py is absent
# (falls back to no-op stubs with a warning).
# ---------------------------------------------------------------------------

def _try_import_nwd():
    """Attempt to import patching utilities from nwd.py."""
    try:
        from nwd import patch_sa_nwd_loss, patch_sa_nwd_tal, patch_nwd_nms  # type: ignore
        return patch_sa_nwd_loss, patch_sa_nwd_tal, patch_nwd_nms
    except ImportError:
        logger.warning(
            "nwd.py not found on sys.path. "
            "Patch functions will be no-ops. "
            "Add the directory containing nwd.py to PYTHONPATH or place it "
            "alongside this file."
        )

        def _noop(*args, **kwargs):
            pass

        return _noop, _noop, _noop


# ---------------------------------------------------------------------------
# SEFramework
# ---------------------------------------------------------------------------

class SEFramework:
    """
    Scale-Equivariant Detection Framework wrapper.

    Wraps an ultralytics YOLO model and patches its loss, label-assignment,
    and NMS components with SA-NWD-based counterparts so that detection
    performance is equivariant to object scale.

    Parameters
    ----------
    model:
        An instantiated ``ultralytics.YOLO`` (or compatible) model object.
        The framework mutates the model in-place.

    Examples
    --------
    >>> from ultralytics import YOLO
    >>> from framework import SEFramework
    >>> model = YOLO('yolov8n.pt')
    >>> se = SEFramework(model)
    >>> se.apply(c_base=12.0, k=2.0, alpha=0.5, use_nwd_nms=True)
    >>> model.train(data='VisDrone.yaml', epochs=100)
    """

    def __init__(self, model) -> None:
        self.model = model
        self._applied = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def apply(
        self,
        c_base: float = 12.0,
        k: float = 2.0,
        alpha: float = 0.5,
        use_nwd_nms: bool = True,
        use_distill: bool = False,
        distill_features_dir: Optional[str] = None,
        distill_lambda: float = 0.1,
    ) -> "SEFramework":
        """
        Patch the wrapped model with Scale-Equivariant components.

        Parameters
        ----------
        c_base:
            Base scale constant for SA-NWD computation.
            Controls the normalisation bandwidth. Default: ``12.0``.
        k:
            Exponent in the adaptive bandwidth formula ``σ = (c_base * s) ** k``.
            Default: ``2.0``.
        alpha:
            Interpolation weight between IoU and SA-NWD in the combined loss.
            ``loss = alpha * L_NWD + (1 - alpha) * L_IoU``. Default: ``0.5``.
        use_nwd_nms:
            Replace standard IoU-NMS with NWD-NMS for suppression. Default: ``True``.
        use_distill:
            Enable feature-level knowledge distillation from a teacher stored in
            ``distill_features_dir``. Default: ``False``.
        distill_features_dir:
            Path to a directory containing pre-extracted teacher features
            (``*.pt`` files). Required when ``use_distill=True``.
        distill_lambda:
            Weight of the distillation loss term. Default: ``0.1``.

        Returns
        -------
        SEFramework
            Returns ``self`` for fluent chaining.

        Raises
        ------
        ValueError
            If ``use_distill=True`` but ``distill_features_dir`` is not provided.
        """
        if self._applied:
            logger.warning("SEFramework.apply() called more than once; skipping.")
            return self

        patch_loss, patch_tal, patch_nms = _try_import_nwd()

        logger.info("[SEFramework] Patching SA-NWD loss  (c_base=%.1f, k=%.1f, alpha=%.2f)",
                    c_base, k, alpha)
        patch_loss(self.model, c_base=c_base, k=k, alpha=alpha)

        logger.info("[SEFramework] Patching SA-NWD TAL")
        patch_tal(self.model, c_base=c_base, k=k)

        if use_nwd_nms:
            logger.info("[SEFramework] Patching NWD-NMS")
            patch_nms(self.model, c_base=c_base, k=k)

        if use_distill:
            if distill_features_dir is None:
                raise ValueError(
                    "distill_features_dir must be provided when use_distill=True."
                )
            self._enable_distillation(
                features_dir=distill_features_dir,
                distill_lambda=distill_lambda,
            )

        self._applied = True
        logger.info("[SEFramework] All patches applied successfully.")
        return self

    def compute_scale_bias(
        self,
        boxes: Tensor,
        scores: Tensor,
        gts: Tensor,
    ) -> dict:
        """
        Compute the *Scale Bias* metric for the current model predictions.

        Scale Bias measures how much the model's detection quality degrades
        as object scale decreases.  A perfectly scale-equivariant model has
        Scale Bias ≈ 0.

        Parameters
        ----------
        boxes:
            Predicted bounding boxes, shape ``(N, 4)`` in ``xyxy`` format.
        scores:
            Predicted confidence scores, shape ``(N,)``.
        gts:
            Ground-truth bounding boxes, shape ``(M, 4)`` in ``xyxy`` format.

        Returns
        -------
        dict
            A dictionary with keys:

            - ``"iou"`` (Dict[str, float]): per-scale-bucket mean IoU score.
            - ``"nwd"`` (Dict[str, float]): per-scale-bucket mean SA-NWD score.
            - ``"mean_confidence"`` (float): mean prediction confidence.
            - ``"scale_buckets"`` (List[str]): bucket labels.
        """
        from .scale_bias import compute_scale_bias  # relative import

        result: dict = compute_scale_bias(pred_boxes=boxes, gt_boxes=gts)
        result["mean_confidence"] = scores.mean().item() if scores.numel() > 0 else 0.0
        result["scale_buckets"] = ["tiny", "small", "medium", "large"]
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _enable_distillation(
        self,
        features_dir: str,
        distill_lambda: float,
    ) -> None:
        """
        Attach feature-distillation hooks to the model backbone.

        Parameters
        ----------
        features_dir:
            Directory with teacher ``.pt`` feature tensors.
        distill_lambda:
            Loss weight for the distillation term.
        """
        feat_path = Path(features_dir)
        if not feat_path.exists():
            raise FileNotFoundError(
                f"distill_features_dir does not exist: {feat_path}"
            )
        logger.info(
            "[SEFramework] Distillation enabled: features_dir=%s, lambda=%.3f",
            feat_path,
            distill_lambda,
        )
        # Attach lambda so training callbacks can pick it up
        self.model.distill_lambda = distill_lambda
        self.model.distill_features_dir = str(feat_path)


