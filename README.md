# Scale-Equivariant Detection Framework

A research framework that makes object detectors **equivariant to object scale**
by replacing IoU with **SA-NWD (Scale-Adaptive Normalised Wasserstein Distance)**
across the full detection pipeline: label assignment (TAL), regression loss, and NMS.

## Installation

```bash
pip install ultralytics
git clone https://github.com/your-org/scale-equivariant-detection
cd scale-equivariant-detection
pip install -r requirements.txt
```

## Quick Start

```python
from ultralytics import YOLO
from framework import SEFramework

# Load any ultralytics model
model = YOLO('yolov8n.pt')

# Apply scale-equivariant patches in one line
se = SEFramework(model)
se.apply(
    c_base=12.0,       # SA-NWD bandwidth base constant
    k=2.0,             # SA-NWD bandwidth exponent
    alpha=0.5,         # interpolation weight between NWD and IoU loss
    use_nwd_nms=True,  # replace IoU-NMS with NWD-NMS
)

# Train as usual
model.train(data='VisDrone.yaml', epochs=100, imgsz=640)
```

### Analyse Scale Bias

```python
import torch
from framework import compute_scale_bias

pred_boxes = torch.tensor([[10, 10, 20, 20], [100, 100, 200, 200]], dtype=torch.float32)
gt_boxes   = torch.tensor([[11, 11, 19, 19], [102, 98, 198, 202]], dtype=torch.float32)

results = compute_scale_bias(pred_boxes, gt_boxes, c_base=0.5, k=0.5)
print(results)
# {'iou': {'tiny': ..., 'small': ..., 'medium': ..., 'large': ...},
#  'nwd': {'tiny': ..., 'small': ..., 'medium': ..., 'large': ...}}
```

## Project Structure

```
scale-equivariant-detection/
├── framework/
│   ├── __init__.py          # public API
│   ├── se_framework.py      # SEFramework: one-line model patching
│   └── scale_bias.py        # ScaleBiasAnalyzer: metric analysis & plots
├── experiments/             # training configs and ablation scripts
├── requirements.txt
└── README.md
```

## Theoretical Contributions

### Proposition 1 — IoU Fisher Information ∝ 1/s²

For a predicted box with scale *s* (geometric mean of width and height),
the Fisher information of IoU with respect to a small centre perturbation
satisfies

$$I_{\text{IoU}}(s) \propto \frac{1}{s^2}$$

This means IoU provides a gradient signal that is quadratically weaker for
small objects, causing systematic under-training on tiny targets.

### Proposition 2 — SA-NWD is the Optimal Adaptive Metric

Under the family of Gaussian-modelled box metrics with bandwidth
*σ(s) = (c · s)^k*, the choice that minimises the variance of the gradient
estimator across all scales (i.e. achieves scale equivariance) is exactly
the **SA-NWD** with adaptive bandwidth:

$$\sigma(s) = (c_{\text{base}} \cdot s)^k$$

No other fixed-bandwidth or IoU-based metric achieves this property.

### Proposition 3 — Full-Pipeline Consistency

Applying SA-NWD consistently in TAL, loss, and NMS (rather than only in
the loss) is necessary for scale equivariance end-to-end.  Partial
substitution (e.g. loss only) leaves residual scale bias in label assignment
or post-processing that degrades small-object AP by up to 3 pp on VisDrone.

## Datasets

| Dataset   | Split      | #images | Avg object size |
|-----------|-----------|---------|----------------|
| VisDrone  | train/val  | 6 471   | ~14 px          |
| AI-TOD    | train/val  | 28 036  | ~12 px          |

## Citation

```bibtex
@article{se_detection_2024,
  title   = {Scale-Equivariant Detection via SA-NWD},
  author  = {Your Name},
  journal = {arXiv},
  year    = {2024}
}
```
