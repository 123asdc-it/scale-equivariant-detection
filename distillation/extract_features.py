"""
DINOv2 Offline Feature Extraction for Knowledge Distillation

Extracts DINOv2 patch features for all images in a dataset and saves
them as .npy files. Features are loaded during training to compute
distillation loss WITHOUT loading DINOv2 into GPU memory.

This offline approach solves the OOM problem:
  - DINOv2 ViT-S/14: 21M params, ~86MB, ~1GB GPU memory
  - RTX 3060 12GB: cannot fit DINOv2 + YOLO simultaneously
  - Solution: extract features once offline, cache to disk

Storage estimate:
  - ViT-S/14 produces 384-dim features at H/14 x W/14 resolution
  - 1280x1280 image -> 91x91 patches -> 91*91*384*4 bytes ~ 12.7MB per image
  - 391 images (drone dataset) ~ 5GB
  - Tip: use smaller imgsz=640 to reduce to ~3.2MB per image -> 1.25GB total

Usage:
    # Extract for drone dataset
    python distillation/extract_features.py \
        --img_dir datasets/images/train \
        --out_dir datasets/dino_features/train \
        --imgsz 640

    # Extract for VisDrone
    python distillation/extract_features.py \
        --img_dir datasets/visdrone/images/train \
        --out_dir datasets/visdrone/dino_features/train \
        --imgsz 640 \
        --model dinov2_vits14
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def get_dinov2_model(model_name: str = "dinov2_vits14"):
    """Load DINOv2 model from torch hub."""
    import torch
    print(f"[INFO] Loading {model_name} from torch hub...")
    model = torch.hub.load("facebookresearch/dinov2", model_name)
    model.eval()
    return model


def extract_features_batch(
    model,
    img_paths: list,
    out_dir: Path,
    imgsz: int = 640,
    device: str = "cpu",
    batch_size: int = 4,
) -> None:
    """Extract and save DINOv2 patch features for a list of images.

    Features are saved as {img_stem}.npy with shape (H_patches, W_patches, D)
    where D=384 for ViT-S, D=768 for ViT-B.
    """
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)

    # DINOv2 standard normalization
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    patch_size = 14  # ViT-S/14 and ViT-B/14
    # Round imgsz to nearest multiple of patch_size
    imgsz_rounded = (imgsz // patch_size) * patch_size
    if imgsz_rounded != imgsz:
        print(f"[INFO] Rounding imgsz {imgsz} -> {imgsz_rounded} (multiple of patch_size={patch_size})")
        imgsz = imgsz_rounded

    n_patches = imgsz // patch_size  # patches per spatial dimension
    print(f"[INFO] imgsz={imgsz}, patches per dim={n_patches}, "
          f"total patches per image={n_patches*n_patches}")

    n_total = len(img_paths)
    n_skip = 0

    for i in range(0, n_total, batch_size):
        batch_paths = img_paths[i:i + batch_size]
        batch_tensors = []
        valid_paths = []

        for p in batch_paths:
            out_path = out_dir / f"{Path(p).stem}.npy"
            if out_path.exists():
                n_skip += 1
                continue

            try:
                img = Image.open(p).convert("RGB")
                img = img.resize((imgsz, imgsz), Image.BILINEAR)
                t = TF.to_tensor(img)
                t = TF.normalize(t, mean, std)
                batch_tensors.append(t)
                valid_paths.append(p)
            except Exception as e:
                print(f"  [WARN] Failed to load {p}: {e}")
                continue

        if not batch_tensors:
            continue

        batch = torch.stack(batch_tensors).to(device)

        with torch.no_grad():
            # get_intermediate_layers returns list of tensors (B, N_patches+1, D)
            # patch tokens exclude the [CLS] token
            out = model.get_intermediate_layers(batch, n=1)[0]
            # out shape: (B, n_patches*n_patches + 1, D)
            # Remove CLS token: first token is [CLS]
            patch_tokens = out[:, 1:, :]  # (B, n_patches^2, D)
            # Reshape to spatial
            B, N, D = patch_tokens.shape
            feats = patch_tokens.reshape(B, n_patches, n_patches, D)
            feats_np = feats.cpu().float().numpy()  # (B, h, w, D)

        for j, img_path in enumerate(valid_paths):
            out_path = out_dir / f"{Path(img_path).stem}.npy"
            np.save(str(out_path), feats_np[j])  # (h, w, D)

        if (i // batch_size + 1) % 10 == 0 or i + batch_size >= n_total:
            done = min(i + batch_size, n_total)
            print(f"  [{done}/{n_total}] skipped={n_skip}")

    print(f"[INFO] Done. {n_total - n_skip} extracted, {n_skip} skipped (already exist).")


def main():
    parser = argparse.ArgumentParser(description="Extract DINOv2 features offline")
    parser.add_argument("--img_dir", type=str, required=True,
                        help="Directory containing input images")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Output directory for .npy feature files")
    parser.add_argument("--model", type=str, default="dinov2_vits14",
                        choices=["dinov2_vits14", "dinov2_vitb14"],
                        help="DINOv2 model variant")
    parser.add_argument("--imgsz", type=int, default=630,
                        help="Resize images to this size (must be multiple of 14). Default 630=45x45 patches")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device (cpu or cuda)")
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    img_dir = Path(args.img_dir)
    out_dir = Path(args.out_dir)

    img_paths = sorted(
        list(img_dir.glob("*.jpg")) +
        list(img_dir.glob("*.jpeg")) +
        list(img_dir.glob("*.png"))
    )

    if not img_paths:
        print(f"[ERROR] No images found in {img_dir}")
        sys.exit(1)

    print(f"[INFO] Found {len(img_paths)} images in {img_dir}")
    print(f"[INFO] Output: {out_dir}")
    print(f"[INFO] Model: {args.model}, device: {args.device}")

    # Estimate storage
    patch_size = 14
    n_patches = (args.imgsz // patch_size)
    d = 384 if "vits" in args.model else 768
    bytes_per_img = n_patches * n_patches * d * 4
    total_gb = bytes_per_img * len(img_paths) / 1e9
    print(f"[INFO] Estimated storage: {total_gb:.2f} GB")
    print(f"       ({n_patches}x{n_patches} patches, {d}-dim, {bytes_per_img/1e6:.1f} MB/image)")

    model = get_dinov2_model(args.model)
    extract_features_batch(
        model, img_paths, out_dir,
        imgsz=args.imgsz,
        device=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
