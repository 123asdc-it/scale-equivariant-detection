"""
VisDrone2019-DET dataset converter to YOLO format.

VisDrone provides annotations in CSV format:
  <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<category>,<truncation>,<occlusion>

This script converts to ultralytics YOLO format (normalized cx cy w h).

Download:
  https://github.com/VisDrone/VisDrone-Dataset
  VisDrone2019-DET-train.zip (~1.5GB)
  VisDrone2019-DET-val.zip
  VisDrone2019-DET-test-dev.zip

Usage:
    python datasets/visdrone.py --src /path/to/VisDrone2019-DET --dst datasets/visdrone
"""

import argparse
import os
import shutil
from pathlib import Path

import yaml

# VisDrone category mapping (1-indexed)
# 0=ignored, 1=pedestrian, 2=people, 3=bicycle, 4=car, 5=van,
# 6=truck, 7=tricycle, 8=awning-tricycle, 9=bus, 10=motor, 11=others
VISDRONE_CATS = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}
N_CLASSES = len(VISDRONE_CATS)
CAT2ID = {v: i for i, v in enumerate(VISDRONE_CATS.values())}
ID_MAP = {k: i for i, k in enumerate(sorted(VISDRONE_CATS.keys()))}


def convert_split(src_img_dir: Path, src_ann_dir: Path,
                  dst_img_dir: Path, dst_lbl_dir: Path) -> int:
    """Convert one split (train/val/test). Returns number of converted images."""
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    ann_files = sorted(src_ann_dir.glob("*.txt"))
    converted = 0

    for ann_path in ann_files:
        img_stem = ann_path.stem

        # Find corresponding image
        img_path = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = src_img_dir / f"{img_stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break
        if img_path is None:
            continue

        # Get image dimensions (avoid PIL import if possible)
        try:
            from PIL import Image as PILImage
            with PILImage.open(img_path) as im:
                img_w, img_h = im.size
        except Exception:
            # Fallback: skip
            continue

        # Parse annotations
        yolo_lines = []
        with open(ann_path) as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                x1 = float(parts[0])
                y1 = float(parts[1])
                w = float(parts[2])
                h = float(parts[3])
                cat_id = int(parts[5])  # 1-indexed VisDrone category

                # Skip ignored regions and "others"
                if cat_id == 0 or cat_id == 11 or cat_id not in VISDRONE_CATS:
                    continue

                # Skip invalid boxes
                if w <= 0 or h <= 0:
                    continue

                # Convert to YOLO format
                cls = ID_MAP[cat_id]
                cx = (x1 + w / 2) / img_w
                cy = (y1 + h / 2) / img_h
                bw = w / img_w
                bh = h / img_h

                # Clip to [0, 1]
                cx = max(0.0, min(1.0, cx))
                cy = max(0.0, min(1.0, cy))
                bw = max(0.001, min(1.0, bw))
                bh = max(0.001, min(1.0, bh))

                yolo_lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        # Copy image
        shutil.copy2(img_path, dst_img_dir / img_path.name)

        # Write label file
        lbl_path = dst_lbl_dir / f"{img_stem}.txt"
        with open(lbl_path, "w") as f:
            f.write("\n".join(yolo_lines))

        converted += 1

    return converted


def write_data_yaml(dst_root: Path, n_classes: int, names: list) -> None:
    cfg = {
        "path": str(dst_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": n_classes,
        "names": {i: n for i, n in enumerate(names)},
    }
    with open(dst_root / "data.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    print(f"  Data config: {dst_root / 'data.yaml'}")


def main():
    parser = argparse.ArgumentParser(description="Convert VisDrone to YOLO format")
    parser.add_argument("--src", type=str, required=True,
                        help="Root of VisDrone2019-DET (contains VisDrone2019-DET-train/ etc.)")
    parser.add_argument("--dst", type=str, default="datasets/visdrone",
                        help="Output root directory")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    splits = {
        "train": ("VisDrone2019-DET-train", "images", "annotations"),
        "val": ("VisDrone2019-DET-val", "images", "annotations"),
        "test": ("VisDrone2019-DET-test-dev", "images", "annotations"),
    }

    print(f"Converting VisDrone: {src} -> {dst}")
    for split_name, (subdir, img_sub, ann_sub) in splits.items():
        split_src = src / subdir
        if not split_src.exists():
            print(f"  [SKIP] {split_src} not found")
            continue

        src_img = split_src / img_sub
        src_ann = split_src / ann_sub

        dst_img = dst / "images" / split_name
        dst_lbl = dst / "labels" / split_name

        n = convert_split(src_img, src_ann, dst_img, dst_lbl)
        print(f"  {split_name}: {n} images converted")

    names = list(VISDRONE_CATS.values())
    write_data_yaml(dst, N_CLASSES, names)
    print("Done.")


if __name__ == "__main__":
    main()
