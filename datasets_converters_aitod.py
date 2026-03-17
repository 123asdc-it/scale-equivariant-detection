"""
AI-TOD dataset converter to YOLO format.

AI-TOD (Aerial Image Dataset for Tiny Object Detection):
  - 28,036 images from aerial imagery
  - 8 categories: airplane, bridge, storage-tank, ship, swimming-pool,
                   vehicle, person, wind-mill
  - Average object size: ~12.8 pixels (smallest benchmark for tiny objects)
  - Paper: https://arxiv.org/abs/2007.00858

Download:
  https://github.com/jwwangchn/AI-TOD
  Annotations in COCO format (.json)

Usage:
    python datasets_converters_aitod.py --src /path/to/AI-TOD --dst datasets/aitod
"""

import argparse
import json
import shutil
from pathlib import Path

import yaml

AITOD_CATS = [
    "airplane",
    "bridge",
    "storage-tank",
    "ship",
    "swimming-pool",
    "vehicle",
    "person",
    "wind-mill",
]
CATNAME2ID = {name: i for i, name in enumerate(AITOD_CATS)}


def coco_to_yolo(ann, img_w, img_h):
    """Convert single COCO annotation to YOLO format (normalized cx cy w h)."""
    x, y, w, h = ann["bbox"]  # COCO: x_top_left, y_top_left, w, h
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    bw = w / img_w
    bh = h / img_h
    # Clamp to [0, 1]
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    bw = max(0.001, min(1.0, bw))
    bh = max(0.001, min(1.0, bh))
    return cx, cy, bw, bh


def convert_split(ann_json, src_img_dir, dst_img_dir, dst_lbl_dir):
    """Convert one split using COCO annotation JSON."""
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    with open(ann_json) as f:
        data = json.load(f)

    # Build category id -> class index map
    cat_id_map = {}
    for cat in data["categories"]:
        name = cat["name"].lower().replace(" ", "-")
        if name in CATNAME2ID:
            cat_id_map[cat["id"]] = CATNAME2ID[name]
        else:
            # Fuzzy match
            for cls_name, cls_id in CATNAME2ID.items():
                if cls_name in name or name in cls_name:
                    cat_id_map[cat["id"]] = cls_id
                    break

    # Image id -> info
    img_info = {img["id"]: img for img in data["images"]}

    # Group annotations by image
    anns_by_img = {}
    for ann in data["annotations"]:
        img_id = ann["image_id"]
        if img_id not in anns_by_img:
            anns_by_img[img_id] = []
        anns_by_img[img_id].append(ann)

    converted = 0
    for img_id, info in img_info.items():
        img_name = info["file_name"]
        img_w = info["width"]
        img_h = info["height"]

        # Copy image
        src_img = src_img_dir / img_name
        if not src_img.exists():
            continue
        shutil.copy2(src_img, dst_img_dir / img_name)

        # Write labels
        stem = Path(img_name).stem
        lbl_path = dst_lbl_dir / f"{stem}.txt"
        anns = anns_by_img.get(img_id, [])
        lines = []
        for ann in anns:
            cat_id = ann["category_id"]
            if cat_id not in cat_id_map:
                continue
            cls = cat_id_map[cat_id]
            if ann["bbox"][2] <= 0 or ann["bbox"][3] <= 0:
                continue
            cx, cy, bw, bh = coco_to_yolo(ann, img_w, img_h)
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        with open(lbl_path, "w") as f:
            f.write("\n".join(lines))
        converted += 1

    return converted


def write_data_yaml(dst_root, n_classes, names):
    cfg = {
        "path": str(Path(dst_root).resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": n_classes,
        "names": {i: n for i, n in enumerate(names)},
    }
    yaml_path = Path(dst_root) / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    print(f"  Data config: {yaml_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert AI-TOD to YOLO format")
    parser.add_argument("--src", type=str, required=True,
                        help="Root of AI-TOD (contains trainval/, test/, annotations/)")
    parser.add_argument("--dst", type=str, default="datasets/aitod",
                        help="Output root directory")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    # AI-TOD typical structure:
    # AI-TOD/
    #   trainval/images/
    #   test/images/
    #   annotations/AI-TOD_train.json
    #   annotations/AI-TOD_val.json
    #   annotations/AI-TOD_test.json

    splits = [
        ("train", src / "annotations" / "AI-TOD_train.json", src / "trainval" / "images"),
        ("val",   src / "annotations" / "AI-TOD_val.json",   src / "trainval" / "images"),
        ("test",  src / "annotations" / "AI-TOD_test.json",  src / "test" / "images"),
    ]

    print(f"Converting AI-TOD: {src} -> {dst}")
    for split_name, ann_json, img_dir in splits:
        if not ann_json.exists():
            print(f"  [SKIP] {ann_json} not found")
            continue
        n = convert_split(
            ann_json,
            img_dir,
            dst / "images" / split_name,
            dst / "labels" / split_name,
        )
        print(f"  {split_name}: {n} images converted")

    write_data_yaml(dst, len(AITOD_CATS), AITOD_CATS)
    print("Done.")


if __name__ == "__main__":
    main()
