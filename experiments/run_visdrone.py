"""
VisDrone2019-DET experiments: Baseline vs SA-NWD-YOLOv11

Runs 3 experiments on VisDrone validation set:
  E1. Baseline: YOLOv11m, standard CIoU + TAL
  E2. Arch Only: + P2 head, SimAM, PConv, BiFPN (no SA-NWD)
  E3. Full: E2 architecture + SA-NWD loss/TAL/NMS (two-stage)

Usage:
    cd project_root
    python experiments/run_visdrone.py --data datasets/visdrone/data.yaml
"""

import argparse
import json
import os
import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

COMMON = dict(
    imgsz=640,
    epochs=150,
    patience=30,
    batch=16,
    cos_lr=True,
    mosaic=1.0,
    mixup=0.1,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    warmup_epochs=3,
    workers=4,
    cache=False,
)

TWO_STAGE_STAGE1 = 30   # CIoU warmup epochs
TWO_STAGE_STAGE2 = 120  # SA-NWD epochs

SINGLE_EXP_SCRIPT = '''
import os, sys, json
from pathlib import Path

PROJECT_ROOT = {project_root!r}
DATA = {data!r}
os.chdir(PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

import register_modules
from ultralytics import YOLO

common = {common!r}
result_path = {result_path!r}

if Path(result_path).exists():
    print(f"[SKIP] {{result_path}} exists")
else:
    {train_code}
    r = model.val(data=DATA, imgsz={imgsz}, split='val')
    result = dict(
        name={name!r},
        map50=round(float(r.box.map50), 4),
        map75=round(float(r.box.map75), 4),
        map=round(float(r.box.map), 4),
        precision=round(float(r.box.mp), 4),
        recall=round(float(r.box.mr), 4),
    )
    result['f1'] = round(2*result['precision']*result['recall']/(result['precision']+result['recall']+1e-8), 4)
    print("RESULT:", json.dumps(result))
    Path(result_path).parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
'''


def run_exp(name, train_code, data, result_path, imgsz=640):
    script = SINGLE_EXP_SCRIPT.format(
        project_root=str(PROJECT_ROOT),
        data=data,
        common=COMMON,
        result_path=result_path,
        train_code=train_code,
        name=name,
        imgsz=imgsz,
    )
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, cwd=str(PROJECT_ROOT),
    )
    result_line = None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if line.startswith("RESULT:"):
            result_line = line[7:].strip()
    proc.wait()
    if proc.returncode != 0:
        print(f"[ERROR] {name} failed with code {proc.returncode}")
        return None
    if result_line:
        return json.loads(result_line)
    if Path(result_path).exists():
        with open(result_path) as f:
            return json.load(f)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="datasets/visdrone/data.yaml")
    parser.add_argument("--out", default="results/visdrone")
    args = parser.parse_args()
    data = str(Path(args.data).resolve())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = []

    # ---- E1: Baseline ----
    r = run_exp(
        name="YOLOv11m Baseline",
        train_code=f"""
model = YOLO('yolo11m.pt')
model.train(data=DATA, project='runs/visdrone', name='e1_baseline', exist_ok=True, **common)
""",
        data=data,
        result_path=str(out / "e1_baseline.json"),
    )
    if r:
        results.append(r)

    # ---- E2: Architecture only (no SA-NWD) ----
    arch_yaml = str(PROJECT_ROOT / "configs" / "yolo11n-improved.yaml")  # reuse improved yaml
    r = run_exp(
        name="Arch Only (P2+SimAM+PConv+BiFPN)",
        train_code=f"""
model = YOLO({arch_yaml!r})
model.train(pretrained='yolo11m.pt', data=DATA, project='runs/visdrone', name='e2_arch', exist_ok=True, **common)
""".replace("{arch_yaml!r}", repr(arch_yaml)),
        data=data,
        result_path=str(out / "e2_arch.json"),
    )
    if r:
        results.append(r)

    # ---- E3: Full SA-NWD (two-stage) ----
    stage1_weights = "runs/visdrone/e3_stage1/weights/best.pt"
    r = run_exp(
        name="Full SA-NWD (Two-Stage)",
        train_code=f"""
from ultralytics_modules.nwd import patch_all_nwd
# Stage 1: CIoU warmup
model = YOLO({arch_yaml!r})
model.train(pretrained='yolo11m.pt', data=DATA, epochs={TWO_STAGE_STAGE1}, patience=40,
            project='runs/visdrone', name='e3_stage1', exist_ok=True,
            **{{k: v for k, v in common.items() if k != 'epochs'}})
# Stage 2: SA-NWD
patch_all_nwd(c_base=12.0, k=2.0, alpha=0.5, use_sa=True, use_nwd_nms=False)
best1 = 'runs/visdrone/e3_stage1/weights/best.pt'
if not __import__('pathlib').Path(best1).exists():
    best1 = 'runs/visdrone/e3_stage1/weights/last.pt'
model = YOLO(best1)
model.train(data=DATA, epochs={TWO_STAGE_STAGE2}, patience=40, lr0=0.001,
            project='runs/visdrone', name='e3_stage2', exist_ok=True,
            **{{k: v for k, v in common.items() if k != 'epochs'}})
""".replace("{arch_yaml!r}", repr(arch_yaml)),
        data=data,
        result_path=str(out / "e3_full.json"),
    )
    if r:
        results.append(r)

    # Summary
    print(f"\n{'='*60}")
    print(f"  VisDrone Results Summary")
    print(f"{'='*60}")
    print(f"  {'Method':<35} {'mAP50':>7} {'mAP50-95':>9}")
    print(f"  {'-'*55}")
    for res in results:
        print(f"  {res['name']:<35} {res['map50']*100:>7.1f} {res['map']*100:>9.1f}")

    with open(out / "summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved to {out}/summary.json")


if __name__ == "__main__":
    main()
