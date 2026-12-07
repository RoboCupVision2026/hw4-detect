#!/usr/bin/env python3
"""E2: YOLO 架构对比。同一数据、同一超参下训练不同架构，结果写入本目录 results/。

用法:
    python E2_yolo_arch/train_arch.py --model yolo11s.pt
    python E2_yolo_arch/train_arch.py --model all        # 依次训练全部架构
"""
import argparse, os, sys, json, glob, shutil
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'data.yaml')
OUT = os.path.join(ROOT, 'E2_yolo_arch', 'results')
MODELS = ['yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt', 'yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt']

# 统一训练设置（E2 只变架构，其余全部固定）
TRAIN_ARGS = dict(
    data=DATA, epochs=80, imgsz=640, batch=32, device=0, workers=8, seed=0,
    optimizer='auto', lr0=0.01, lrf=0.01, cos_lr=True, patience=30,
    degrees=0.0, fliplr=0.5, flipud=0.0, scale=0.5, mosaic=1.0, close_mosaic=10,
    val=False, plots=False, verbose=True,
)


def train_one(model_name, device='0'):
    tag = os.path.splitext(model_name)[0]
    run_name = f'E2_{tag}'
    model = YOLO(model_name)
    args = dict(TRAIN_ARGS); args['device'] = device
    model.train(project=OUT, name=run_name, exist_ok=True, **args)
    best = YOLO(os.path.join(OUT, run_name, 'weights', 'last.pt'))
    metrics = best.val(data=DATA, imgsz=640, batch=32, device=device, plots=False)
    rec = dict(
        model=tag,
        params_m=round(sum(p.numel() for p in best.model.parameters()) / 1e6, 2),
        map50=round(float(metrics.box.map50), 4),
        map50_95=round(float(metrics.box.map), 4),
        precision=round(float(metrics.box.mp), 4),
        recall=round(float(metrics.box.mr), 4),
        speed_ms=round(float(metrics.speed['inference']), 2),
        weights=os.path.join(OUT, run_name, 'weights', 'last.pt'),
    )
    with open(os.path.join(OUT, f'{tag}.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='all')
    ap.add_argument('--device', default='0')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    todo = MODELS if a.model == 'all' else [a.model]
    rows = []
    for m in todo:
        print(f'=== training {m} ===', flush=True)
        rows.append(train_one(m, a.device))
    # 汇总表
    with open(os.path.join(OUT, 'summary.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    print('\n| model | params(M) | mAP50 | mAP50-95 | P | R | infer(ms) |')
    print('|---|---|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['model']} | {r['params_m']} | {r['map50']} | {r['map50_95']} | "
              f"{r['precision']} | {r['recall']} | {r['speed_ms']} |")


if __name__ == '__main__':
    main()
