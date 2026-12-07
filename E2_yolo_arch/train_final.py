#!/usr/bin/env python3
"""训练最终模型（E2 选出的架构 + E1 选出的旋转增广配置），导出 weights/best.pt 与 best.onnx。

用法: python E2_yolo_arch/train_final.py --model yolo11s.pt --degrees 180 --epochs 120
"""
import argparse, json, os, shutil
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'data.yaml')
WDIR = os.path.join(ROOT, 'weights')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='yolo11s.pt')
    ap.add_argument('--degrees', type=float, default=180)
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--device', default='0')
    a = ap.parse_args()
    os.makedirs(WDIR, exist_ok=True)
    tag = os.path.splitext(a.model)[0]
    train_args = dict(
        data=DATA, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
        workers=8, seed=0, optimizer='auto', lr0=0.01, lrf=0.01, cos_lr=True, patience=40,
        degrees=a.degrees, fliplr=0.5, flipud=0.0, scale=0.5, mosaic=1.0, close_mosaic=10,
        val=False, plots=True, verbose=True,
        project=os.path.join(WDIR, 'runs'), name='final', exist_ok=True,
    )
    model = YOLO(a.model)
    model.train(**train_args)
    w = os.path.join(WDIR, 'runs', 'final', 'weights', 'last.pt')
    shutil.copy(w, os.path.join(WDIR, 'best.pt'))
    best = YOLO(os.path.join(WDIR, 'best.pt'))
    mval = best.val(data=DATA, split='val', imgsz=a.imgsz, batch=a.batch, device=a.device, plots=True)
    mtest = best.val(data=DATA, split='test', imgsz=a.imgsz, batch=a.batch, device=a.device, plots=True)
    onnx = best.export(format='onnx', imgsz=a.imgsz, opset=12, simplify=True, device=a.device)
    if os.path.abspath(onnx) != os.path.abspath(os.path.join(WDIR, 'best.onnx')):
        shutil.copy(onnx, os.path.join(WDIR, 'best.onnx'))
    names = best.names
    rec = dict(
        model=tag, degrees=a.degrees, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        train_args={k: v for k, v in train_args.items() if k != 'data'},
        map50=round(float(mval.box.map50), 4), map50_95=round(float(mval.box.map), 4),
        test_map50=round(float(mtest.box.map50), 4), test_map50_95=round(float(mtest.box.map), 4),
        per_class_test_ap50={names[i]: round(float(v), 4) for i, v in enumerate(mtest.box.ap50)},
        infer_args='imgsz=640, conf=0.25, iou=0.7, device=0',
        weights='weights/best.pt', onnx='weights/best.onnx',
    )
    json.dump(rec, open(os.path.join(WDIR, 'metrics.json'), 'w'), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
