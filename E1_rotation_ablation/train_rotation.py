#!/usr/bin/env python3
"""E1: 旋转增广 ablation。固定架构(yolo11s)，只改变随机旋转角度范围。

    degrees=0    -> 无旋转增广（基线）
    degrees=90   -> [-90, 90] 随机旋转
    degrees=180  -> [-180, 180] 随机旋转（可覆盖倒置）

用法: python E1_rotation_ablation/train_rotation.py --degrees 0
"""
import argparse, os, json
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'data.yaml')
OUT = os.path.join(ROOT, 'E1_rotation_ablation', 'results')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--degrees', type=float, required=True, choices=[0, 90, 180])
    ap.add_argument('--model', default='yolo11s.pt')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--device', default='0')
    ap.add_argument('--train-subset', default='all', choices=['all', 'upright'])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tag = f'deg{int(a.degrees)}'
    data_yaml = DATA
    if a.train_subset == 'upright':
        # 只用 theta∈[60,120]（竖直）的 train 帧，测试集保持全角度 → 拉开旋转增广的差距
        import json as _json
        meta = _json.load(open(os.path.join(ROOT, 'data', 'meta.json')))
        sel = [it for it in meta['items'] if it['split'] == 'train' and 60 <= it['theta'] <= 120]
        lst = '/tmp/hw4/e1_upright_train.txt'
        with open(lst, 'w') as f:
            for it in sel:
                f.write(os.path.join(ROOT, 'data', 'images', 'train',
                                     f"{it['video']}_{it['frame']:05d}.jpg") + '\n')
        data_yaml = '/tmp/hw4/e1_data.yaml'
        with open(data_yaml, 'w') as f:
            f.write(f"train: {lst}\nval: {os.path.join(ROOT, 'data', 'images', 'val')}\n")
            f.write("names:\n")
            for i, n in enumerate(meta['classes']):
                f.write(f"  {i}: {n}\n")
        tag = f'deg{int(a.degrees)}_upright'
        print(f'upright subset: {len(sel)} train images', flush=True)
    model = YOLO(a.model)
    model.train(
        data=data_yaml, epochs=a.epochs, imgsz=640, batch=32, device=a.device, workers=8, seed=0,
        optimizer='auto', lr0=0.01, lrf=0.01, cos_lr=True, patience=30,
        degrees=float(a.degrees), fliplr=0.5, flipud=0.0, scale=0.5, mosaic=1.0,
        close_mosaic=10, val=False, plots=False,
        project=OUT, name=f'E1_{tag}', exist_ok=True,
    )
    from ultralytics import YOLO as _Y
    m = _Y(os.path.join(OUT, f'E1_{tag}', 'weights', 'last.pt')).val(data=DATA, imgsz=640, batch=32, device=a.device, plots=False)
    rec = dict(tag=tag, degrees=a.degrees, map50=round(float(m.box.map50), 4),
               map50_95=round(float(m.box.map), 4),
               weights=os.path.join(OUT, f'E1_{tag}', 'weights', 'last.pt'))
    json.dump(rec, open(os.path.join(OUT, f'{tag}.json'), 'w'), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
