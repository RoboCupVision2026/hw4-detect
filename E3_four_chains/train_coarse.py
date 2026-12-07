#!/usr/bin/env python3
"""E3 链 B/C/D 的粗类检测器：把 14 个标签合并成 7 个物品族训练 YOLO。

用法: python E3_four_chains/train_coarse.py [--model yolo11s.pt] [--epochs 100]
"""
import argparse, os, json, glob, shutil
from ultralytics import YOLO
import common

ROOT = common.ROOT
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(ROOT, 'E3_four_chains', 'results')
TMP = '/tmp/hw4/e3_coarse'


def build_coarse_dataset():
    for sp in ['train', 'val', 'test']:
        for sub in ['images', 'labels']:
            d = os.path.join(TMP, sub, sp)
            os.makedirs(d, exist_ok=True)
            for f in glob.glob(d + '/*'):
                os.remove(f)
        for f in glob.glob(os.path.join(DATA, 'images', sp, '*.jpg')):
            os.symlink(f, os.path.join(TMP, 'images', sp, os.path.basename(f)))
        for f in glob.glob(os.path.join(DATA, 'labels', sp, '*.txt')):
            lines = []
            for line in open(f):
                c, *rest = line.split()
                lines.append(' '.join([str(common.FAMILY[int(c)])] + rest) + '\n')
            open(os.path.join(TMP, 'labels', sp, os.path.basename(f)), 'w').writelines(lines)
    yml = os.path.join(TMP, 'data.yaml')
    with open(yml, 'w') as f:
        f.write(f"path: {TMP}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
        for i, n in enumerate(common.FAMILY_NAMES):
            f.write(f"  {i}: {n}\n")
    return yml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='yolo11s.pt')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--device', default='0')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    yml = build_coarse_dataset()
    model = YOLO(a.model)
    model.train(data=yml, epochs=a.epochs, imgsz=640, batch=32, device=a.device, workers=8, seed=0,
                optimizer='auto', lr0=0.01, lrf=0.01, cos_lr=True, patience=30,
                degrees=0.0, fliplr=0.5, flipud=0.0, scale=0.5, mosaic=1.0, close_mosaic=10,
                val=False, plots=False, project=os.path.join(OUT, 'coarse_run'), name='train', exist_ok=True)
    w = os.path.join(OUT, 'coarse_run', 'train', 'weights', 'last.pt')
    from ultralytics import YOLO as _Y
    m = _Y(w).val(data=yml, imgsz=640, batch=32, device=a.device, plots=False)
    shutil.copy(w, os.path.join(OUT, 'coarse_best.pt'))
    rec = dict(model=a.model, map50=round(float(m.box.map50), 4), map50_95=round(float(m.box.map), 4),
               weights=os.path.join(OUT, 'coarse_best.pt'))
    json.dump(rec, open(os.path.join(OUT, 'coarse.json'), 'w'), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
