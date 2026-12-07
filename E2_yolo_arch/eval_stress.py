#!/usr/bin/env python3
"""E2 补充评测：各架构在低分辨率（320/480）下的鲁棒性 + 推理速度。

全分辨率下各架构精度接近饱和时，用降分辨率模拟"远距离/小目标"来拉开差距。
用法: python E2_yolo_arch/eval_stress.py
"""
import glob, json, os, time
import numpy as np
from ultralytics import YOLO
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_results import OUT  # noqa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, 'data', 'images', 'test')
LBL = os.path.join(ROOT, 'data', 'labels', 'test')
NCLS = 14
META = json.load(open(os.path.join(ROOT, 'data', 'meta.json')))
SIZES = {f"{it['video']}_{it['frame']:05d}": (it['img_w'], it['img_h']) for it in META['items']}


def load_gt():
    g = {}
    for f in sorted(glob.glob(LBL + '/*.txt')):
        stem = os.path.splitext(os.path.basename(f))[0]
        iw, ih = SIZES[stem]
        g[stem] = [[int(b[0]), (b[1] - b[3] / 2) * iw, (b[2] - b[4] / 2) * ih,
                    (b[1] + b[3] / 2) * iw, (b[2] + b[4] / 2) * ih]
                   for b in ([float(x) for x in line.split()] for line in open(f))]
    return g


def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def ap_class(dets, gts, cls, thr=0.5):
    d = sorted([x for x in dets if x[3] == cls], key=lambda x: -x[2])
    npos = sum(1 for v in gts.values() for b in v if b[0] == cls)
    if npos == 0:
        return None
    matched = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = np.zeros(len(d)); fp = np.zeros(len(d))
    for i, (img, bb, sc, _c) in enumerate(d):
        cand = [(j, b) for j, b in enumerate(gts.get(img, [])) if b[0] == cls]
        if not cand:
            fp[i] = 1; continue
        ious = iou_matrix([bb], [b[1:] for _, b in cand])[0]
        j = int(np.argmax(ious)); idx = cand[j][0]
        if ious[j] >= thr and not matched[img][idx]:
            tp[i] = 1; matched[img][idx] = True
        else:
            fp[i] = 1
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    rec = tp_c / npos; prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        p = prec[rec >= t]; ap += (p.max() if len(p) else 0.0) / 101
    return ap


def mAP(dets, gts):
    aps = [ap_class(dets, gts, c) for c in range(NCLS)]
    aps = [a for a in aps if a is not None]
    return round(float(np.mean(aps)), 4)


def main():
    gts = load_gt()
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, '*.json'))):
        if f.endswith('summary.json') or 'stress' in f:
            continue
        rec = json.load(open(f))
        w = rec['weights']
        if not os.path.exists(w):
            continue
        model = YOLO(w)
        row = dict(model=rec['model'], params_m=rec['params_m'])
        for sz in (320, 480, 640):
            dets = []
            t0 = time.time()
            for img in sorted(gts):
                r = model.predict(os.path.join(IMG, img + '.jpg'), conf=0.001, imgsz=sz,
                                  device=0, max_det=100, verbose=False)[0]
                for b in r.boxes:
                    dets.append((img, [float(x) for x in b.xyxy[0].tolist()], float(b.conf[0]), int(b.cls[0])))
            row[f'test_mAP50@{sz}'] = mAP(dets, gts)
            if sz == 640:
                row['test_ms_per_img'] = round((time.time() - t0) / len(gts) * 1000, 1)
        rows.append(row)
        print(row, flush=True)
    json.dump(rows, open(os.path.join(OUT, 'stress.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
