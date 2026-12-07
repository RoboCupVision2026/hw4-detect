#!/usr/bin/env python3
"""E1: 按目标朝向切片评测各旋转增广模型。

朝向用标注时从分割掩码算出的主轴角 theta（0°=水平，90°=竖直，180° 周期）切片：
    horizontal : theta ∈ [0,30] ∪ [150,180)
    tilted     : theta ∈ (30,60) ∪ (120,150)
    upright    : theta ∈ [60,120]   （含倒置，掩码主轴无法区分正反）

用法: python E1_rotation_ablation/eval_angles.py
"""
import os, json, glob, argparse, numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E1 = os.path.join(ROOT, 'E1_rotation_ablation')
IMG = os.path.join(ROOT, 'data', 'images', 'test')
LBL = os.path.join(ROOT, 'data', 'labels', 'test')
META = json.load(open(os.path.join(ROOT, 'data', 'meta.json')))
SIZES = {f"{it['video']}_{it['frame']:05d}": (it['img_w'], it['img_h']) for it in META['items']}
NCLS = 14


def load_gt():
    g = {}
    for f in sorted(glob.glob(LBL + '/*.txt')):
        stem = os.path.splitext(os.path.basename(f))[0]
        g[stem] = [[float(x) for x in line.split()] for line in open(f)]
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


def ap_class(dets, gts, cls, iou_thr=0.5):
    """dets: list (img, xyxy, score); gts: dict img -> list (cls, xyxy)。"""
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
        ious = iou_matrix([bb], [b[1] for _, b in cand])[0]
        j = int(np.argmax(ious)); idx = cand[j][0]
        if ious[j] >= iou_thr and not matched[img][idx]:
            tp[i] = 1; matched[img][idx] = True
        else:
            fp[i] = 1
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    rec = tp_c / npos; prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        p = prec[rec >= t]; ap += (p.max() if len(p) else 0.0) / 101
    return ap


def orient(theta):
    if theta <= 30 or theta >= 150:
        return 'horizontal'
    if 60 <= theta <= 120:
        return 'upright'
    return 'tilted'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='0')
    a = ap.parse_args()
    gt = load_gt()
    # theta 索引
    theta = {}
    for it in META['items']:
        if it['split'] == 'test':
            theta[f"{it['video']}_{it['frame']:05d}"] = it['theta']
    # 逐模型推理
    weights = []
    for f in sorted(glob.glob(os.path.join(E1, 'results', 'E1_deg*', 'weights', 'last.pt'))):
        weights.append((os.path.basename(os.path.dirname(os.path.dirname(f))), f))
    rows = []
    for tag, w in weights:
        model = YOLO(w)
        dets = []
        for img in sorted(gt):
            r = model.predict(os.path.join(IMG, img + '.jpg'), conf=0.001, imgsz=640,
                              device=a.device, max_det=100, verbose=False)[0]
            for b in r.boxes:
                dets.append((img, [float(x) for x in b.xyxy[0].tolist()],
                             float(b.conf[0]), int(b.cls[0])))
        gts_xyxy = {}
        for img, bs in gt.items():
            iw, ih = SIZES[img]
            gts_xyxy[img] = [(int(b[0]), [(b[1] - b[3] / 2) * iw, (b[2] - b[4] / 2) * ih,
                                          (b[1] + b[3] / 2) * iw, (b[2] + b[4] / 2) * ih]) for b in bs]
        # 整体
        aps = [ap_class(dets, gts_xyxy, c) for c in range(NCLS)]
        aps = [a for a in aps if a is not None]
        overall = float(np.mean(aps))
        # 按朝向切片
        slices = {}
        for name in ['horizontal', 'tilted', 'upright']:
            sub = {img: v for img, v in gts_xyxy.items() if orient(theta.get(img, 90)) == name}
            dets_s = [d for d in dets if d[0] in sub]
            aps_s = [ap_class(dets_s, sub, c) for c in range(NCLS)]
            aps_s = [a for a in aps_s if a is not None]
            slices[name] = round(float(np.mean(aps_s)), 4) if aps_s else None
        row = dict(tag=tag, map50_all=round(overall, 4), **slices)
        rows.append(row)
        print(row, flush=True)
    json.dump(rows, open(os.path.join(E1, 'results', 'angles.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
