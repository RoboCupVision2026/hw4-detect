#!/usr/bin/env python3
"""E4: 推理分辨率 + 置信度阈值扫描。

1) 分辨率: imgsz ∈ {320, 480, 640, 800, 960, 1280}，固定 conf=0.25，统计 mAP50/mAP50-95、召回、F1。
2) 阈值: 在最佳分辨率下扫描 conf ∈ [0.05, 0.8]，统计 precision / recall / F1（IoU=0.5 匹配）。

用法: python E4_resolution_threshold/sweep.py --weights weights/best.pt
"""
import argparse, os, json, glob, numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, 'data', 'images', 'test')
LBL = os.path.join(ROOT, 'data', 'labels', 'test')
OUT = os.path.join(ROOT, 'E4_resolution_threshold', 'results')
NCLS = 14
IMGSZ_LIST = [320, 480, 640, 800, 960, 1280]
META = json.load(open(os.path.join(ROOT, 'data', 'meta.json')))
SIZES = {f"{it['video']}_{it['frame']:05d}": (it['img_w'], it['img_h']) for it in META['items']}
CONF_LIST = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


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


def ap_class(dets, gts, cls, iou_thr=0.5):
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


def map_at(dets, gts):
    a50 = [ap_class(dets, gts, c, 0.5) for c in range(NCLS)]
    a50 = [a for a in a50 if a is not None]
    a95 = [ap_class(dets, gts, c, t) for c in range(NCLS) for t in np.arange(0.5, 1.0, 0.05)]
    a95 = [a for a in a95 if a is not None]
    return dict(mAP50=float(np.mean(a50)) if a50 else None,
                mAP50_95=float(np.mean(a95)) if a95 else None)


def prf_at(dets, gts, conf):
    npos = sum(len(v) for v in gts.values())
    tp = fp = 0
    for img, bs in gts.items():
        d = [(x[1], x[2]) for x in dets if x[0] == img and x[2] >= conf]
        if not d:
            continue
        used = np.zeros(len(bs), bool)
        for bb, _sc in sorted(d, key=lambda x: -x[1]):
            ious = iou_matrix([bb], [b[1:] for b in bs])[0]
            j = int(np.argmax(ious))
            if ious[j] >= 0.5 and not used[j]:
                used[j] = True; tp += 1
            else:
                fp += 1
    prec = tp / max(tp + fp, 1e-9); rec = tp / max(npos, 1e-9)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(conf=conf, tp=tp, fp=fp, precision=round(float(prec), 4),
                recall=round(float(rec), 4), f1=round(float(f1), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=os.path.join(ROOT, 'weights', 'best.pt'))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    gts = load_gt()
    model = YOLO(a.weights)
    res = {'weights': a.weights, 'resolution': [], 'threshold': []}

    # 1) 分辨率扫描
    best = None
    for sz in IMGSZ_LIST:
        dets = []
        for img in sorted(gts):
            r = model.predict(os.path.join(IMG, img + '.jpg'), conf=0.001, imgsz=sz,
                              device=0, max_det=100, verbose=False)[0]
            for b in r.boxes:
                dets.append((img, [float(x) for x in b.xyxy[0].tolist()], float(b.conf[0]), int(b.cls[0])))
        m = map_at(dets, gts)
        pr = prf_at(dets, gts, 0.25)
        row = dict(imgsz=sz, **m, **{k: pr[k] for k in ('precision', 'recall', 'f1')})
        res['resolution'].append(row)
        print(row, flush=True)
        if best is None or (row.get('mAP50') or 0) > (best.get('mAP50') or 0):
            best = row
    # 2) 阈值扫描（最佳分辨率）
    sz = best['imgsz']
    dets = []
    for img in sorted(gts):
        r = model.predict(os.path.join(IMG, img + '.jpg'), conf=0.001, imgsz=sz,
                          device=0, max_det=100, verbose=False)[0]
        for b in r.boxes:
            dets.append((img, [float(x) for x in b.xyxy[0].tolist()], float(b.conf[0]), int(b.cls[0])))
    for c in CONF_LIST:
        res['threshold'].append(prf_at(dets, gts, c))
    res['best_imgsz'] = sz
    json.dump(res, open(os.path.join(OUT, 'sweep.json'), 'w'), indent=1)
    print('best imgsz', sz)
    print(json.dumps(res['threshold'], indent=1))


if __name__ == '__main__':
    main()
