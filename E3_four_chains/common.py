"""E3 共用工具：类别/族映射、标注读取、IoU、AP、crop 提取。"""
import os, glob, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
NCLS, NFAM = 14, 7
CLASSES = ['easternleaves_big', 'easternleaves_small', 'fish_silverpackage', 'fish_yellowpackage',
           'iceredtea_1L', 'iceredtea_500ml', 'kuangquanshui_blue', 'kuangquanshui_green',
           'latiao_big', 'latiao_small', 'milk_bottle', 'milk_box', 'noodles_bag', 'noodles_pail']
FAMILY = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3, 8: 4, 9: 4, 10: 5, 11: 5, 12: 6, 13: 6}
FAMILY_NAMES = ['easternleaves', 'fish', 'iceredtea', 'kuangquanshui', 'latiao', 'milk', 'noodles']
FAMILY_MEMBERS = {f: [c for c in range(NCLS) if FAMILY[c] == f] for f in range(NFAM)}
_META = json.load(open(os.path.join(DATA, 'meta.json')))
SIZES = {f"{it['video']}_{it['frame']:05d}": (it['img_w'], it['img_h']) for it in _META['items']}


def load_gt(split):
    g = {}
    for f in sorted(glob.glob(os.path.join(DATA, 'labels', split, '*.txt'))):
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
    """dets: (img, xyxy, score, cls)；gts: img -> [(cls,x1,y1,x2,y2)]"""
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


def map_14(dets, gts):
    aps50 = [ap_class(dets, gts, c, 0.5) for c in range(NCLS)]
    aps = [ap_class(dets, gts, c, t) for c in range(NCLS) for t in np.arange(0.5, 1.0, 0.05)]
    a50 = [a for a in aps50 if a is not None]
    per = {CLASSES[c]: round(float(aps50[c]), 4) if aps50[c] is not None else None for c in range(NCLS)}
    return dict(map50=round(float(np.mean(a50)), 4) if a50 else None,
                map50_95=round(float(np.mean([a for a in aps if a is not None])), 4),
                per_class=per)


def family_gt(gts):
    out = {}
    for img, bs in gts.items():
        out[img] = [[FAMILY[b[0]]] + b[1:] for b in bs]
    return out


def map_7(dets, gts):
    aps = [ap_class(dets, gts, c, 0.5) for c in range(NFAM)]
    aps = [a for a in aps if a is not None]
    return round(float(np.mean(aps)), 4) if aps else None
