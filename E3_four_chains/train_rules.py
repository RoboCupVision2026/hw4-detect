#!/usr/bin/env python3
"""E3 链 C/D 的规则：颜色原型（HSV 直方图）+ 几何阈值（bbox 长宽比 h/w）。

规则只在 train split 上拟合，在 val split 上评估，结果存 results/rules.json。

用法: python E3_four_chains/train_rules.py
"""
import os, json
import numpy as np, cv2
import common
from train_classifier import crop_letterbox

OUT = os.path.join(common.ROOT, 'E3_four_chains', 'results')
HSIZE = 64


def collect(split):
    """返回 {class: [crop_hsv_hist,...]} 与 {class: [h/w,...]}"""
    hists = {c: [] for c in range(common.NCLS)}
    ratios = {c: [] for c in range(common.NCLS)}
    gts = common.load_gt(split)
    for img, bs in gts.items():
        im = cv2.imread(os.path.join(common.DATA, 'images', split, img + '.jpg'))
        if im is None:
            continue
        for b in bs:
            c = int(b[0]); x1, y1, x2, y2 = b[1], b[2], b[3], b[4]
            ratios[c].append((y2 - y1) / max(x2 - x1, 1e-6))
            crop = crop_letterbox(im, [x1, y1, x2, y2], margin=0.03, size=HSIZE)
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
            hist = hist / (hist.sum() + 1e-9)
            hists[c].append(hist)
    return hists, ratios


def fit_color(hists):
    proto = {}
    for c, hs in hists.items():
        if hs:
            p = np.mean(np.stack(hs), 0); p = p / (np.linalg.norm(p) + 1e-9)
            proto[c] = p.tolist()
    return proto


def predict_color(hist, proto, members):
    h = hist / (np.linalg.norm(hist) + 1e-9)
    sims = [float(np.dot(h, np.array(proto[m]))) for m in members]
    return members[int(np.argmax(sims))]


def fit_geom(ratios):
    params = {}
    for f in range(common.NFAM):
        m0, m1 = common.FAMILY_MEMBERS[f]
        r0 = np.array(ratios[m0]); r1 = np.array(ratios[m1])
        if len(r0) == 0 or len(r1) == 0:
            continue
        allv = np.concatenate([r0, r1])
        cands = np.unique(np.quantile(allv, np.linspace(0.05, 0.95, 91)))
        best = None
        for t in cands:
            # 规则: ratio > t -> m1, else m0
            acc = ((r0 <= t).sum() + (r1 > t).sum()) / (len(r0) + len(r1))
            acc2 = ((r0 > t).sum() + (r1 <= t).sum()) / (len(r0) + len(r1))
            if acc2 > acc:
                acc, direction = acc2, -1
            else:
                direction = 1
            if best is None or acc > best[0]:
                best = (acc, float(t), direction)
        acc, t, direction = best
        pooled = float(np.sqrt((r0.var() + r1.var()) / 2) + 1e-6)
        params[common.FAMILY_NAMES[f]] = dict(
            threshold=t, direction=direction, k=1.0 / pooled,
            train_acc=round(float(acc), 4),
            mean_ratio={common.CLASSES[m0]: round(float(r0.mean()), 3),
                        common.CLASSES[m1]: round(float(r1.mean()), 3)})
    return params


def eval_rules(split, proto, geom):
    hists, ratios = collect(split)
    color_acc = {}
    for f in range(common.NFAM):
        mem = common.FAMILY_MEMBERS[f]
        ok = tot = 0
        for c in mem:
            for h in hists[c]:
                if predict_color(h, proto, mem) == c:
                    ok += 1
                tot += 1
        color_acc[common.FAMILY_NAMES[f]] = round(ok / max(tot, 1), 4)
    geom_acc = {}
    for f in range(common.NFAM):
        mem = common.FAMILY_MEMBERS[f]
        name = common.FAMILY_NAMES[f]
        if name not in geom:
            geom_acc[name] = None; continue
        p = geom[name]; ok = tot = 0
        for c in mem:
            for r in ratios[c]:
                pred = mem[1] if (r > p['threshold']) == (p['direction'] == 1) else mem[0]
                ok += int(pred == c); tot += 1
        geom_acc[name] = round(ok / max(tot, 1), 4)
    return color_acc, geom_acc


def main():
    os.makedirs(OUT, exist_ok=True)
    tr_h, tr_r = collect('train')
    proto = fit_color(tr_h)
    geom = fit_geom(tr_r)
    color_val, geom_val = eval_rules('val', proto, geom)
    res = dict(color_prototypes=proto, geometry=geom,
               color_val_acc=color_val, geometry_val_acc=geom_val,
               color_train_families=[common.FAMILY_NAMES[f] for f in range(common.NFAM)],
               note='颜色规则只在颜色可分的族上有效；几何规则用 bbox 长宽比 h/w')
    json.dump(res, open(os.path.join(OUT, 'rules.json'), 'w'), indent=1)
    print('color val acc', json.dumps(color_val, indent=1))
    print('geometry val acc', json.dumps(geom_val, indent=1))
    print('geometry params', json.dumps({k: {kk: v[kk] for kk in ('threshold', 'direction', 'train_acc')}
                                         for k, v in geom.items()}, indent=1))


if __name__ == '__main__':
    main()
