#!/usr/bin/env python3
"""E3: 四条推理链对比（同一测试集、同一评测口径）。

链 A 直出   : 14 类 YOLO 直接输出类别
链 B 级联   : 7 类粗检测器 -> crop -> ResNet18 款式分类器（14 类，按族内 2 类归一化）
链 C 颜色规则: 7 类粗检测器 -> crop -> HSV 直方图最近原型
链 D 几何规则: 7 类粗检测器 -> bbox 长宽比 h/w -> 族内阈值

四条链都只用「检测置信度」排序（类别由各自的机制决定），保证对比公平。
用法: python E3_four_chains/eval_chains.py
"""
import os, json, glob, argparse
import numpy as np, cv2, torch
from torchvision import transforms
from ultralytics import YOLO
import common
from train_classifier import crop_letterbox, MEAN, STD

ROOT = common.ROOT
_META = json.load(open(os.path.join(common.DATA, 'meta.json')))
THETA = {f"{it['video']}_{it['frame']:05d}": it['theta'] for it in _META['items'] if it['split'] == 'test'}


def orient(t):
    if t <= 30 or t >= 150:
        return 'horizontal'
    if 60 <= t <= 120:
        return 'upright'
    return 'tilted'

OUT = os.path.join(ROOT, 'E3_four_chains', 'results')
DIRECT_W = os.path.join(ROOT, 'E2_yolo_arch', 'results', 'E2_yolo11s', 'weights', 'last.pt')
COARSE_W = os.path.join(OUT, 'coarse_best.pt')
CLS_W = os.path.join(OUT, 'classifier.pt')
RULES = os.path.join(OUT, 'rules.json')
DEV = 'cuda:0' if torch.cuda.is_available() else 'cpu'


def load_images(split):
    imgs = {}
    for f in glob.glob(os.path.join(common.DATA, 'images', split, '*.jpg')):
        im = cv2.imread(f)
        if im is not None:
            imgs[os.path.splitext(os.path.basename(f))[0]] = im
    return imgs


def predict(model, imgs, imgsz=640, device='0'):
    dets = []
    for name, im in imgs.items():
        r = model.predict(im, conf=0.001, imgsz=imgsz, device=device, max_det=100, verbose=False)[0]
        for b in r.boxes:
            dets.append((name, [float(x) for x in b.xyxy[0].tolist()],
                         float(b.conf[0]), int(b.cls[0])))
    return dets


def crop_batch(imgs, dets):
    """返回 (crop list, index list)"""
    crops, idxs = [], []
    for i, (name, bb, sc, c) in enumerate(dets):
        crops.append(crop_letterbox(imgs[name], bb))
        idxs.append(i)
    return crops, idxs


def classifier_probs(crops):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    model = torch.load(CLS_W, map_location=DEV, weights_only=False)
    net = torch.hub.load('pytorch/vision', 'resnet18', weights=None) if False else None
    # 重新构建网络结构
    from torchvision import models
    net = models.resnet18(weights=None)
    import torch.nn as nn
    net.fc = nn.Linear(net.fc.in_features, common.NCLS)
    net.load_state_dict(model['state_dict']); net.to(DEV).eval()
    outs = []
    bs = 64
    with torch.no_grad():
        for i in range(0, len(crops), bs):
            batch = crops[i:i + bs]
            x = torch.stack([tf(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in batch]).to(DEV)
            outs.append(torch.softmax(net(x), 1).cpu().numpy())
    return np.concatenate(outs, 0) if outs else np.zeros((0, common.NCLS))


def hsv_hist(crop):
    hsv = cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    return h / (h.sum() + 1e-9)


def var_acc_labels(dets, labels, gts):
    """在 IoU>0.5 匹配上的检测里，统计款式分类准确率 / 族准确率，并按目标朝向切片。"""
    n = corr = famc = 0
    sl = {k: [0, 0] for k in ('upright', 'tilted', 'horizontal')}
    for (name, bb, sc, fam), pc in zip(dets, labels):
        bs = gts.get(name, [])
        if not bs:
            continue
        ious = common.iou_matrix([bb], [b[1:] for b in bs])[0]
        j = int(np.argmax(ious))
        if ious[j] < 0.5:
            continue
        gt = bs[j][0]; n += 1
        corr += int(pc == gt); famc += int(common.FAMILY[pc] == common.FAMILY[gt])
        o = orient(THETA.get(name, 90))
        sl[o][1] += 1; sl[o][0] += int(pc == gt)
    return dict(matched=n, variant_acc=round(corr / n, 4) if n else None,
                family_acc=round(famc / n, 4) if n else None,
                per_orientation={k: (round(v[0] / v[1], 4) if v[1] else None) for k, v in sl.items()},
                per_orientation_n={k: v[1] for k, v in sl.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='0')
    a = ap.parse_args()
    gts = common.load_gt('test')
    imgs = load_images('test')
    rules = json.load(open(RULES))
    proto = {int(k): np.array(v) for k, v in rules['color_prototypes'].items()}
    geom = rules['geometry']
    res = {}

    # 链 A: 直出
    direct = YOLO(DIRECT_W)
    dets_direct = predict(direct, imgs, device=a.device)
    res['direct'] = dict(map=common.map_14(dets_direct, gts),
                         variant=var_acc_labels(dets_direct, [d[3] for d in dets_direct], gts))

    # 粗检测器
    coarse = YOLO(COARSE_W)
    dets_coarse = predict(coarse, imgs, device=a.device)
    res['coarse_family_map50'] = common.map_7(dets_coarse, common.family_gt(gts))

    # 链 B: 级联
    crops, _ = crop_batch(imgs, dets_coarse)
    probs = classifier_probs(crops)
    # 预先算好每条粗检测的最终类别
    cascade_labels, color_labels, geom_labels = [], [], []
    for k, (name, bb, sc, fam) in enumerate(dets_coarse):
        members = common.FAMILY_MEMBERS[fam]
        # 级联
        p = probs[k][members]; cascade_labels.append(members[int(np.argmax(p))])
        # 颜色
        hist = hsv_hist(crop_letterbox(imgs[name], bb, margin=0.03, size=64))
        hh = hist / (np.linalg.norm(hist) + 1e-9)
        sims = [float(np.dot(hh, proto[m])) for m in members]
        color_labels.append(members[int(np.argmax(sims))])
        # 几何
        fam_name = common.FAMILY_NAMES[fam]
        if fam_name in geom:
            g = geom[fam_name]
            ratio = (bb[3] - bb[1]) / max(bb[2] - bb[0], 1e-6)
            pred = members[1] if (ratio > g['threshold']) == (g['direction'] == 1) else members[0]
            geom_labels.append(pred)
        else:
            geom_labels.append(members[0])
    res['cascade'] = dict(map=common.map_14([(d[0], d[1], d[2], cascade_labels[k]) for k, d in enumerate(dets_coarse)], gts),
                          variant=var_acc_labels(dets_coarse, cascade_labels, gts))
    res['color_rule'] = dict(map=common.map_14([(d[0], d[1], d[2], color_labels[k]) for k, d in enumerate(dets_coarse)], gts),
                             variant=var_acc_labels(dets_coarse, color_labels, gts))
    res['geometry_rule'] = dict(map=common.map_14([(d[0], d[1], d[2], geom_labels[k]) for k, d in enumerate(dets_coarse)], gts),
                                variant=var_acc_labels(dets_coarse, geom_labels, gts))

    json.dump(res, open(os.path.join(OUT, 'chains.json'), 'w'), indent=1)
    print('| chain | mAP50 | mAP50-95 | 款式准确率(匹配上) | 族准确率 |')
    print('|---|---|---|---|---|')
    for k in ['direct', 'cascade', 'color_rule', 'geometry_rule']:
        r = res[k]
        print(f"| {k} | {r['map']['map50']} | {r['map']['map50_95']} | "
              f"{r['variant']['variant_acc']} | {r['variant']['family_acc']} |")
    print('coarse family mAP50:', res['coarse_family_map50'])


if __name__ == '__main__':
    main()
