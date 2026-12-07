#!/usr/bin/env python3
"""E0: COCO 预训练模型零样本基线（不微调，直接在我们的测试集上评测）。

- 模型: yolo11x.pt (COCO 80 类)
- 测试集: ../data/images/test + ../data/labels/test
- 任务 1（定位能力）: 用 COCO 的 bottle 类（id=39）作为「瓶子」检测器，
  在全部测试图上算二分类 AP（GT = 7 个瓶装类：东方树叶大/小、冰红茶 1L/500ml、矿泉水蓝/绿、牛奶瓶）。
- 任务 2（分类能力）: 统计 14 个类各自「GT 框被任意 COCO 检测框 IoU>0.5 命中」的比例。
- 任务 3（附加观察）: COCO cup 类（id=41）对桶装泡面的命中情况。

用法: python E0_zero_shot/eval_zero_shot.py
"""
import os, json, glob, numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, 'data', 'images', 'test')
LBL = os.path.join(ROOT, 'data', 'labels', 'test')
OUT = os.path.join(ROOT, 'E0_zero_shot')
COCO = {'bottle': 39, 'cup': 41}
BOTTLE_LABELS = [0, 1, 4, 5, 6, 7, 10]   # 瓶装类
LABEL_NAMES = ['easternleaves_big', 'easternleaves_small', 'fish_silverpackage', 'fish_yellowpackage',
               'iceredtea_1L', 'iceredtea_500ml', 'kuangquanshui_blue', 'kuangquanshui_green',
               'latiao_big', 'latiao_small', 'milk_bottle', 'milk_box', 'noodles_bag', 'noodles_pail']
META = json.load(open(os.path.join(ROOT, 'data', 'meta.json')))
SIZES = {f"{it['video']}_{it['frame']:05d}": (it['img_w'], it['img_h']) for it in META['items']}


def load_gt():
    g = {}
    for f in sorted(glob.glob(LBL + '/*.txt')):
        stem = os.path.splitext(os.path.basename(f))[0]
        boxes = []
        iw, ih = SIZES[stem]
        for line in open(f):
            c, cx, cy, w, h = map(float, line.split())
            boxes.append([c, (cx - w / 2) * iw, (cy - h / 2) * ih, (cx + w / 2) * iw, (cy + h / 2) * ih])
        g[stem] = boxes
    return g


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, float); b = np.asarray(b, float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def ap_from_dets(dets, gts, iou_thr):
    """dets: list of (img, x1,y1,x2,y2, score); gts: dict img -> list of boxes. 单类 AP。"""
    dets = sorted(dets, key=lambda d: -d[5])
    npos = sum(len(v) for v in gts.values())
    if npos == 0:
        return float('nan')
    matched = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
    for i, d in enumerate(dets):
        img = d[0]; boxes = gts.get(img, [])
        if len(boxes) == 0:
            fp[i] = 1; continue
        ious = iou_matrix([d[1:5]], boxes)[0]
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr and not matched[img][j]:
            tp[i] = 1; matched[img][j] = True
        else:
            fp[i] = 1
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    rec = tp_c / npos
    prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    # 101-point interpolated AP (COCO style)
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        p = prec[rec >= t]
        ap += (p.max() if len(p) else 0.0) / 101
    return float(ap)


def main():
    gt = load_gt()
    model = YOLO(os.environ.get('COCO_WEIGHTS', 'yolo11x.pt'))  # 可用 COCO_WEIGHTS 指定本地权重
    preds = {}
    for img in sorted(gt):
        r = model.predict(os.path.join(IMG, img + '.jpg'), conf=0.001, imgsz=640, device=0,
                          max_det=300, verbose=False)[0]
        boxes = []
        for b in r.boxes:
            boxes.append([int(b.cls[0])] + [float(x) for x in b.xyxy[0].tolist()] + [float(b.conf[0])])
        preds[img] = boxes

    # 任务 1: bottle 二分类 AP
    dets_bottle = []
    for img, bs in preds.items():
        for c, x1, y1, x2, y2, s in bs:
            if c == COCO['bottle']:
                dets_bottle.append((img, x1, y1, x2, y2, s))
    gt_bottle = {img: [b[1:] for b in bs if int(b[0]) in BOTTLE_LABELS] for img, bs in gt.items()}
    ap50 = ap_from_dets(dets_bottle, gt_bottle, 0.5)
    aps = [ap_from_dets(dets_bottle, gt_bottle, t) for t in np.arange(0.5, 1.0, 0.05)]
    ap = float(np.nanmean(aps))

    # 任务 2: 14 类的「定位命中率」（任意 COCO 检测，IoU>0.5）
    hit = {i: [0, 0] for i in range(14)}
    for img, bs in gt.items():
        g = [b[1:] for b in bs]
        if not g:
            continue
        p = [[x for x in b[1:5]] for b in preds.get(img, [])]
        ious = iou_matrix(g, p) if p else np.zeros((len(g), 0))
        for k, b in enumerate(bs):
            i = int(b[0]); hit[i][1] += 1
            if ious.shape[1] and ious[k].max() >= 0.5:
                hit[i][0] += 1

    # 任务 3: cup 对桶面
    cup_hit, cup_tot = 0, 0
    for img, bs in gt.items():
        for b in bs:
            if int(b[0]) != 13:
                continue
            cup_tot += 1
            p = [x[1:5] for x in preds.get(img, []) if x[0] == COCO['cup']]
            if p and iou_matrix([b[1:]], p)[0].max() >= 0.5:
                cup_hit += 1

    res = dict(
        model='yolo11x.pt (COCO 80 classes, zero-shot)',
        bottle_ap50=round(ap50, 4), bottle_ap50_95=round(ap, 4),
        n_bottle_gt=sum(len(v) for v in gt_bottle.values()),
        n_test_images=len(gt),
        per_class_localization_hit={
            LABEL_NAMES[i]: (round(hit[i][0] / hit[i][1], 3) if hit[i][1] else None,
                             hit[i][0], hit[i][1]) for i in range(14)},
        cup_on_noodles_pail=dict(hit=cup_hit, total=cup_tot,
                                 rate=round(cup_hit / cup_tot, 3) if cup_tot else None),
    )
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, 'results.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
