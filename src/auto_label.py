"""auto_label.py — 9 类自动预标注。

策略:
  - 瓶状类别（水/可乐/雪碧/冰红茶）: COCO bottle 检测 + 旋转兜底
  - 洗发水: 红色掩膜定位，失败再退回 bottle 检测
  - 果冻: 蓝色掩膜（画面下半区），失败再退回 cup/bowl
  - 薯片: bottle 检测优先，失败用橙色掩膜
  - 同框目录: 按亮度/颜色/位置给每个框分类
  - 单物体目录: 只取面积最大的一个框，避免背景瓶子误标

用法:
    python auto_label.py --dry-run
    python auto_label.py --overwrite --drop-empty
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BOTTLE_ID = 39
CUP_IDS = [39, 41, 45]

NAMES = {0: "red_water", 1: "green_water", 2: "cola", 3: "sprite",
         4: "shampoo", 5: "chips_original", 6: "chips_tomato",
         7: "iced_tea", 8: "jelly"}

SINGLE_RULES = [
    ("red_water", 0), ("green_water", 1), ("cola", 2), ("sprite", 3),
    ("shampoo", 4), ("chips_original", 5), ("chips_tomato", 6),
    ("iced_tea", 7), ("jelly", 8),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", default="../frames")
    p.add_argument("--model", default="../yolo11n.pt")
    p.add_argument("--conf", type=float, default=0.20)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--tta", type=int, default=8, choices=[0, 4, 8])
    p.add_argument("--out", default="", help="txt 输出根目录，留空=与图片同目录")
    p.add_argument("--only", default="")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--drop-empty", action="store_true",
                   help="把检测不到目标的帧移到 _empty 子目录（比例过高时不移动）")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


# ---------- 几何与掩膜 ----------

def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def suppress(boxes, scores, iou_thr=0.45, ios_thr=0.70):
    order = np.argsort(scores)[::-1]
    keep = []
    for i in order:
        bi, ai = boxes[i], _area(boxes[i])
        ok = True
        for j in keep:
            bj, aj = boxes[j], _area(boxes[j])
            inter = _inter(bi, bj)
            union = ai + aj - inter
            iou = inter / union if union > 0 else 0.0
            ios = inter / min(ai, aj) if min(ai, aj) > 0 else 0.0
            if iou > iou_thr or ios > ios_thr:
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


def rotate_bound(img, angle):
    h, w = img.shape[:2]
    cX, cY = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cX, cY), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nW / 2.0 - cX
    M[1, 2] += nH / 2.0 - cY
    return cv2.warpAffine(img, M, (nW, nH)), M


def map_box_back(box, M, w, h):
    x1, y1, x2, y2 = box
    pts = np.array([[x1, y1, 1], [x2, y1, 1],
                    [x2, y2, 1], [x1, y2, 1]], dtype=np.float32)
    p = pts @ cv2.invertAffineTransform(M).T
    xs = np.clip(p[:, 0], 0, w - 1)
    ys = np.clip(p[:, 1], 0, h - 1)
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def detect_once(model, img, conf, imgsz, angle, classes):
    h, w = img.shape[:2]
    src, M = (img, None) if angle == 0 else rotate_bound(img, angle)
    result = model.predict(src, conf=conf, imgsz=imgsz,
                           classes=classes, verbose=False)[0]
    boxes, scores = [], []
    if result.boxes is None:
        return boxes, scores
    for box in result.boxes:
        xyxy = box.xyxy[0].tolist()
        if M is not None:
            xyxy = map_box_back(xyxy, M, w, h)
        bw, bh = xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]
        if bw <= 1 or bh <= 1:
            continue
        if (bw * bh) / (w * h) < 0.005:
            continue
        if not (0.08 < bw / bh < 12):
            continue
        boxes.append(xyxy)
        scores.append(float(box.conf[0]))
    return boxes, scores


def detect_boxes(model, img, conf, imgsz, tta, classes):
    boxes, scores = detect_once(model, img, conf, imgsz, 0, classes)
    if not boxes and tta:
        angles = {4: [90, 180, 270],
                  8: [45, 90, 135, 180, 225, 270, 315]}[tta]
        for ang in angles:
            b, s = detect_once(model, img, conf, imgsz, ang, classes)
            boxes += b
            scores += s
    if not boxes:
        return []
    keep = suppress(boxes, scores)
    return [(boxes[i], scores[i]) for i in keep]


def color_box(img, kind):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if kind == "red":
        m = cv2.inRange(hsv, (0, 120, 50), (10, 255, 255))
        m |= cv2.inRange(hsv, (170, 120, 50), (180, 255, 255))
    elif kind == "blue":
        m = cv2.inRange(hsv, (90, 80, 70), (130, 255, 255))
    elif kind == "orange":
        m = cv2.inRange(hsv, (8, 150, 140), (32, 255, 255))
    else:
        return None

    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    h, w = img.shape[:2]
    if kind == "blue":          # 果冻只在下半区找，避开背景蓝瓶
        m[:int(0.30 * h), :] = 0

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.006 * w * h:
        return None
    x, y, bw, bh = cv2.boundingRect(c)
    return [float(x), float(y), float(x + bw), float(y + bh)]


# ---------- 外观判别 ----------

def liquid_brightness(img, box):
    x1, y1, x2, y2 = map(int, box)
    h, w = img.shape[:2]
    yA = int(y1 + 0.45 * (y2 - y1))
    xA = int(x1 + 0.25 * (x2 - x1))
    xB = int(x2 - 0.25 * (x2 - x1))
    roi = img[max(yA, 0):min(y2, h), max(xA, 0):min(xB, w)]
    if roi.size == 0:
        return 255.0
    return float(np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)))


def liquid_amber(img, box):
    """冰红茶偏琥珀色（R 明显大于 B），清水/绿水不明显。"""
    x1, y1, x2, y2 = map(int, box)
    h, w = img.shape[:2]
    yA = int(y1 + 0.40 * (y2 - y1))
    roi = img[max(yA, 0):min(y2, h), max(x1, 0):min(x2, w)]
    if roi.size == 0:
        return 0.0
    b, g, r = [float(v) for v in roi.reshape(-1, 3).mean(axis=0)]
    return r - b


def appearance(img, box):
    """返回 (灰度中位数, 琥珀度, 绿色像素占比)。"""
    x1, y1, x2, y2 = map(int, box)
    roi = img[max(y1, 0):y2, max(x1, 0):x2]
    if roi.size == 0:
        return 255.0, 0.0, 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = float(np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)))
    amber = float(roi.reshape(-1, 3).mean(axis=0)[2] - roi.reshape(-1, 3).mean(axis=0)[0])
    green = float(((hsv[:, :, 0] > 35) & (hsv[:, :, 0] < 85)
                   & (hsv[:, :, 1] > 90)).mean())
    return gray, amber, green


# ---------- 同框规则 ----------

def pick_pair(name):
    if "red_water" in name and "green_water" in name:
        return "two_waters"
    if "red_water" in name and "cola" in name:
        return "water_cola"
    if "sprite" in name and "green_water" in name:
        return "sprite_water"
    if "green_water" in name and "iced_tea" in name:
        return "water_tea"
    if "cola" in name and "jelly" in name:
        return "cola_jelly"
    if "iced_tea" in name and "chips" in name:
        return "tea_chips"
    return ""


def handle_pair(kind, model, img, args):
    h, w = img.shape[:2]
    out = []
    boxes = detect_boxes(model, img, args.conf, args.imgsz, args.tta, [BOTTLE_ID])
    boxes = [b for b, _ in boxes]
    boxes.sort(key=_area, reverse=True)

    if kind == "two_waters":
        for b in boxes[:2]:
            _, _, green = appearance(img, b)
            out.append((1 if green > 0.06 else 0, b))
    elif kind == "water_cola":
        for b in boxes[:2]:
            _, amber, _ = appearance(img, b)
            out.append((2 if amber > 10 else 0, b))
    elif kind == "sprite_water":
        for b in boxes[:2]:
            _, _, green = appearance(img, b)
            out.append((3 if green > 0.30 else 1, b))
    elif kind == "water_tea":
        for b in boxes[:2]:
            _, amber, _ = appearance(img, b)
            out.append((7 if amber > 0 else 1, b))
    elif kind == "cola_jelly":
        if boxes:
            out.append((2, boxes[0]))
        jb = color_box(img, "blue")
        if jb:
            out.append((8, jb))
    elif kind == "tea_chips":
        if boxes:
            out.append((7, boxes[0]))
        cb = color_box(img, "orange")
        if cb:
            out.append((5, cb))
    return out


# ---------- 单物体 ----------

def handle_single(cls, model, img, args):
    if cls in (0, 1, 2, 3, 7):
        dets = detect_boxes(model, img, args.conf, args.imgsz, args.tta, [BOTTLE_ID])
        if dets:
            return max(dets, key=lambda d: _area(d[0]))[0]
        return None

    if cls == 4:
        b = color_box(img, "red")
        if b:
            return b
        dets = detect_boxes(model, img, args.conf, args.imgsz, args.tta, CUP_IDS)
        return max(dets, key=lambda d: _area(d[0]))[0] if dets else None

    if cls == 8:
        b = color_box(img, "blue")
        if b:
            return b
        dets = detect_boxes(model, img, args.conf, args.imgsz, args.tta, CUP_IDS)
        return max(dets, key=lambda d: _area(d[0]))[0] if dets else None

    # 薯片
    dets = detect_boxes(model, img, args.conf, args.imgsz, args.tta, [BOTTLE_ID])
    if dets:
        return max(dets, key=lambda d: _area(d[0]))[0]
    return color_box(img, "orange")


def folder_class(name):
    for key, cid in SINGLE_RULES:
        if name.startswith(key):
            return cid
    return -1


def to_line(cls, box, w, h):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main():
    args = parse_args()
    root = Path(args.frames).expanduser().resolve()
    out_root = Path(args.out).expanduser().resolve() if args.out else None
    model = YOLO(args.model)

    total_img = total_box = 0
    for folder in sorted(d for d in root.iterdir()
                         if d.is_dir() and not d.name.startswith("_")):
        if args.only and args.only not in folder.name:
            continue
        images = sorted(folder.glob("*.jpg"))
        if not images:
            continue

        is_bg = "background" in folder.name
        pair_kind = pick_pair(folder.name) if "pair" in folder.name else ""
        cls = folder_class(folder.name)

        dst_dir = (out_root / folder.name) if out_root else folder
        if not args.dry_run:
            dst_dir.mkdir(parents=True, exist_ok=True)

        labeled = empty = boxes_n = 0
        empty_files = []

        for img_path in images:
            txt_path = dst_dir / (img_path.stem + ".txt")
            if txt_path.exists() and not args.overwrite and out_root is None:
                continue

            lines = []
            if not is_bg:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h, w = img.shape[:2]

                if pair_kind:
                    items = handle_pair(pair_kind, model, img, args)
                else:
                    b = handle_single(cls, model, img, args)
                    items = [(cls, b)] if b else []

                for c, b in items:
                    lines.append(to_line(c, b, w, h))

            if not args.dry_run:
                txt_path.write_text("\n".join(lines) + ("\n" if lines else ""))

            labeled += 1
            boxes_n += len(lines)
            if not lines:
                empty += 1
                empty_files.append(img_path)

        total_img += labeled
        total_box += boxes_n

        note = "  [负样本]" if is_bg else ""
        if not is_bg and labeled and empty / labeled > 0.7:
            note = "  [警告: 多数帧没检出]"

        print(f"{folder.name:<40s} 图片 {len(images):4d}  出框 {boxes_n:4d}  "
              f"空 {empty:3d}{note}")

        if args.drop_empty and not is_bg and empty_files and empty / labeled <= 0.5:
            if args.dry_run:
                print(f"    (dry-run) 会移动 {len(empty_files)} 张空帧到 _empty")
            else:
                dst = folder / "_empty"
                dst.mkdir(exist_ok=True)
                for p in empty_files:
                    shutil.move(str(p), str(dst / p.name))

    print(f"\n[汇总] 图片 {total_img}，框 {total_box}")
    if args.dry_run:
        print("dry-run：没有写任何 txt。")


if __name__ == "__main__":
    main()
