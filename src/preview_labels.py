"""preview_labels.py — 把数据集里的标签画到图上，生成可视化总览。

用法:
    python preview_labels.py                     # 默认看 train
    python preview_labels.py --split val
    python preview_labels.py --per-class 3 --out ../runs/label_preview.jpg
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

NAMES = {0: "red_water", 1: "green_water", 2: "cola", 3: "sprite",
         4: "shampoo", 5: "chips_original", 6: "chips_tomato",
         7: "iced_tea", 8: "jelly"}

COLORS = {0: (0, 200, 0), 1: (0, 255, 0), 2: (0, 0, 255), 3: (0, 200, 255),
          4: (255, 0, 0), 5: (0, 140, 255), 6: (255, 0, 180),
          7: (0, 100, 255), 8: (255, 200, 0)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="../dataset")
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--per-class", type=int, default=3)
    p.add_argument("--out", default="../runs/label_preview.jpg")
    return p.parse_args()


def draw(img_path, txt_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    lines = [ln.split() for ln in txt_path.read_text().splitlines() if ln.strip()]
    for parts in lines:
        if len(parts) != 5:
            continue
        c = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:]]
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        color = COLORS.get(c, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, NAMES.get(c, str(c)), (x1 + 3, max(y1 + 20, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return img, [int(p[0]) for p in lines if len(p) == 5]


def main():
    args = parse_args()
    dataset = Path(args.dataset).expanduser().resolve()
    img_dir = dataset / "images" / args.split
    lbl_dir = dataset / "labels" / args.split

    picks = {c: [] for c in NAMES}
    for txt in sorted(lbl_dir.glob("*.txt")):
        cls_list = [int(ln.split()[0]) for ln in txt.read_text().splitlines() if ln.strip()]
        for c in set(cls_list):
            if c in picks and len(picks[c]) < args.per_class:
                picks[c].append(txt.stem)
                break

    tiles = []
    for c in sorted(NAMES):
        row = []
        for stem in picks[c]:
            out = draw(img_dir / (stem + ".jpg"), lbl_dir / (stem + ".txt"))
            if out is None:
                continue
            img, _ = out
            row.append(cv2.resize(img, (250, 440)))
        while len(row) < args.per_class:
            row.append(np.zeros((440, 250, 3), np.uint8))
        tiles.append(np.hstack(row))

    if not tiles:
        print("没有可用标签")
        return
    sheet = np.vstack(tiles)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    print(f"已生成: {out}  尺寸 {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == "__main__":
    main()
