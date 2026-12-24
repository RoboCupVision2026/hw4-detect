#!/usr/bin/env python3
"""02 数据集整理: 划分训练/验证集 + 缩图 + 生成 data/dataset.yaml
   - 只保留有标签的照片 (自动标注没检出的会被剔除并报告)
   - 图片最长边缩到 1024 (加快 CPU 训练时的磁盘读取)
   - 每类 85/15 划分, 固定随机种子可复现
用法: .venv/bin/python scripts/02_prep_dataset.py [验证比例=0.15]
"""
import random
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = ROOT / "data" / "photos"
DATASET = ROOT / "data" / "dataset"
MAX_SIDE = 1024
BLUR_THRESH = 45.0   # 拉普拉斯方差下限, 低于视为模糊照片剔除


def blur_score(im):
    """拉普拉斯方差模糊度: 越清晰值越大"""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    h, w = g.shape[:2]
    f = 512.0 / max(h, w)
    if f < 1.0:
        g = cv2.resize(g, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def main():
    classes = (ROOT / "data" / "classes.txt").read_text(encoding="utf-8").split()
    if not classes:
        sys.exit("data/classes.txt 不存在, 先运行 01_auto_label.py")
    val_r = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
    random.seed(42)

    if DATASET.exists():
        shutil.rmtree(DATASET)
    for split in ("train", "val"):
        (DATASET / "images" / split).mkdir(parents=True)
        (DATASET / "labels" / split).mkdir(parents=True)

    total, skipped, blur_skipped = 0, [], []
    for ci, cname in enumerate(classes):
        cdir = PHOTOS / cname
        imgs = [p for p in sorted(cdir.glob("*.jpg"))
                if p.with_suffix(".txt").read_text(encoding="utf-8").strip()]
        if 0 < len(imgs) < 5:
            print(f"[警告] {cname}: 有效照片只有 {len(imgs)} 张, 太少, 训练效果会差")
        no_lab = [p.name for p in sorted(cdir.glob("*.jpg")) if p not in imgs]
        if no_lab:
            skipped.append((cname, no_lab))
        # 模糊照片剔除
        scores = {}
        for p in imgs:
            raw = cv2.imread(str(p))
            scores[p] = blur_score(raw) if raw is not None else 1e9
        blur = [p for p in imgs if scores[p] < BLUR_THRESH]
        if blur:
            print(f"  {cname}: 剔除模糊照片 {len(blur)} 张 (模糊度中位数 {sorted(scores.values())[len(scores)//2]:.0f})")
            blur_skipped.append((cname, blur))
            imgs = [p for p in imgs if p not in set(blur)]
        random.shuffle(imgs)
        nv = max(1, int(len(imgs) * val_r))
        val, tr = imgs[:nv], imgs[nv:]
        for split, ps in (("train", tr), ("val", val)):
            for p in ps:
                im = cv2.imread(str(p))
                if im is None:
                    print(f"[警告] 读图失败: {p}")
                    continue
                h, w = im.shape[:2]
                f = min(1.0, MAX_SIDE / max(h, w))
                if f < 1.0:
                    im = cv2.resize(im, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
                out = DATASET / "images" / split / f"{ci:02d}_{p.stem}.jpg"
                cv2.imwrite(str(out), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                # 标签是归一化坐标, 等比缩放后不用改
                (DATASET / "labels" / split / out.with_suffix(".txt").name).write_text(
                    p.with_suffix(".txt").read_text(encoding="utf-8"), encoding="utf-8")
                total += 1
        print(f"  {cname}: 训练 {len(tr)} / 验证 {len(val)}")

    yaml = (ROOT / "data" / "dataset.yaml")
    yaml.write_text(
        f"path: {DATASET}\ntrain: images/train\nval: images/val\nnc: {len(classes)}\nnames:\n" +
        "\n".join(f"  {i}: {c}" for i, c in enumerate(classes)) + "\n",
        encoding="utf-8")

    print(f"[完成] 共 {total} 张 -> {DATASET}")
    if skipped:
        print("[未检出被剔除] (想救回就补拍或用 labelImg 手动画框):")
        for cname, names in skipped:
            print(f"  {cname}: {len(names)} 张: {', '.join(names[:8])}{' ...' if len(names) > 8 else ''}")
    if blur_skipped:
        print(f"[模糊被剔除] 共 {sum(len(b) for _, b in blur_skipped)} 张: " +
              ", ".join(f"{cname} {len(b)}张" for cname, b in blur_skipped))
    print("[下一步] 运行 .venv/bin/python scripts/03_train.py (默认 120 epochs, 可加参数)")


if __name__ == "__main__":
    main()
