#!/usr/bin/env python3
"""01 照片规范化 + 自动标注
作用:
  1. 把 data/photos/<类别>/ 下的照片规范化: HEIC->JPG, EXIF 旋转校正, 统一命名 <类别>_NNN.jpg
  2. 用 COCO 预训练的 yolo11s 自动画框, 生成 YOLO 格式标签 (类别编号 = 文件夹序号)
  3. 生成 data/classes.txt (类别列表, 全流程唯一顺序来源) 和 data/predefined_classes.txt (labelImg 用)
  4. 生成 data/review/<类别>_第N页.jpg 抽查图 (红框=自动标注结果)
用法: .venv/bin/python scripts/01_auto_label.py
"""
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = ROOT / "data" / "photos"
REVIEW = ROOT / "data" / "review"
CONF = 0.25          # 自动标注置信度下限
MIN_AREA = 0.015     # 框面积占图比例下限, 过滤远处过小目标
EXT = {".jpg", ".jpeg", ".png", ".heic", ".bmp", ".webp"}


def _center_hash(p, size=16):
    """中央区域(60%)的 4bit/通道 颜色哈希, 用于连拍去重"""
    im = Image.open(p).convert("RGB")
    w, h = im.size
    crop = im.crop((int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8))).resize((size, size))
    return bytes(v for px in crop.getdata() for v in (px[0] >> 4, px[1] >> 4, px[2] >> 4))


def _ts_from_name(p):
    """IMG20261223223048... -> datetime"""
    import re
    from datetime import datetime
    m = re.search(r"(\d{8})_?(\d{6})", p.stem)
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    return None


def dedup():
    """连拍近似重复剔除: 文件名时间戳差<=3s 且中央颜色哈希极相似"""
    for cdir in sorted(d for d in PHOTOS.iterdir() if d.is_dir()):
        imgs = sorted(p for p in cdir.rglob("*")
                      if p.is_file() and p.suffix.lower() in EXT)
        if len(imgs) < 2:
            continue
        ts = [_ts_from_name(p) for p in imgs]
        hashes = {p: _center_hash(p) for p in imgs}
        drop = set()
        for i, p in enumerate(imgs):
            if p in drop or ts[i] is None:
                continue
            for j in range(i + 1, min(i + 4, len(imgs))):
                q = imgs[j]
                if q in drop or ts[j] is None:
                    continue
                if abs((ts[i] - ts[j]).total_seconds()) > 3:
                    continue
                d = sum((a ^ b).bit_count() for a, b in zip(hashes[p], hashes[q]))
                if d <= 12:
                    drop.add(q)
        for p in drop:
            p.unlink()
        if drop:
            print(f"[去重] {cdir.name}: 删除 {len(drop)} 张连拍近似重复")


def normalize():
    for cdir in sorted(d for d in PHOTOS.iterdir() if d.is_dir()):
        files = sorted(f for f in cdir.rglob("*")
                       if f.is_file() and f.suffix.lower() in EXT)
        ok = 0
        for i, old in enumerate(files, 1):
            new = cdir / f"{cdir.name}_{i:03d}.jpg"
            if old == new:
                ok += 1
                continue
            if new.exists():  # 重跑保护, 避免覆盖
                new = cdir / f"{cdir.name}_{i:03d}x.jpg"
            try:
                im = Image.open(old)
                im = ImageOps.exif_transpose(im)
                if im.mode != "RGB":
                    im = im.convert("RGB")
                im.thumbnail((1600, 1600), Image.LANCZOS)  # 缩到最长边1600, 省内存且够标注用
                im.save(new, quality=90)
                im.close()
                old.unlink()
                ok += 1
            except Exception as e:
                print(f"  [警告] 无法读取 {old.name}: {e}")
        print(f"[规范化] {cdir.name}: {ok}/{len(files)} 张")


def make_review(cname, imgs, ci):
    sample = random.Random(0).sample(imgs, min(25, len(imgs)))
    COLS, TH = 5, 320
    for page, chunk_start in enumerate(range(0, len(sample), COLS * 5)):
        chunk = sample[chunk_start:chunk_start + COLS * 5]
        rows = (len(chunk) + COLS - 1) // COLS
        canvas = Image.new("RGB", (COLS * TH, rows * TH + 36), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), f"{cname} 抽查页{page+1} (红框=自动标注)", fill="black")
        for idx, p in enumerate(chunk):
            try:
                im = Image.open(p).convert("RGB")
            except Exception:
                continue
            im.thumbnail((TH - 12, TH - 12))
            sx, sy = im.width, im.height
            x0 = (idx % COLS) * TH + 6
            y0 = (idx // COLS) * TH + 42
            canvas.paste(im, (x0, y0))
            txt = p.with_suffix(".txt")
            if txt.exists():
                for ln in txt.read_text(encoding="utf-8").splitlines():
                    c, cx, cy, bw, bh = ln.split()
                    x1 = (float(cx) - float(bw) / 2) * sx
                    y1 = (float(cy) - float(bh) / 2) * sy
                    x2 = (float(cx) + float(bw) / 2) * sx
                    y2 = (float(cy) + float(bh) / 2) * sy
                    draw.rectangle([x0 + x1, y0 + y1, x0 + x2, y0 + y2], outline="red", width=3)
        REVIEW.mkdir(exist_ok=True)
        canvas.save(REVIEW / f"{cname}_第{page+1}页.jpg", quality=85)


def main():
    dedup()
    normalize()
    classes = sorted(d.name for d in PHOTOS.iterdir()
                     if d.is_dir() and any(f.suffix.lower() in EXT for f in d.rglob("*")))
    if not classes:
        sys.exit("data/photos/ 下没有任何照片, 先放照片再运行")
    (ROOT / "data" / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    (ROOT / "data" / "predefined_classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    wpath = ROOT / "models" / "yolo11s.pt"
    if not wpath.exists():
        print("[下载] yolo11s.pt (自动标注模型) ...")
        YOLO("yolo11s.pt")
        Path("yolo11s.pt").rename(wpath)
    model = YOLO(str(wpath))

    REVIEW.mkdir(exist_ok=True)
    for ci, cname in enumerate(classes):
        cdir = PHOTOS / cname
        imgs = sorted(cdir.glob("*.jpg"))
        if not imgs:
            print(f"[跳过] {cname}: 没有照片")
            continue
        CH = 32  # 分块流式推理, 防止原图全留在内存被 OOM 杀
        n_box = n_empty = 0
        for k in range(0, len(imgs), CH):
            chunk = imgs[k:k + CH]
            results = model.predict([str(p) for p in chunk], conf=CONF, device="cpu",
                                    verbose=False, stream=True)
            for p, r in zip(chunk, results):
                h, w = r.orig_shape
                lines = []
                for b in r.boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    if (x2 - x1) * (y2 - y1) / (w * h) < MIN_AREA:
                        continue
                    lines.append(f"{ci} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                                 f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                p.with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")
                n_box += len(lines)
                n_empty += not lines
            del results
        print(f"[标注] {cname}: {len(imgs)} 张, 共 {n_box} 个框, 未检出 {n_empty} 张")
        make_review(cname, imgs, ci)

    print(f"[完成] 类别: {classes}")
    print("[下一步] 1) 浏览 data/review/ 抽查图, 明显画错的框用 labelImg 改一下(可选)")
    print("          2) 运行 .venv/bin/python scripts/02_prep_dataset.py")


if __name__ == "__main__":
    main()
