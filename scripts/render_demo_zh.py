#!/usr/bin/env python3
"""用 best.pt 渲染中文标签的演示视频。

用法（在仓库根目录）：
    python3 scripts/render_demo_zh.py --source /path/to/raw_demo.mp4 --output demo/demo_zh.mp4

说明：
- 模型内部类别是英文；本脚本按 NAMES 映射成中文显示名。
- 用 SimHei 字体绘制中文，避免 Ultralytics 默认字体缺中文字形。
- 先写 mp4v 临时文件，再用 ffmpeg 转 H.264。
"""

import argparse
import os
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

NAMES = [
    "可口可乐",
    "雪碧",
    "果茶",
    "海之言",
    "农夫山泉（红）",
    "农夫山泉（绿）",
    "乐事薯片（红罐）",
    "乐事薯片（粉罐）",
]

COLORS = [
    (30, 80, 220),    # coke
    (0, 170, 170),    # sprite
    (230, 140, 0),    # tea
    (0, 120, 200),    # blue
    (220, 40, 40),    # red water
    (0, 160, 80),     # green water
    (230, 90, 20),    # red chip
    (210, 50, 150),   # pink chip
]

FONT_CANDIDATES = [
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def find_font():
    env = os.environ.get("DEMO_FONT")
    candidates = ([env] if env else []) + FONT_CANDIDATES
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    raise SystemExit(
        "找不到中文字体。请用 --font 指定，或设置环境变量 DEMO_FONT；"
        "Windows/WSL 可用 /mnt/c/Windows/Fonts/simhei.ttf，"
        "Linux 可安装 fonts-noto-cjk。"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/best.pt")
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", default="demo/demo_zh.mp4")
    ap.add_argument("--font", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--font-size", type=int, default=30)
    args = ap.parse_args()

    font_path = args.font or find_font()
    if not os.path.isfile(font_path):
        raise SystemExit(f"找不到中文字体: {font_path}")
    font = ImageFont.truetype(font_path, args.font_size)

    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"打不开视频: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tmp = "/tmp/_demo_zh_raw.mp4"
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit("VideoWriter 打不开，无法写临时视频")

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1

        results = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                                device=args.device, verbose=False)
        res = results[0]

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)

        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf, cls in zip(boxes, confs, clss):
                color = COLORS[cls % len(COLORS)]
                draw.rectangle([float(x1), float(y1), float(x2), float(y2)],
                               outline=color, width=3)
                label = f"{NAMES[cls]} {float(conf):.2f}"
                bbox = draw.textbbox((0, 0), label, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                ty = max(0, float(y1) - th - 8)
                draw.rectangle([float(x1), ty, float(x1) + tw + 10, ty + th + 8],
                               fill=color)
                draw.text((float(x1) + 5, ty + 3), label, font=font, fill=(255, 255, 255))

        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        if idx % 50 == 0 or idx == total:
            print(f"{idx}/{total}", flush=True)

    cap.release()
    writer.release()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", tmp, "-c:v", "libx264", "-crf", "22",
         "-preset", "veryfast", "-an", args.output],
        check=True,
    )
    os.remove(tmp)
    print("saved:", args.output)


if __name__ == "__main__":
    main()
