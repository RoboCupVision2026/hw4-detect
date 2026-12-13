#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""打开摄像头/视频，画框并在终端打印每个目标的像素坐标（8 类，含农夫山泉）。

用法：
    python code/detect_demo.py                     # 默认摄像头 0
    python code/detect_demo.py --source demo.mp4    # 视频文件
    python code/detect_demo.py --source demo.mp4 --save out.mp4 --no-show
    python code/detect_demo.py --weights best.pt

按 q 或 Esc 退出。
"""

import argparse
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 类别中文名（框上显示的名字）
CN_NAMES = {
    "water_qinling": "秦岭山泉",
    "water_cibao": "怡宝",
    "water_nongfu": "农夫山泉",
    "cola": "百事可乐",
    "milk": "认养一头牛",
    "yogurt": "纯甄酸奶",
    "shampoo": "洗发水",
    "thermos": "保温杯",
}

# 每个类别一个颜色（BGR）
COLORS = {
    "water_qinling": (255, 160, 0),
    "water_cibao": (0, 200, 0),
    "water_nongfu": (0, 80, 255),
    "cola": (0, 0, 255),
    "milk": (200, 200, 200),
    "yogurt": (255, 0, 180),
    "shampoo": (255, 120, 0),
    "thermos": (0, 220, 255),
}

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def load_font(size):
    if os.path.exists(FONT_PATH):
        return ImageFont.truetype(FONT_PATH, size)
    return ImageFont.load_default()


def iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, x2 - x1), max(0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def dedup_water(boxes, thr=0.5):
    """同一瓶水可能同时出 cibao/qinling/nongfu，保留置信度高的一个。"""
    water = {"water_qinling", "water_cibao", "water_nongfu"}
    kept = []
    for b in sorted(boxes, key=lambda x: -x[5]):
        if b[4] in water and any(k[4] in water and iou_xyxy(b, k) > thr for k in kept):
            continue
        kept.append(b)
    return kept


def draw_boxes(frame, boxes, names, font):
    """boxes: [(x1, y1, x2, y2, cls_name, conf), ...]，坐标是原图像素。"""
    if not boxes:
        return frame
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    W, H = pil.size
    th = font.size + 8
    placed = []
    for x1, y1, x2, y2, name, conf in boxes:
        color = COLORS.get(name, (0, 255, 0))
        color_rgb = (color[2], color[1], color[0])
        draw.rectangle([x1, y1, x2, y2], outline=color_rgb, width=max(3, frame.shape[1] // 240))
        label = f"{CN_NAMES.get(name, name)} {conf:.2f}"
        tw = draw.textlength(label, font=font)
        # 标签默认放在框上方；和已有标签重叠时逐行上移，贴顶后改放框下方
        tx = min(max(0, x1), W - tw - 12)
        ty = y1 - th
        while any(abs(ty - py) < th + 4 and tx < px + pw + 8 and px < tx + tw + 12
                  for py, px, pw in placed):
            ty -= th
        if ty < 0:
            ty = min(H - th, y2 + 2)
        placed.append((ty, tx, tw))
        draw.rectangle([tx, ty, tx + tw + 8, ty + th], fill=color_rgb)
        draw.text((tx + 4, ty + 2), label, font=font, fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "best.pt"))
    ap.add_argument("--source", default="0", help="摄像头编号或视频路径")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="0")
    ap.add_argument("--save", default="", help="保存带框图/视频的路径")
    ap.add_argument("--no-show", action="store_true", help="不打开窗口（只保存/打印）")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"打不开视频源：{args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    font = load_font(max(18, w // 36))

    writer = None
    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        writer = cv2.VideoWriter(
            args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h)
        )

    frame_id = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1

        res = model.predict(
            frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False
        )[0]

        boxes = []
        for b in res.boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
            name = model.names[int(b.cls)]
            conf = float(b.conf)
            boxes.append((x1, y1, x2, y2, name, conf))

        boxes = dedup_water(boxes)

        # 终端打印像素坐标
        if boxes:
            print(f"\n帧 {frame_id:05d}  ({w}x{h})", flush=True)
            for x1, y1, x2, y2, name, conf in boxes:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                print(
                    f"  {CN_NAMES.get(name, name):<6} conf={conf:.2f}  "
                    f"左上=({x1},{y1}) 右下=({x2},{y2}) 中心=({cx},{cy})",
                    flush=True,
                )

        vis = draw_boxes(frame, boxes, model.names, font)

        # 左上角显示帧率和帧号
        fps_now = frame_id / max(1e-6, time.time() - t0)
        cv2.putText(
            vis, f"frame {frame_id}  {fps_now:.1f} FPS", (10, 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA,
        )

        if writer is not None:
            writer.write(vis)

        if not args.no_show:
            show = vis
            if show.shape[1] > 720 or show.shape[0] > 1080:
                scale = min(720 / show.shape[1], 1080 / show.shape[0])
                show = cv2.resize(show, None, fx=scale, fy=scale)
            cv2.imshow("YOLO11 detect", show)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"\n处理完成：{frame_id} 帧，用时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
