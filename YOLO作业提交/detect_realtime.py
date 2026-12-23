# -*- coding: utf-8 -*-
"""
YOLO11 实时目标检测演示（作业核心脚本）

功能：
    1. 读取视频文件或摄像头，逐帧做 YOLO 检测；
    2. 在窗口里实时显示带检测框的画面（中文标签）；
    3. 在终端实时打印每个目标的「类别 + 中心像素坐标 + 置信度」（原图像素坐标）。

用法示例：
    python detect_realtime.py --source 0                      # 摄像头
    python detect_realtime.py --source demo.mp4               # 视频文件
    python detect_realtime.py --source demo.mp4 --imgsz 416   # 更快

按 q 或 ESC 退出窗口。
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# 不同类别用不同颜色（超出后循环）
PALETTE = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 255), (255, 128, 0),
]

# 中文字体
FONT_PATH = None
for _p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
           "C:/Windows/Fonts/simsun.ttc"):
    if os.path.exists(_p):
        FONT_PATH = _p
        break
FONT = ImageFont.truetype(FONT_PATH, 22) if FONT_PATH else ImageFont.load_default()


def draw_label(frame, text, pos, color):
    """在 frame(BGR, 显示尺寸) 上画中文标签（带底色）。"""
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    x, y = pos
    bbox = d.textbbox((x, y), text, font=FONT)
    pad = 3
    d.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
                fill=color)
    d.text((x, y), text, font=FONT, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description="YOLO11 实时检测：窗口显示 + 终端打印像素坐标")
    parser.add_argument("--model", default="best.pt", help="模型权重文件（默认 best.pt）")
    parser.add_argument("--source", default="0", help="输入源：摄像头编号 0，或视频文件路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值（默认 0.25）")
    parser.add_argument("--imgsz", type=int, default=640, help="推理输入尺寸（默认 640）")
    parser.add_argument("--display-width", type=int, default=1280,
                        help="显示窗口的最大宽度（默认 1280；0=不缩放）")
    args = parser.parse_args()

    model = YOLO(args.model)
    names = model.names  # {0: '矿泉水_怡宝绿瓶', 1: '矿泉水_农夫山泉红瓶', ...}

    source = args.source
    if source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[错误] 无法打开输入源: {args.source}")
        return

    print("运行中…… 按 q 或 ESC 退出窗口。")
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频结束。")
            break
        frame_idx += 1

        # 原图推理；打印坐标用原图像素坐标
        results = model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                                device="cpu", verbose=False)
        dets = results[0].boxes
        oh, ow = frame.shape[:2]

        # 显示画面：缩到 display_width 宽再画框/文字，字号才清楚
        disp = frame
        scale = 1.0
        if args.display_width and ow > args.display_width:
            scale = args.display_width / ow
            disp = cv2.resize(frame, (args.display_width, int(oh * scale)),
                              interpolation=cv2.INTER_AREA)
        lw = max(2, int(round(3 * max(scale, 0.5))))

        print(f"--- 第 {frame_idx} 帧 ---")
        for box in dets:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            name = names.get(cls, str(cls))
            # 原图像素坐标（打印用）
            cx = int(round((x1 + x2) / 2))
            cy = int(round((y1 + y2) / 2))

            color = PALETTE[cls % len(PALETTE)]
            # 显示坐标（缩放后）
            dx1, dy1 = int(x1 * scale), int(y1 * scale)
            dx2, dy2 = int(x2 * scale), int(y2 * scale)
            cv2.rectangle(disp, (dx1, dy1), (dx2, dy2), color, lw)
            cv2.circle(disp, (int(cx * scale), int(cy * scale)), 5, color, -1)
            disp = draw_label(disp, f"{name} {conf:.2f}",
                              (dx1, max(2, dy1 - 30)), color)

            # 终端实时打印（原图像素坐标）
            print(f"  [{name}] 中心像素坐标=({cx}, {cy})  置信度={conf:.2f}")

        if len(dets) == 0:
            print("  （本帧未检测到目标）")

        cv2.imshow("YOLO11 实时检测 (按 q 退出)", disp)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
