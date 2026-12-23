"""YOLO11 实时检测演示：窗口画框 + 终端打印像素坐标。

用法:
    python infer.py --source 0                      # 摄像头
    python infer.py --source ../raw/test.mp4        # 视频文件
    python infer.py --source ../raw/test.mp4 --save ../runs/demo.mp4
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# 显示用名称：区分品牌或口味，便于演示时看清具体款式
DISPLAY = {
    "red_water": "农夫山泉红瓶",
    "green_water": "绿瓶水",
    "cola": "可口可乐",
    "sprite": "雪碧",
    "shampoo": "沙宣洗发水",
    "chips_original": "乐事原味",
    "chips_tomato": "乐事番茄",
    "iced_tea": "冰红茶",
}

# 分类别置信度阈值：容易混淆的类要求更高分才输出
PER_CLASS_CONF = {
    "cola": 0.45,
    "red_water": 0.40,
    "green_water": 0.40,
    "chips_original": 0.45,
    "chips_tomato": 0.50,
    "shampoo": 0.30,
}

_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
_FONT = ImageFont.truetype(_FONT_PATH, 22) if Path(_FONT_PATH).exists() else None
_LABEL_CACHE = {}


def draw_label(frame, text, x, y, bgr=(0, 220, 120)):
    """画带深色底的文字标签，支持中文；同一文本只渲染一次。"""
    if _FONT is None:
        cv2.putText(frame, text, (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, bgr, 2)
        return
    patch = _LABEL_CACHE.get(text)
    if patch is None:
        bbox = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=_FONT)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        img = Image.new("RGBA", (tw + 10, th + 10), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, tw + 9, th + 9], fill=(0, 0, 0, 185))
        d.text((5 - bbox[0], 5 - bbox[1]), text, font=_FONT,
               fill=(255, 255, 255, 255))
        patch = np.array(img)
        _LABEL_CACHE[text] = patch
    h, w = patch.shape[:2]
    x0, y0 = max(0, x), max(0, y - h)
    x1, y1 = min(frame.shape[1], x0 + w), min(frame.shape[0], y0 + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = patch[:y1 - y0, :x1 - x0]
    alpha = sub[..., 3:4].astype(np.float32) / 255.0
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (sub[..., :3] * alpha + roi * (1 - alpha)).astype(np.uint8)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",
                   default="../weights/best.pt",
                   help="权重路径")
    p.add_argument("--source", default="0", help="0=摄像头，或视频/图片路径")
    p.add_argument("--conf", type=float, default=0.30, help="置信度阈值")
    p.add_argument("--iou", type=float, default=0.45, help="NMS 的 IoU 阈值")
    p.add_argument("--imgsz", type=int, default=960, help="推理分辨率")
    p.add_argument("--print-interval", type=float, default=0.5,
                   help="终端打印间隔（秒）")
    p.add_argument("--save", default="", help="保存结果视频的路径，留空不保存")
    p.add_argument("--show", type=int, default=1, help="1=显示窗口，0=不显示")
    p.add_argument("--no-track", action="store_true",
                   help="关闭跟踪，退化为逐帧独立检测")
    p.add_argument("--smooth", type=float, default=0.6,
                   help="框平滑系数，越大越稳但越滞后，0 表示不平滑")
    return p.parse_args()


def open_source(src):
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"无法打开输入源: {src}")
    return cap


def main():
    args = parse_args()

    model = YOLO(args.model)
    names = model.names

    cap = open_source(args.source)
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[info] 输入={args.source}  分辨率={w}x{h}  源FPS={fps_src:.1f}")

    writer = None
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h)
        )
        print(f"[info] 结果将保存到 {args.save}")

    last_print = 0.0
    t_prev = time.time()
    boxes_smooth = {}
    floor_conf = min(args.conf, 0.2)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if args.no_track:
            result = model.predict(
                frame, conf=floor_conf, iou=args.iou,
                imgsz=args.imgsz, verbose=False,
            )[0]
            ids = None
        else:
            result = model.track(
                frame, persist=True, conf=floor_conf, iou=args.iou,
                imgsz=args.imgsz, tracker="bytetrack.yaml", verbose=False,
            )[0]
            ids = result.boxes.id

        now = time.time()
        fps = 1.0 / max(now - t_prev, 1e-6)
        t_prev = now

        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = names[cls_id]
            if conf < PER_CLASS_CONF.get(name, args.conf):
                continue

            xyxy = box.xyxy[0].cpu().numpy().astype(np.float32)
            tid = int(ids[i]) if ids is not None else None
            if tid is not None and args.smooth > 0:
                prev = boxes_smooth.get(tid)
                if prev is not None:
                    xyxy = args.smooth * prev + (1 - args.smooth) * xyxy
                boxes_smooth[tid] = xyxy

            x1, y1, x2, y2 = map(int, xyxy.tolist())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 120), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
            label = f"{DISPLAY.get(name, name)} {conf:.2f}"
            draw_label(frame, label, x1, y1)

            if now - last_print >= args.print_interval:
                print(f"{label:<20s} center=({cx:4d},{cy:4d}) "
                      f"box=({x1},{y1},{x2},{y2})")

        if now - last_print >= args.print_interval:
            last_print = now

        cv2.putText(frame, f"FPS {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        if writer is not None:
            writer.write(frame)

        if args.show:
            cv2.imshow("YOLO11 detection (ESC to quit)", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("[info] 结束")


if __name__ == "__main__":
    main()
