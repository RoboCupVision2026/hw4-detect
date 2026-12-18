# -*- coding: utf-8 -*-
"""YOLO11 实时检测矿泉水瓶 / 多口味巧克力，窗口显示检测框并打印像素坐标。"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

WINDOW_NAME = "YOLO11 Multi-class Detection"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = [(0, 200, 0), (255, 120, 0), (0, 0, 255)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLO11 矿泉水瓶 / 巧克力多类别实时检测")
    parser.add_argument("--weights", type=Path,
                        default=Path("lastqqqqqqq.pt"),
                        help="训练得到的权重路径")
    parser.add_argument("--source", default="0",
                        help="摄像头编号（如 0）或视频 / 图片路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.25, help="NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="推理输入尺寸")
    parser.add_argument("--device", default="auto", help="auto / cpu / 0")
    parser.add_argument("--print-every", type=int, default=1,
                        help="每多少帧打印一次坐标，默认每帧")
    parser.add_argument("--no-show", action="store_true",
                        help="不打开窗口，仅打印坐标（适合无显示器环境）")
    parser.add_argument("--save", type=Path, default=None,
                        help="保存标注后的视频或图片路径")
    return parser.parse_args()


def read_image(path: Path) -> np.ndarray | None:
    """使用 imdecode 读取图片，兼容中文路径。"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise SystemExit(f"图片写入失败：{path}")
    path.write_bytes(encoded.tobytes())


def print_detections(frame_id: int, names: dict, detections: list) -> None:
    """在终端打印每个目标的类别、置信度和像素坐标。"""
    if not detections:
        print(f"[frame {frame_id:06d}] 未检测到目标")
        return
    for order, (class_id, score, x1, y1, x2, y2, cx, cy, width, height) in enumerate(
            detections, start=1):
        name = names.get(class_id, str(class_id))
        print(
            f"[frame {frame_id:06d}] #{order} {name:<13} "
            f"conf={score:.2f} "
            f"bbox=({x1},{y1})-({x2},{y2}) "
            f"center=({cx},{cy}) size=({width}x{height})")


def annotate(frame: np.ndarray, detections: list, names: dict) -> np.ndarray:
    """绘制检测框、类别标签和中心点。"""
    for class_id, score, x1, y1, x2, y2, cx, cy, _, _ in detections:
        color = COLORS[class_id % len(COLORS)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (cx, cy), 3, color, -1)
        label = f"{names.get(class_id, class_id)} {score:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(y1 - text_height - baseline - 4, 0)
        cv2.rectangle(frame, (x1, top),
                      (x1 + text_width + 2, top + text_height + baseline + 4),
                      color, -1)
        cv2.putText(frame, label, (x1 + 1, top + text_height + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return frame


def detect_predictions(model: YOLO, frame: np.ndarray,
                       args: argparse.Namespace) -> list:
    """推理单帧，返回按像素坐标整理好的检测结果。"""
    result = model.predict(
        frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
        device=args.device, verbose=False)[0]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    coordinates = boxes.xyxy.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    scores = boxes.conf.cpu().numpy()
    detections = []
    for (x1, y1, x2, y2), class_id, score in zip(coordinates, classes, scores):
        left, top, right, bottom = (int(x1), int(y1), int(x2), int(y2))
        detections.append((
            int(class_id), float(score),
            left, top, right, bottom,
            (left + right) // 2, (top + bottom) // 2,
            right - left, bottom - top))
    return detections


def run_video(model: YOLO, capture: cv2.VideoCapture,
              args: argparse.Namespace, names: dict) -> None:
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 1 or fps > 240:
        fps = 25.0
    writer = None
    frame_id = 0
    previous = time.perf_counter()
    smoothed_fps = 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            detections = detect_predictions(model, frame, args)
            if frame_id % args.print_every == 0:
                print_detections(frame_id, names, detections)

            now = time.perf_counter()
            instant = 1.0 / max(now - previous, 1e-6)
            smoothed_fps = instant if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instant
            previous = now
            annotate(frame, detections, names)
            cv2.putText(frame, f"FPS {smoothed_fps:.1f}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
                        cv2.LINE_AA)

            if args.save is not None:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(args.save),
                        cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                writer.write(frame)

            if not args.no_show:
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
            frame_id += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()


def run_image(model: YOLO, image: np.ndarray,
              args: argparse.Namespace, names: dict) -> None:
    detections = detect_predictions(model, image, args)
    print_detections(0, names, detections)
    annotate(image, detections, names)
    if args.save is not None:
        write_image(args.save, image)
        print(f"标注结果已保存：{args.save}")
    if not args.no_show:
        cv2.imshow(WINDOW_NAME, image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    if args.print_every < 1:
        raise SystemExit("--print-every 必须大于 0")
    if not args.weights.exists():
        raise SystemExit(
            f"找不到权重文件：{args.weights}\n请先运行 train.py 训练模型。")

    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    args.device = device

    model = YOLO(str(args.weights))
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    print(f"权重：{args.weights}")
    print(f"类别：{names}")
    print(f"设备：{device}，按 q 或 ESC 退出窗口")

    source = args.source
    if Path(source).suffix.lower() in IMAGE_SUFFIXES:
        image = read_image(Path(source))
        if image is None:
            raise SystemExit(f"无法读取图片：{source}")
        run_image(model, image, args, names)
        return

    if source.isdigit():
        capture = cv2.VideoCapture(int(source))
        source_name = f"摄像头 {source}"
    else:
        capture = cv2.VideoCapture(source)
        source_name = source
    if not capture.isOpened():
        raise SystemExit(f"无法打开视频源：{source_name}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    print(f"视频源：{source_name}，分辨率：{width}x{height}")
    run_video(model, capture, args, names)


if __name__ == "__main__":
    main()
