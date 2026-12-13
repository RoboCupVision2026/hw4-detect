import argparse
import math
import subprocess
import sys
from collections import deque
from pathlib import Path

from project import ROOT, RUNS, TRAIN_RUNS, add_prediction_options, require_file


NAMES = {
    "nongfu_red": "农夫山泉", "cestbon": "怡宝", "coca_cola": "可口可乐",
    "sprite": "雪碧", "lays_wave": "乐事大波浪", "oishi_chips": "上好佳田园薯片",
    "shampoo": "洗发水", "body_wash": "沐浴露",
}
COLORS = ["#B41E32", "#006349", "#962153", "#39730B",
          "#924900", "#1752A0", "#006483", "#663498"]
# 两段提交素材使用同帧复测选出的尺寸，其他视频默认使用 768。
DEMO_SIZES = {
    "9066a71d00cbc646b65a20f20f0e0462": 896,
    "d6048e99222c1bd902664f0e73ee7c76": 832,
}


def choose_video():
    from tkinter import Tk, filedialog

    window = Tk()
    window.withdraw()
    try:
        return filedialog.askopenfilename(
            parent=window, title="选择要检测的原始视频",
            filetypes=[("视频文件", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("全部文件", "*.*")],
        )
    finally:
        window.destroy()


def overlap(first, second):
    x1, y1, x2, y2 = first[:4]
    a1, b1, a2, b2 = second[:4]
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    area_first = (x2 - x1) * (y2 - y1)
    area_second = (a2 - a1) * (b2 - b1)
    return intersection, area_first, area_second


def iou(first, second):
    intersection, area_first, area_second = overlap(first, second)
    return intersection / max(1, area_first + area_second - intersection)


def remove_duplicates(rows):
    # 过滤高度重合的框，以及包含两个独立物品框的低分大框。
    rows = sorted(rows, key=lambda row: row[4], reverse=True)
    kept = []
    for row in rows:
        if any(iou(row, other) >= 0.75 for other in kept):
            continue
        contained = []
        for other in kept:
            intersection, outer_area, inner_area = overlap(row, other)
            if intersection >= 0.90 * inner_area and outer_area >= 1.40 * inner_area:
                contained.append(other)
        if any(iou(a, b) < 0.15 for index, a in enumerate(contained) for b in contained[index + 1:]):
            continue
        kept.append(row)
    return kept


class ShortGapTracker:
    """在同类检测短暂消失后，用前后检测框补出中间的位置。"""

    def __init__(self, gap):
        self.gap = gap
        self.pending = deque()

    def add(self, frame, rows):
        matched = set()
        for row in rows:
            for distance, (_, earlier) in enumerate(reversed(self.pending), 1):
                candidates = [
                    (iou(row, previous), index, previous)
                    for index, (previous, tracked) in enumerate(earlier)
                    if not tracked and previous[5] == row[5] and (distance, index) not in matched
                ]
                if not candidates:
                    continue
                score, index, previous = max(candidates)
                if score < 0.60:
                    continue
                matched.add((distance, index))
                for step in range(1, distance):
                    _, middle = self.pending[-distance + step]
                    box = [previous[k] + (row[k] - previous[k]) * step / distance for k in range(4)]
                    if any(iou(box, other) >= 0.35 for other, _ in middle):
                        continue
                    # 使用两端较低的分数，画面上明确标记为跟踪。
                    middle.append(([*box, min(previous[4], row[4]), row[5]], True))
                break
        self.pending.append((frame, [(row, False) for row in rows]))
        if len(self.pending) > self.gap + 1:
            return self.pending.popleft()
        return None


def annotate(frame, detections, names, font):
    import numpy as np
    from PIL import Image, ImageDraw

    if not detections:
        return frame
    image = Image.fromarray(frame[:, :, ::-1])
    draw = ImageDraw.Draw(image)
    labels = []
    for row, tracked in sorted(detections, key=lambda item: (int(item[0][0]) // 20, item[0][5])):
        x, y, right, bottom = map(int, row[:4])
        score, cls = row[-2:]
        name = names[int(cls)]
        title = NAMES.get(name, name) if font else name
        color = COLORS[int(cls) % len(COLORS)]
        draw.rectangle((x, y, right, bottom), outline=color, width=max(2, min(image.size) // 220))
        suffix = (" 跟踪" if font else " track") if tracked else ""
        labels.append((x, y, right, bottom, color, f"{title} {score:.0%}{suffix}"))

    # 同框时尝试把相邻的文字错开，避免盖住另一件商品的名称。
    used = []
    for x, y, right, bottom, color, title in labels:
        l, t, r, b = draw.textbbox((0, 0), title, font=font)
        w, h = r - l + 16, b - t + 12
        step = h + 4
        positions = ((x, top) for top in
                     (y - step, y - 2 * step, bottom + 4, bottom + step + 4, y, bottom - h,
                      *sorted(range(0, image.height, step), key=lambda pos: abs(pos - y))))
        fitted = ((max(0, min(left, image.width - w)), top) for left, top in positions)
        left, top = next(((left, top) for left, top in fitted if 0 <= top <= image.height - h and all(
            left + w + 3 <= a or left >= c + 3 or top + h + 3 <= q or top >= d + 3
            for a, q, c, d in used
        )), (max(0, min(x, image.width - w)), max(0, min(y, image.height - h))))
        if top + h < y - 4 or top > bottom + 4:
            anchor = min(right, max(x, left + 10))
            draw.line((anchor, top + h if top < y else top, anchor, y if top < y else bottom),
                      fill=color, width=2)
        used.append((left, top, left + w, top + h))
        draw.rectangle(used[-1], fill=color)
        draw.text((left + 8 - l, top + 6 - t), title, font=font, fill="white")
    return np.asarray(image)[:, :, ::-1].copy()


def main():
    parser = argparse.ArgumentParser(description="给本地视频逐帧加上检测框、类别和置信度")
    parser.add_argument("video", nargs="?", type=Path, help="不填时弹窗选择视频")
    add_prediction_options(parser)
    parser.set_defaults(weights=TRAIN_RUNS / "daily8_v2" / "weights" / "best.pt",
                        conf=0.40, imgsz=None)
    parser.add_argument("--no-track", action="store_true", help="只显示每一帧的直接检测结果")
    args = parser.parse_args()
    source = args.video or choose_video()
    if not source:
        return
    video = require_file(parser, Path(source))
    if args.imgsz is None:
        args.imgsz = DEMO_SIZES.get(video.stem.lower(), 768)
    weights = require_file(parser, args.weights)
    print(f"视频：{video}\n模型：{weights}\n正在加载，请稍候……", flush=True)
    import cv2
    from PIL import ImageFont
    from ultralytics import YOLO

    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(video))
    writer = None
    count = 0
    folder = RUNS / "detect_video"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{video.stem}_demo_optimized.mp4"
    number = 1
    while output.exists():
        number += 1
        output = folder / f"{video.stem}_demo_optimized_{number}.mp4"
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise SystemExit("无法读取视频或帧率，请检查原视频。")
        height, width = frame.shape[:2]
        size = max(16, min(width, height) // 30)
        try:
            font = ImageFont.truetype("msyh.ttc", size)
        except OSError:
            font = None
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise SystemExit("无法创建 MP4，请检查输出目录和编码器。")
        tracker = ShortGapTracker(0 if args.no_track else min(6, round(0.15 * fps)))
        print(f"推理尺寸 {args.imgsz}，最低置信度 {args.conf:.0%}，最多补 {tracker.gap} 帧", flush=True)
        while ok:
            result = model.predict(frame, device=args.device, imgsz=args.imgsz,
                                   conf=args.conf, verbose=False, save=False)[0]
            detections = remove_duplicates(result.boxes.data.cpu().tolist())
            item = tracker.add(frame, detections)
            if item is not None:
                writer.write(annotate(*item, model.names, font))
            count += 1
            if count == 1 or count % 60 == 0:
                print(f"已处理 {count}/{total} 帧", flush=True)
            ok, frame = cap.read()
        for item in tracker.pending:
            writer.write(annotate(*item, model.names, font))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if total > 0 and count < total - 1:
        raise SystemExit(f"仅解码了 {count}/{total} 帧，请检查原视频。部分结果：{output}")
    print(f"已导出 {count} 帧，视频不含音频。\n保存位置：{output}")


if __name__ == "__main__":
    venv = ROOT / ".venv"
    python = venv / "Scripts" / "python.exe"
    if python.is_file() and Path(sys.prefix).resolve() != venv.resolve():
        raise SystemExit(subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]]))
    main()
