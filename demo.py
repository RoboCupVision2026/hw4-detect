#!/usr/bin/env python3
"""把本地视频逐帧送入自己的检测模型，导出带中文名称和置信度的静音 MP4。"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile


COLORS = ("#006787", "#174CA9", "#BC233E", "#016E58", "#8543A5",
          "#964200", "#A42277", "#765600", "#2D6A1E", "#4348AD", "#923121")


def display_names(model_names):
    keys, raw = (json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
                 for filename in ("keys.json", "classes.json"))
    for array in (keys, raw):
        if (not isinstance(array, list) or not array
                or not all(isinstance(x, str) and x.strip() for x in array)
                or len(set(x.strip() for x in array)) != len(array)):
            raise ValueError("keys.json 和 classes.json 必须分别列出不重复的非空名称。")
    if len(raw) != len(keys):
        raise ValueError("keys.json 与 classes.json 的类别数量须相同。")
    lookup = dict(zip(keys, raw))
    entries = model_names.items() if isinstance(model_names, dict) else enumerate(model_names)
    names = {}
    for i, key in entries:
        if key not in lookup:
            raise ValueError(f"权重含未知类别 {key!r}。请使用本作业训练的 best.pt。")
        names[int(i)] = lookup[key].strip()
    print("权重中的类别", names)
    return names


def get_font(path, width, height, names):
    from PIL import ImageFont
    if not path:
        for candidate in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                          "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                          "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                          "C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc"):
            if Path(candidate).is_file():
                path = Path(candidate)
                break
    if not path or not path.is_file():
        raise ValueError("找不到中文字体。Ubuntu 可安装 fonts-noto-cjk，或用 --font 路径 指定。")
    index = 2 if path.match("NotoSansCJK-*.ttc") else 0
    size = max(15, round(min(width, height) / 32))
    while size >= 10:
        font = ImageFont.truetype(str(path), size, index=index)
        if all(font.getbbox(f"{name} 0.99")[2] + size <= width for name in names.values()):
            return font
        size -= 1
    raise ValueError("名称太长，建议缩短 classes.json 中的品牌名或使用更宽的视频。")


def position(box, tw, th, width, height, placed):
    """在框边选择与已有标签重叠面积最小的位置。"""
    left, top, right, bottom = box
    candidates = []
    for y in (top - th, top, bottom, bottom - th):
        y = max(0, min(height - th, y))
        for x in (left, right - tw, (left + right - tw) // 2):
            x = max(0, min(width - tw, x))
            overlap = sum(max(0, min(x + tw, r) - max(x, l)) *
                          max(0, min(y + th, b) - max(y, t)) for l, t, r, b in placed)
            rect = (x, y, x + tw, y + th)
            if not overlap:
                return rect
            candidates.append((overlap, rect))
    return min(candidates)[1]


def draw_boxes(image, detections, names, font):
    from PIL import ImageDraw
    painter = ImageDraw.Draw(image)
    width, height = image.size
    line = max(2, round(font.size / 9))
    pad = max(3, font.size // 5)
    labels = []
    for x1, y1, x2, y2, conf, category in detections:
        cls = int(category)
        color = COLORS[cls % len(COLORS)]
        box = (max(0, round(x1)), max(0, round(y1)),
               min(width - 1, round(x2)), min(height - 1, round(y2)))
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        painter.rectangle(box, outline=color, width=line)
        labels.append((box, f"{names[cls]} {conf:.2f}", color))

    placed = []
    for box, text, color in sorted(labels):
        l, t, r, b = font.getbbox(text)
        rect = position(box, r - l + 2 * pad, b - t + 2 * pad, width, height, placed)
        placed.append(rect)
        painter.rectangle((rect[0], rect[1], rect[2] - 1, rect[3] - 1), fill=color)
        painter.text((rect[0] + pad - l, rect[1] + pad - t), text, font=font, fill="white")


def ffmpeg_path():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        if path := shutil.which("ffmpeg"):
            return path
        raise RuntimeError("请先运行 python3 -m pip install imageio-ffmpeg。") from None


def render(args):
    import cv2
    from PIL import Image
    from ultralytics import YOLO

    ffmpeg = ffmpeg_path()
    model = YOLO(str(args.weights))
    names = display_names(model.names)
    cap = cv2.VideoCapture(str(args.video))
    try:
        # 使用手机视频的旋转元数据，以解码出的第一帧为准。
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        ok, frame = cap.read()
        if not ok:
            raise ValueError("无法读取视频，建议用手机导出标准 H.264 MP4 再试。")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
            print("无法获取帧率，按每秒 30 帧导出。")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        h, w = frame.shape[:2]
        scale = min(1, 1920 / max(h, w))
        width, height = (2 * round(n * scale / 2) for n in (w, h))
        font = get_font(args.font, width, height, names)
        print(f"输出 {width}×{height}，固定帧率 {fps:.3f}，H.264 静音视频。")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
            temp = Path(folder) / "video.mp4"
            command = [ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-an",
                       "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
            count = 0
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                while ok:
                    if frame.shape[:2] != (height, width):
                        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                    result = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                                           device=args.device, iou=0.70, rect=True, verbose=False)[0]
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    draw_boxes(image, result.boxes.data.cpu().tolist(), names, font)
                    encoder.stdin.write(image.tobytes())
                    count += 1
                    if count % 60 == 0:
                        print(f"已处理 {count}/{total or '?'} 帧", flush=True)
                    ok, frame = cap.read()
            if encoder.returncode != 0 or not temp.stat().st_size:
                raise RuntimeError("FFmpeg 编码失败，请检查上方报错和磁盘空间。")
            temp.replace(args.output)
            print(f"已保存 {args.output}，共 {count} 帧。")
            if total > 0 and count < total - 1:
                print(f"提示：视频元数据标记为 {total} 帧，请回看末尾确认导出完整。")
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="原始视频文件")
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().with_name("best.pt"))
    parser.add_argument("--output", type=Path, default=Path("result.mp4"))
    parser.add_argument("--conf", type=float, default=0.50, help="最低置信度，默认 0.50")
    parser.add_argument("--device", help="cpu 或 0（第一张显卡），默认自动选择")
    parser.add_argument("--imgsz", type=int, default=640, help="推理分辨率，默认 640")
    parser.add_argument("--font", type=Path, help="中文字体 .ttf、.otf 或 .ttc 路径")
    parser.add_argument("--force", action="store_true", help="允许替换已存在的输出视频")
    args = parser.parse_args()
    for source in (args.video, args.weights):
        if not source.is_file():
            parser.error(f"文件不存在：{source}")
    if not 0 <= args.conf <= 1 or args.imgsz <= 0:
        parser.error("--conf 范围为 0 到 1，--imgsz 须为正数。")
    if args.output.suffix.lower() != ".mp4" or args.video.resolve() == args.output.resolve():
        parser.error("输出必须是与原视频不同的 .mp4 文件。")
    if args.output.exists() and not args.force:
        parser.error(f"{args.output} 已存在，请改用 --output 新文件名.mp4 或加 --force。")
    try:
        render(args)
    except (OSError, ImportError, RuntimeError, ValueError) as error:
        parser.exit(1, f"导出失败：{error}\n")


if __name__ == "__main__":
    main()
