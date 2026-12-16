"""用训练得到的 YOLO 权重检测视频或摄像头。按小写 q 或 Esc 退出。"""
import argparse
import math
import os
import sys
from time import perf_counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WINDOW = "YOLO26s V6 | Q to quit"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
# 读取与脚本放在一起的中英文映射，按模型的英文标签匹配，避免顺序变更导致串类。
import json
MAPPING = Path(__file__).resolve().with_name('display.json')
DISPLAY = json.loads(MAPPING.read_text(encoding="utf-8-sig")) if MAPPING.is_file() else {}


def pick_font(size):
    """优先使用演示时的简体中文字体，也支持常见桌面系统。"""
    win = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for path, index in ((Path(FONT), 2),
                        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), 2),
                        (win / "msyhbd.ttc", 0), (win / "msyh.ttc", 0), (win / "simhei.ttf", 0),
                        (Path("/System/Library/Fonts/PingFang.ttc"), 0),
                        (Path("/System/Library/Fonts/STHeiti Medium.ttc"), 0)):
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size, index=index)
            except OSError:
                pass
    print("未找到中文字体，改用模型中的英文类别名。")
    return None


def position_label(x, y, tw, th, w, h, used):
    """先试框上方，再试附近的行，减少密集画面里标签互相遮住的情况。"""
    x = max(0, min(x, w-tw))
    choices = []
    for line in (-1, 0, -2, 1, -3, 2, -4, 3, -5, 4, -6, 5, -7, 6, -8, 7):
        top = max(0, min(h-th, y+line*(th+2)))
        rect = x, top, x+tw, top+th
        overlap = sum(max(0, min(r,x+tw)-max(l,x))*max(0,min(b,top+th)-max(t,top))
                      for l,t,r,b in used)
        choices.append((overlap, len(choices), rect))
        if not overlap:
            break
    chosen = min(choices)[-1]
    used.append(chosen)
    return chosen


def render(frame, result, index, font, *, filtered=None):
    h, w = frame.shape[:2]
    line = max(2, round(min(w, h)/300))
    tags = []
    rows = result.boxes.data.cpu().tolist() if result.boxes is not None else []
    followed = set()
    if filtered is not None:
        rows, followed = filtered
    for num, row in enumerate(rows, 1):
        x1, y1, x2, y2 = row[:4]
        conf, cls = row[-2:]
        cx = min(w-1, max(0, round((x1+x2)/2)))
        cy = min(h-1, max(0, round((y1+y2)/2)))
        name = result.names[int(cls)]
        title = DISPLAY.get(name, name) if font else name
        held = num-1 in followed
        score = ("跟踪" if font else "tracked") if held else f"{conf:.2f}"
        value = "tracked" if held else score
        print(f"frame={index} #{num} {title} conf={value} center=({cx}, {cy}) px "
              f"xyxy=({round(x1)}, {round(y1)}, {round(x2)}, {round(y2)})", flush=True)
        color = [(65, 235, 155), (15, 202, 255), (255, 190, 100), (215, 139, 245),
                 (175, 240, 250), (160, 155, 255), (215, 255, 70), (255, 215, 210),
                 (228, 247, 156), (236, 183, 255)][int(cls) % 10]
        cv2.rectangle(frame, (round(x1), round(y1)), (round(x2), round(y2)), color, line)
        cv2.circle(frame, (cx, cy), line+3, (0, 0, 0), -1)
        cv2.circle(frame, (cx, cy), line+1, color, -1)
        tags.append((round(x1), round(y1), f"#{num} {title} {score}", color))
    if not tags:
        print(f"frame={index} 无目标", flush=True)
        return frame
    if font:
        picture = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(picture)
        used = []
        for x, y, label, color in tags:
            a, b, r, d = draw.textbbox((0, 0), label, font=font)
            tw, th = r-a+12, d-b+10
            left, top, right, bottom = position_label(x, y, tw, th, w, h, used)
            if top+th < y-4 or top > y+4:
                draw.line((x, y, left+3, top+th//2), fill=color[::-1], width=line)
            draw.rectangle((left, top, right, bottom), fill=color[::-1])
            draw.text((left+6-a, top+5-b), label, font=font, fill=(8, 24, 41))
        return cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR)
    for x, y, label, color in tags:
        scale = max(.45, min(w, h)/1000)
        (tw, th), baseline = cv2.getTextSize(label, 0, scale, 2)
        x, y = max(0, min(x, w-tw-9)), max(y, th+baseline+9)
        cv2.rectangle(frame, (x, y-th-baseline-8), (x+tw+8, y), color, -1)
        cv2.putText(frame, label, (x+4, y-baseline-4), 0, scale, (25, 20, 10), 2, cv2.LINE_AA)
    return frame


def run(args):
    if not args.no_show and sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise SystemExit("窗口模式需要图形桌面。如只需导出视频，可用 --no-show --save result.mp4")
    if args.imgsz < 32 or not 0 <= args.conf <= 1:
        raise SystemExit("输入尺寸至少为 32，置信度应在 0 到 1 之间。")
    if not Path(args.weights).is_file():
        raise SystemExit(f"找不到 {args.weights}，请把 best.pt 放在 detect.py 同一目录，或用 --weights 指定权重文件。")
    if args.save and Path(args.save).suffix.lower() != ".mp4":
        raise SystemExit("请为 --save 指定 .mp4 文件。")
    if args.save and Path(args.save).exists():
        raise SystemExit("输出文件已存在，请更换 --save 的文件名。")
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    from ultralytics import YOLO
    import torch
    if args.device is None:
        args.device = "0" if torch.cuda.is_available() else "cpu"
    print(f"检测设备 {args.device}")
    cv2.setNumThreads(2)
    model = YOLO(args.weights)
    unknown = sorted(set(model.names.values()) - set(DISPLAY))
    if unknown:
        print("未配置中文名的标签将显示英文，请检查 display.json 与权重。", ", ".join(unknown[:10]))
    print(f"正在使用 {Path(args.weights).resolve()}，输入尺寸 {args.imgsz}，置信度阈值 {args.conf:g}。")
    camera = args.source.isdecimal()
    cap = cv2.VideoCapture(int(args.source) if camera else args.source)
    if not cap.isOpened():
        raise SystemExit("打不开输入，请检查视频路径，或检查摄像头编号和占用情况。")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if math.isfinite(fps) and 0 < fps <= 240 else 25
    stabilizer = None
    if args.steady:
        from steady6 import VideoFilter
        stabilizer = VideoFilter(model.names, fps, args.conf)
        print("连续检测已开启。标有“跟踪”的品牌来自之前的画面。已有目标可短暂保留低至当前阈值 65% 的检测框。")
    writer, font = None, None
    index = 0
    start = perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if not index:
                    raise SystemExit("未读到画面。请检查摄像头或视频编码。")
                break
            index += 1
            h, w = frame.shape[:2]
            if index == 1:
                print(f"原图 {w} × {h}，左上角为 (0, 0)，x 向右，y 向下。")
                font = pick_font(max(15, round(min(w, h)/39)))
                if args.save:
                    Path(args.save).parent.mkdir(exist_ok=True, parents=True)
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    if not writer.isOpened():
                        raise SystemExit("无法写出视频，请使用可写目录和 .mp4 后缀。")
            result = model.predict(frame, imgsz=args.imgsz, conf=stabilizer.low if stabilizer else args.conf, device=args.device, verbose=False)[0]
            filtered = stabilizer.apply(result.boxes.data.cpu().tolist(), frame) if stabilizer else None
            frame = render(frame, result, index, font, filtered=filtered)
            if writer is not None:
                writer.write(frame)
            if not args.no_show:
                ratio = min(1, 1152/w, 680/h)
                view = cv2.resize(frame, (round(w*ratio), round(h*ratio))) if ratio < 1 else frame
                cv2.imshow(WINDOW, view)
                if cv2.waitKey(1) & 255 in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()
    elapsed = perf_counter() - start
    print(f"处理 {index} 帧，用时 {elapsed:.2f} 秒，平均处理速度 {index / max(elapsed, 1e-9):.1f} FPS。")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", default=str(Path(__file__).resolve().with_name("best.pt")))
    p.add_argument("--source", default="0", help="视频路径，或摄像头编号，例如 0")
    p.add_argument("--imgsz", type=int, default=608)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--device", default=None, help="默认自动选择，也可用 0 指定首块 NVIDIA 显卡，或用 cpu")
    p.add_argument("--save", help="带框 MP4 输出路径，请使用新文件名")
    p.add_argument("--no-show", action="store_true", help="关闭显示窗口，适用于离线导出")
    p.add_argument("--steady", action="store_true", help="连续视频减少短暂闪动，短时间沿用清楚画面中的水瓶品牌")
    run(p.parse_args())
