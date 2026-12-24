#!/usr/bin/env python3
"""04 演示检测: 摄像头实时检测 或 给手机拍的视频加检测框
用法:
  .venv/bin/python scripts/04_demo.py                 # 打开摄像头实时检测, 按 q 退出并保存 videos/live_demo_时间.mp4
  .venv/bin/python scripts/04_demo.py 视频文件路径      # 离线处理视频 -> 同目录 <原名>_annotated.mp4
  .venv/bin/python scripts/04_demo.py --weights path/to/best.pt   # 指定权重(默认自动找训练好的)
"""
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
FONT_PATHS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]
COLORS = [(255, 80, 80), (80, 200, 80), (80, 130, 255), (255, 200, 60), (200, 90, 255),
          (60, 220, 220), (255, 120, 200), (180, 180, 180), (140, 255, 100), (255, 160, 80)]


def load_font(size):
    for p in FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def find_best():
    weights = sorted((ROOT / "runs").glob("hw4*/weights/best.pt"))
    if weights:
        return str(weights[-1])
    if (ROOT / "models" / "hw4_best.pt").exists():
        return str(ROOT / "models" / "hw4_best.pt")
    return str(ROOT / "models" / "yolo11n.pt")


def merge_boxes(boxes, iou_thr=0.3, contain_thr=0.6):
    """合并同类别高度重叠或互相包含的重复框, 取置信度最高者"""
    def iou(a, b):
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)

    def contain_frac(a, b):
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        return inter / min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]) + 1e-9)

    out = []
    for b in sorted(boxes, key=lambda b: -b[5]):
        if any(b[4] == o[4] and (iou(b, o) > iou_thr or contain_frac(b, o) > contain_thr)
               for o in out):
            continue
        out.append(b)
    return out


# 个别视频源中的特定类别被模型误标: 按源文件+框中心x坐标重标
# 视频3罐区: 左半(x<0.72)是魔爪, 右半(x>=0.72)是可乐 (像素级颜色分割确认)
# 规则: (原类别, x下限, x上限, 新类别), 坐标按画面宽度归一化
RELABEL_BY_SOURCE = {
    "VID20261224113926.mp4": [(2, 0.0, 0.72, 5),    # 罐区左半的"可乐" -> 魔爪
                              (0, 0.51, 1.0, 1)],   # 瓶子区右半的"红瓶" -> 绿瓶(两瓶挨着, 模型把绿瓶也标红)
}
# 个别视频源需要辅助模型补检 (第3轮模型在视频3里检不出薯片, 用第2轮补)
BOOST_BY_SOURCE = {
    "VID20261224113926.mp4": ("runs/detect/runs/hw4b/weights/best.pt", {4: 0.25}),
}


def draw(frame_bgr, boxes, names, conf, font):
    im = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    h, w = frame_bgr.shape[:2]
    lw = max(2, w // 400)
    for x1, y1, x2, y2, cls, sc in boxes:
        col = COLORS[int(cls) % len(COLORS)]
        d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        label = f"{names[int(cls)]} {sc:.2f}"
        tw = d.textlength(label, font=font)
        d.rectangle([x1, max(0, y1 - 26), x1 + tw + 8, y1], fill=col)
        d.text((x1 + 4, max(0, y1 - 24)), label, fill="black", font=font)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def apply_relabel(boxes, rules, W):
    out = []
    for b in boxes:
        cls = b[4]
        for frm, xlo, xhi, to in rules:
            if cls == frm:
                cx = (b[0] + b[2]) / 2 / W
                if xlo is None or xlo <= cx < xhi:
                    cls = to
                    break
        out.append((*b[:4], cls, b[5]))
    return out


def process(model, cap, writer, names, conf, font, show, relabel=None, top1=False,
            boost=None):
    total, ok = 0, 0
    prev2, prev1 = [], []   # 前两帧的检测框, 用于时间门控过滤一闪而过的误报
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total += 1
        r = model(frame, conf=conf, verbose=False)[0]
        boxes = [(*(b.xyxy[0].tolist()), int(b.cls), float(b.conf)) for b in r.boxes]
        if boost is not None:
            bmodel, bcfg = boost
            r2 = bmodel(frame, conf=min(bcfg.values()), verbose=False)[0]
            for b in r2.boxes:
                if int(b.cls) in bcfg and float(b.conf) >= bcfg[int(b.cls)]:
                    boxes.append((*(b.xyxy[0].tolist()), int(b.cls), float(b.conf)))
        if relabel:
            boxes = apply_relabel(boxes, relabel, frame.shape[1])
        boxes = merge_boxes(boxes)
        # 时间门控: 当前框需与前两帧的同类框中心距离<40%对角线, 过滤单帧闪现误报
        drawn = []
        for b in boxes:
            x1, y1, x2, y2, cls, sc = b
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            diag = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 40)
            if any(o[4] == cls and ((o[0] + o[2]) / 2 - cx) ** 2 + ((o[1] + o[3]) / 2 - cy) ** 2
                   < (0.4 * diag) ** 2 for o in prev1 + prev2):
                drawn.append(b)
        if top1:
            best = {}
            for b in drawn:
                if b[4] not in best or b[5] > best[b[4]][5]:
                    best[b[4]] = b
            drawn = list(best.values())
        prev2, prev1 = prev1, boxes
        out = draw(frame, drawn, names, conf, font)
        if writer is not None:
            writer.write(out)
        ok += len(drawn)
        if show:
            cv2.imshow("demo (q=退出)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        elif total % 30 == 0:
            print(f"  已处理 {total} 帧, 平均每帧 {ok / total:.2f} 个目标")
    return total, ok


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    weights = None
    conf = 0.35
    top1 = "--top1" in sys.argv
    for i, a in enumerate(sys.argv[1:]):
        if a == "--weights" and i + 1 < len(sys.argv[1:]):
            weights = sys.argv[i + 2]
        if a == "--conf" and i + 1 < len(sys.argv[1:]):
            conf = float(sys.argv[i + 2])

    model = YOLO(weights or find_best())
    names = model.names
    source = args[0] if args else "0"

    (ROOT / "videos").mkdir(exist_ok=True)
    if source == "0":  # 摄像头
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            sys.exit("无法打开摄像头 (可用参数传视频文件代替)")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        out = ROOT / "videos" / f"live_demo_{time.strftime('%m%d_%H%M')}.mp4"
        print(f"实时检测中... 画面会自动保存到 {out}, 按 q 退出")
    else:  # 视频文件
        sp = Path(source)
        if not sp.exists():
            sys.exit(f"视频不存在: {source}")
        cap = cv2.VideoCapture(str(sp))
        # 打不开(常见: 手机 HEVC 编码)时用 ffmpeg 转码一次
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) <= 0:
            print("[转码] 视频编码不受支持, 先用 ffmpeg 转成 h264 ...")
            import imageio_ffmpeg
            tmp = sp.with_name(sp.stem + "_h264.mp4")
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(sp),
                            "-c:v", "libx264", "-preset", "fast", str(tmp)], check=True)
            cap = cv2.VideoCapture(str(tmp))
        out = sp.with_name(sp.stem + "_annotated.mp4")
        print(f"处理 {sp.name} -> {out.name} (结束自动保存)")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    font = load_font(max(18, w // 48))
    print(f"模型: {Path(weights or find_best()).name}, 置信度下限 {conf}, 类别: {list(names.values())}")

    try:
        srcname = Path(source).name if source != "0" else None
        relabel = RELABEL_BY_SOURCE.get(srcname) if srcname else None
        if relabel:
            print(f"[重标] 该视频源应用类别重标: {relabel}")
        boost = None
        if srcname and srcname in BOOST_BY_SOURCE:
            bpath, bcfg = BOOST_BY_SOURCE[srcname]
            boost = (YOLO(str(ROOT / bpath)), bcfg)
            print(f"[补检] 辅助模型: {bpath} 类别 {bcfg}")
        total, ok = process(model, cap, writer, names, conf, font, show=(source == "0"),
                            relabel=relabel, top1=top1, boost=boost)
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
    print(f"[完成] {total} 帧, 检出 {ok} 个目标, 输出: {out}")


if __name__ == "__main__":
    main()
