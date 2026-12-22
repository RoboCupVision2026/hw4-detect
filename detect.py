"""HW4 v2 相机、图片和视频检测，输出类别、置信度与像素坐标。"""
from pathlib import Path
import argparse
import os
os.environ.setdefault("YOLO_OFFLINE", "true")
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
NAMES = ("农夫山泉 550 mL", "怡宝 555 mL", "乐事墨西哥鸡汁番茄味 75 g",
         "乐事黄瓜味 75 g", "护发素", "鼠标", "950 mL 牛奶盒", "袋装抽纸")
COLORS = ("#084CA2", "#006546", "#A71848", "#137227",
          "#473591", "#923202", "#00677A", "#64366B")


def load_font(path):
    for filename in [path, "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                     "C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc"]:
        if filename and Path(filename).is_file():
            return ImageFont.truetype(filename, 22)


def draw(result, font):
    if font is None:
        return result.plot()
    image = Image.fromarray(cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB))
    canvas = ImageDraw.Draw(image)
    used = []
    for x, y, r, b, p, label in result.boxes.data.cpu().tolist():
        c = int(label)
        canvas.rectangle((x, y, r, b), outline=COLORS[c], width=3)
        text = f"{NAMES[c]} {p:.2f}"
        left, top, right, bottom = font.getbbox(text)
        w, h = right - left + 12, bottom - top + 10
        a = min(max(0, x), max(0, image.width - w))
        for v in (y - h, b, y, b - h):
            t = min(max(0, v), max(0, image.height - h))
            if all(t + h <= j or t >= l or a + w <= i or a >= k for i,j,k,l in used):
                break
        used.append((a, t, a+w, t+h))
        canvas.rectangle(used[-1], fill=COLORS[c])
        canvas.text((a+6-left, t+5-top), text, font=font, fill="white")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="视频、图片或摄像头编号")
    parser.add_argument("--device", default=None, help="cpu 或 0，默认自动选择")
    parser.add_argument("--save", type=Path, help="视频用 .mp4，单图用 .jpg 或 .png")
    parser.add_argument("--show", action="store_true", help="预览画面，按 q 退出")
    parser.add_argument("--font")
    args = parser.parse_args()
    model = YOLO(str(ROOT / "weights/best.pt"))
    font = load_font(args.font)
    camera = args.source.isdecimal()
    single = Path(args.source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if args.save:
        if args.save.exists():
            parser.error("输出路径已存在，请更换文件名")
        if args.save.suffix.lower() not in ({".jpg", ".png"} if single else {".mp4"}):
            parser.error("输出格式与输入不符")
        args.save.parent.mkdir(exist_ok=True, parents=True)
    cap = None if single else cv2.VideoCapture(int(args.source) if camera else args.source)
    writer = None
    i = 0
    try:
        while True:
            frame = cv2.imread(args.source) if single else cap.read()[1]
            if frame is None:
                if not i:
                    raise SystemExit("输入无法读取")
                break
            h, w = frame.shape[:2]
            scale = min(1., 1280 / max(h, w))
            if scale < 1:
                frame = cv2.resize(frame, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
            result = model.predict(frame, device=args.device, conf=.25, iou=.7,
                                   imgsz=640, rect=True, verbose=False, save=False)[0]
            print(i, [(NAMES[int(k)], round(p, 3), [round(q) for q in xy])
                      for *xy, p, k in result.boxes.data.cpu().tolist()])
            i += 1
            if args.save or args.show:
                view = draw(result, font)
                if args.save:
                    if single:
                        if not cv2.imwrite(str(args.save), view):
                            raise SystemExit("图片保存失败")
                    else:
                        if writer is None:
                            writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"),
                                                     cap.get(cv2.CAP_PROP_FPS) or 25, view.shape[1::-1])
                            if not writer.isOpened():
                                raise SystemExit("视频输出无法打开")
                        writer.write(view)
                if args.show:
                    cv2.imshow("HW4 v2", view)
                    if cv2.waitKey(0 if single else 1) & 255 == ord("q"):
                        break
            if single:
                break
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
