"""用包内 YOLO 权重逐张检测照片，保存带框图和 CSV。"""
import argparse
import csv
from pathlib import Path

import cv2
from PIL import Image
from ultralytics import YOLO

from demo import display_names, draw_boxes, get_font


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="一张照片或照片文件夹")
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().with_name("best.pt"))
    parser.add_argument("--output", type=Path, default=Path("照片检测结果"))
    parser.add_argument("--device", default="cpu", help="默认 cpu，显卡用 0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.50)
    parser.add_argument("--font", type=Path, help="可选的中文字体文件")
    args = parser.parse_args()
    if not args.weights.is_file() or not args.source.exists():
        parser.error("未找到权重或待测照片路径。")
    if args.output.exists():
        parser.error("输出目录已存在，请用 --output 指定新目录。")
    if not 0 < args.conf < 1 or args.imgsz <= 0:
        parser.error("请指定 0 到 1 之间的置信度和正数图像尺寸。")
    paths = sorted(args.source.iterdir()) if args.source.is_dir() else [args.source]
    paths = [p for p in paths if p.is_file() and p.suffix.lower() in
             (".jpg", ".jpeg", ".png", ".bmp", ".webp")]
    if not paths:
        parser.error("没有找到可用的照片。")
    model = YOLO(str(args.weights))
    names = display_names(model.names)
    args.output.mkdir(parents=True)
    with (args.output / "检测明细.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["图片", "类别编号", "类别", "置信度", "左", "上", "右", "下"])
        for path in paths:
            im = cv2.imread(str(path))
            if im is None:
                raise ValueError(f"无法解码 {path}")
            result = model.predict(im, device=args.device, imgsz=args.imgsz, conf=args.conf,
                                   iou=0.70, rect=True, verbose=False)[0]
            boxes = result.boxes.data.cpu().tolist()
            pic = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            draw_boxes(pic, boxes, names, get_font(args.font, *pic.size, names))
            pic.save(args.output / (path.name + ".png"))
            for *xyxy, conf, cls in boxes:
                writer.writerow([path.name, int(cls), names[int(cls)], f"{conf:.6f}",
                                 *(round(x, 2) for x in xyxy)])
            if not boxes:
                writer.writerow([path.name, "", "未检出", "", "", "", "", ""])
            print(path.name, [names[int(b[-1])] for b in boxes])


if __name__ == "__main__":
    main()
