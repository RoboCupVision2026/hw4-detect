import argparse
import pathlib as pl
import time

import cv2
import torch
from ultralytics import YOLO

from package_colors import PACKAGE_GROUPS, PackageColors


def refine_label(img, box, name, package_colors):
    if name != "mouse_black":
        return package_colors.refine(img, box, name)
    x1, y1, x2, y2 = box
    dx, dy = round((x2 - x1) * 0.15), round((y2 - y1) * 0.15)
    crop = img[max(0, y1 + dy):y2 - dy, max(0, x1 + dx):x2 - dx]
    if crop.size == 0:
        return name
    crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    hue, saturation, value = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).transpose(2, 0, 1)
    pink = ((saturation >= 90) & (value >= 55) & (hue >= 144) & (hue <= 175)).mean()
    return "mouse_pink" if pink >= 0.25 else name


def select_boxes(sizes, scores, names, conf):
    class_ids = {name: i for i, name in enumerate(sorted(set(names)))}
    keep = cv2.dnn.NMSBoxesBatched(sizes, scores, [class_ids[name] for name in names], conf, 0.65)
    if len(keep) < 2:
        return keep

    # 同一类包装的不同颜色标签重叠很大时，留下置信度较高的框。
    groups = [PACKAGE_GROUPS.get(names[i], names[i]) for i in keep]
    group_ids = {name: i for i, name in enumerate(sorted(set(groups)))}
    selected = cv2.dnn.NMSBoxesBatched([sizes[i] for i in keep], [scores[i] for i in keep],
                                       [group_ids[group] for group in groups], conf, 0.75)
    return [keep[i] for i in selected]


def detect(source, weights, conf, device):
    model = YOLO(str(weights))
    package_colors = PackageColors()
    imgsz = model.overrides.get("imgsz", 512)
    active_classes = [cls for cls, name in model.names.items() if name not in {"cola_can", "floral_water"}]
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        if isinstance(source, int):
            raise SystemExit(f"无法打开摄像头 {source}。请检查运行程序是否有摄像头权限。")
        raise SystemExit(f"无法打开视频或摄像头：{source}")

    window = "YOLO11 - Object detection"
    labels = {
        "water_bottle": ("水瓶", (0, 220, 70)),
        "book": ("书本", (220, 210, 60)),
        "chips_purple": ("紫袋薯片", (210, 65, 170)),
        "chips_orange": ("橙袋薯片", (25, 125, 250)),
        "chips_yellow": ("黄袋薯片", (20, 220, 235)),
        "chocolate": ("巧克力", (45, 120, 210)),
        "mouse_pink": ("粉色鼠标", (175, 80, 255)),
        "mouse_black": ("黑色鼠标", (245, 200, 40)),
        "gum_green": ("绿盒口香糖", (80, 220, 145)),
        "gum_pink": ("粉盒口香糖", (220, 145, 245)),
    }
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_no = 0
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            start = time.perf_counter()
            ok, img = cap.read()
            if not ok:
                if frame_no == 0:
                    raise SystemExit(f"没有读到画面：{source}")
                break
            frame_no += 1

            result = model.predict(img, imgsz=imgsz, conf=conf, classes=active_classes,
                                   device=device, verbose=False)[0]
            boxes = result.boxes.xyxy.round().int().cpu().tolist()  # 原始画面坐标
            scores = result.boxes.conf.cpu().tolist()
            classes = result.boxes.cls.int().cpu().tolist()
            names = [refine_label(img, box, result.names[cls], package_colors) for box, cls in zip(boxes, classes)]
            sizes = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes]
            keep = select_boxes(sizes, scores, names, conf)
            for i in keep:
                x1, y1, x2, y2 = boxes[i]
                name, score = names[i], scores[i]
                label, color = labels.get(name, (name, (0, 220, 70)))
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                print(f"第 {frame_no} 帧  {label}  左上=({x1}, {y1})  右下=({x2}, {y2})  "
                      f"中心=({cx}, {cy})  置信度={score:.2f}", flush=True)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.circle(img, (cx, cy), 4, color, -1)
                cv2.putText(img, f"{name} {score:.2f}", (x1, max(16, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            if frame_no == 1:
                hgt, wid = img.shape[:2]
                scale = min(1.0, 900 / wid, 700 / hgt)
                cv2.resizeWindow(window, round(wid * scale), round(hgt * scale))
                if isinstance(source, int):
                    print(f"摄像头已打开，画面尺寸 {wid}×{hgt}。按 q 或 Esc 退出。", flush=True)
            cv2.imshow(window, img)

            delay = 1
            if isinstance(source, str) and fps > 0:
                delay = max(1, round((1 / fps - (time.perf_counter() - start)) * 1000))
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    folder = pl.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="实时检测物体并打印像素坐标")
    parser.add_argument("--source", default="0", help="摄像头编号或视频文件路径，默认摄像头 0")
    parser.add_argument("--weights", type=pl.Path, default=folder / "runs/multi_objects_book/weights/last.pt",
                        help="YOLO 模型权重路径")
    parser.add_argument("--device", choices=["mps", "cpu"],
                        default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf 需要在 0 到 1 之间")
    if not args.weights.is_file():
        parser.error(f"找不到权重文件：{args.weights}")

    source = int(args.source) if args.source.isdecimal() else args.source
    detect(source, args.weights, args.conf, args.device)


if __name__ == "__main__":
    main()
