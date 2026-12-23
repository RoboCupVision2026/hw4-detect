"""逐帧检测全部物品，在终端报告每瓶水的原图像素位置。"""
import argparse
from pathlib import Path
import math
import cv2


def annotate(frame, result, index):
    # plot 绘制所有目标的类别名、置信度和矩形框。
    view = result.plot(labels=True, conf=True)
    height, width = frame.shape[:2]
    waters = []
    for box in result.boxes:
        name = result.names[int(box.cls.item())]
        if name != "water" and not name.startswith("water_"):
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cx = min(width - 1, max(0, round((x1 + x2) / 2)))
        cy = min(height - 1, max(0, round((y1 + y2) / 2)))
        cv2.circle(view, (cx, cy), 5, (0, 255, 255), -1)
        cv2.putText(view, f"({cx},{cy})", (cx, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 220), 2, cv2.LINE_AA)
        waters.append(f"{name} center=({cx},{cy}) px conf={box.conf.item():.2f}")
    print(f"frame={index}", " | ".join(waters) or "water=0", flush=True)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("best.pt"))
    parser.add_argument("--source", default="0", help="摄像头编号或视频路径")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--save", type=Path, help="输出带框的 MP4 文件")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("请将训练得到的 best.pt 放到脚本旁，或用 --weights 指定路径")
    if not 0 <= args.conf <= 1:
        parser.error("--conf 的范围是 0 到 1")
    if args.save and (args.save.exists() or args.save.suffix.lower() != ".mp4"):
        parser.error("请指定尚不存在的 .mp4 输出文件")

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    source = int(args.source) if args.source.isdecimal() else args.source
    cap = cv2.VideoCapture(source)
    writer = None
    index = 0
    try:
        if not cap.isOpened():
            raise OSError(f"无法打开视频源：{source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25
        while True:
            ok, frame = cap.read()
            if not ok:
                if index == 0:
                    raise OSError("没有读到有效画面")
                break
            result = model.predict(frame, conf=args.conf, verbose=False)[0]
            view = annotate(frame, result, index)
            if args.save:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (view.shape[1], view.shape[0]))
                    if not writer.isOpened():
                        raise OSError("无法创建 MP4 文件")
                writer.write(view)
            index += 1
            if not args.no_window:
                cv2.imshow("YOLO11 - Q to exit", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
