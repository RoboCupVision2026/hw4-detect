"""Run the packaged YOLO11 model on a camera, image or recording."""

import argparse
from pathlib import Path

import cv2
import torch
from detector import Detector

LABELS = {
    "cestbon": "Cestbon",
    "chunyue": "Chunyue",
    "nongfu_spring": "Nongfu Spring",
    "wanglaoji": "Wanglaoji",
    "instant_noodles": "Instant noodles",
    "mouse": "Mouse",
    "chewing_gum": "Chewing gum",
    "tissue": "Tissues",
}
COLORS = [
    (121, 236, 103),
    (249, 160, 226),
    (99, 128, 253),
    (47, 192, 251),
    (154, 227, 255),
    (252, 219, 114),
    (208, 255, 74),
    (85, 205, 250),
]


def score_text(d):
    score = f"{d.localization_confidence:.2f}"
    return score if d.source == "yolo11n" else f"color raw={score}"


def overlay(frame, detections):
    canvas = frame.copy()
    h, w = frame.shape[:2]
    scale = max(0.40, min(0.85, min(w, h) / 1080))
    for d in detections:
        x, y, r, b = map(round, d.xyxy)
        cx, cy = round((x + r) / 2), round((y + b) / 2)
        color = COLORS[list(LABELS).index(d.name)]
        score = score_text(d)
        label = f"{LABELS[d.name]} {score}"
        tw, th = cv2.getTextSize(label, 0, scale, 1)[0]
        tx = max(0, min(x, w - tw - 10))
        ty = y - 5 if y >= th + 12 else min(h - 4, y + th + 9)
        cv2.rectangle(canvas, (x, y), (r, b), color, 2)
        cv2.rectangle(canvas, (tx, ty - th - 5), (tx + tw + 9, ty + 4), color, -1)
        cv2.putText(canvas, label, (tx + 4, ty), 0, scale, (12, 23, 33), 1, cv2.LINE_AA)
        cv2.drawMarker(canvas, (cx, cy), color, cv2.MARKER_CROSS, 14, 2)
        pos = f"({cx}, {cy})"
        xx = max(2, min(cx + 8, w - cv2.getTextSize(pos, 0, scale, 1)[0][0] - 4))
        for c, z in [((10, 20, 28), 3), (color, 1)]:
            cv2.putText(canvas, pos, (xx, max(18, cy - 7)), 0, scale, c, z, cv2.LINE_AA)
    return canvas


def process(model, frame, i):
    ds = model.predict(frame)
    for d in ds:
        x, y, r, b = map(round, d.xyxy)
        print(
            f"frame={i} {d.name} conf={d.localization_confidence:.3f} "
            f"xyxy=({x},{y},{r},{b}) center=({round((x+r)/2)},{round((y+b)/2)}) "
            f"source={d.source}",
            flush=True,
        )
    return overlay(frame, ds)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "source", nargs="?", default="0", help="Camera number or input file"
    )
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--output", type=Path, help="New MP4 file, or JPG/PNG for an image")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()
    if not 0 < args.conf <= 1:
        ap.error("Use a threshold in (0, 1].")
    camera = args.source.isdecimal()
    still = not camera and Path(args.source).suffix.lower() in (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    )
    if not camera and not Path(args.source).is_file():
        ap.error("Input not found")
    if args.output:
        if args.output.exists():
            ap.error("Output exists. Choose another file.")
        if args.output.suffix.lower() not in ((".jpg", ".png") if still else (".mp4",)):
            ap.error("Wrong output extension")
        args.output.parent.mkdir(exist_ok=True, parents=True)
    model = Detector(device=args.device, confidence=args.conf)
    title = "YOLO11 | Q or Esc to exit"
    if still:
        im = cv2.imread(args.source)
        if im is None:
            raise ValueError("Image could not be decoded")
        pic = process(model, im, 1)
        if args.output and not cv2.imwrite(str(args.output), pic):
            raise OSError(args.output)
        if not args.no_window:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.imshow(title, pic)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return
    cap = cv2.VideoCapture(int(args.source) if camera else args.source)
    writer = None
    i = 0
    try:
        if not cap.isOpened():
            raise OSError("Camera or video unavailable")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        while True:
            ok, f = cap.read()
            if not ok:
                break
            i += 1
            pic = process(model, f, i)
            h, w = f.shape[:2]
            if args.output and writer is None:
                writer = cv2.VideoWriter(
                    str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                )
                if not writer.isOpened():
                    raise OSError("Video writer unavailable")
            if writer:
                writer.write(pic)
            if not args.no_window:
                if i == 1:
                    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
                    factor = min(1080 / w, 750 / h)
                    cv2.resizeWindow(title, round(w * factor), round(h * factor))
                cv2.imshow(title, pic)
                if (
                    cv2.waitKey(1) & 255 in (27, 81, 113)
                    or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
        if not i:
            raise OSError("No frames decoded")
    finally:
        cap.release()
        if writer:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()
    print("Processed frames:", i)


if __name__ == "__main__":
    main()
