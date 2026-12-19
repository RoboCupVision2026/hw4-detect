"""Live camera with a scrolling log. Space starts/stops recording. Q exits."""

import argparse
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import torch
from detect import overlay, LABELS, score_text
from detector import Detector


def panel(frame, ds, lines, i, elapsed):
    view = np.full((720, 1280, 3), (40, 27, 13), np.uint8)

    def put(s, x, y, scale=0.58, color=(241, 241, 241)):
        cv2.putText(view, s, (x, y), 0, scale, color, 1, cv2.LINE_AA)

    accent = (198, 233, 78)
    h, w = frame.shape[:2]
    scale = min(824 / w, 620 / h)
    a, b = round(w * scale), round(h * scale)
    x, y = 16 + (824 - a) // 2, 67 + (620 - b) // 2
    view[y : y + b, x : x + a] = cv2.resize(overlay(frame, ds), (a, b))
    put("HW 04   /   V19 YOLO11     +     LIVE DETECTION", 20, 39, 0.74, accent)
    put("PIXEL COORDINATES", 862, 39, 0.74, accent)
    put(f"FRAME {i:05d}     {w} x {h}     OBJECTS {len(ds)}", 862, 90, 0.55)
    cv2.line(view, (861, 110), (1256, 110), (100, 84, 69), 1)
    for j, (index, cls, conf, cx, cy) in enumerate(lines[-9:]):
        put(
            f"#{index:05d}   {LABELS[cls]}   {conf}",
            862,
            144 + 55 * j,
            0.51,
            accent if index == i else (204, 192, 178),
        )
        put(f"center = ({cx}, {cy}) px", 862, 166 + 55 * j, 0.51)
    put("SPACE   Start / stop recording", 862, 660, 0.57)
    put("Q / ESC   Exit", 862, 690, 0.57)
    if elapsed is not None:
        put(f"REC   {elapsed:05.1f}s", 650, 39, 0.70, (80, 103, 255))
    else:
        put("PREVIEW", 670, 39, 0.65)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    opt = parser.parse_args()
    model = Detector(device=opt.device)
    cap = cv2.VideoCapture(opt.camera)
    writer = None
    title = "V19 YOLO11 | Space: record | Q: exit"
    i = 0
    lines = []
    try:
        if not cap.isOpened():
            raise OSError("Camera unavailable")
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1152, 648)
        while True:
            ok, f = cap.read()
            if not ok:
                break
            ds = model.predict(f)
            i += 1
            for d in ds:
                x, y, r, b = map(round, d.xyxy)
                cx, cy = round((x + r) / 2), round((y + b) / 2)
                print(
                    f"frame={i} {d.name} conf={d.localization_confidence:.3f} xyxy=({x},{y},{r},{b}) center=({cx},{cy}) source={d.source}",
                    flush=True,
                )
                lines.append((i, d.name, score_text(d), cx, cy))
            lines = lines[-9:]
            now = time.monotonic()
            view = panel(f, ds, lines, i, now - start if writer else None)
            if writer:
                while written <= int((now - start) * 24):
                    writer.write(view)
                    written += 1
            cv2.imshow(title, view)
            key = cv2.waitKey(1) & 255
            if (
                key in (27, 81, 113)
                or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
            if key == 32:
                if writer:
                    writer.release()
                    writer = None
                    print("Saved", dest, flush=True)
                else:
                    folder = Path(__file__).resolve().parent / "演示视频"
                    folder.mkdir(exist_ok=True)
                    dest = folder / datetime.now().strftime(
                        "demo_%Y%m%d_%H%M%S_%f.mp4"
                    )
                    writer = cv2.VideoWriter(
                        str(dest), cv2.VideoWriter_fourcc(*"mp4v"), 24, (1280, 720)
                    )
                    if not writer.isOpened():
                        raise OSError(dest)
                    lines = []
                    start = time.monotonic()
                    written = 0
                    print("Recording", dest, flush=True)
    finally:
        if writer:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
