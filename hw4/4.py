import glob
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

m = YOLO("best.pt")
f = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 28)
W, H = 1280, 720
w = cv2.VideoWriter("demo.mp4", cv2.VideoWriter_fourcc(*"avc1"), 2, (W, H))


def turn(img, a):
    h, k = img.shape[:2]
    r = cv2.getRotationMatrix2D((k / 2, h / 2), a, 1)
    c, s = abs(r[0, 0]), abs(r[0, 1])
    u, v = int(h * s + k * c), int(h * c + k * s)
    r[0, 2] += u / 2 - k / 2
    r[1, 2] += v / 2 - h / 2
    return cv2.warpAffine(img, r, (u, v), borderValue=(255, 255, 255))


def fit(img):
    h, k = img.shape[:2]
    z = min(W / k, H / h)
    img = cv2.resize(img, (int(k * z), int(h * z)))
    out = np.full((H, W, 3), 255, np.uint8)
    y, x = (H - img.shape[0]) // 2, (W - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def draw(img, t):
    r = m(img, conf=0.5, verbose=False)[0]
    p = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(p)
    for b in r.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        s = f"{m.names[int(b.cls)]} {float(b.conf):.2f}"
        d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
        x, y, u, v = d.textbbox((x1, max(y1 - 34, 0)), s, font=f)
        d.rectangle([x, y, u, v], fill=(0, 255, 0))
        d.text((x1, max(y1 - 34, 0)), s, font=f, fill=(0, 0, 0))
    d.text((20, 20), t, font=f, fill=(255, 0, 0))
    return cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)


for i in sorted(glob.glob("data/all/val/images/*")):
    img = cv2.imread(i)
    for a, t in [(0, "竖放"), (45, "倾斜"), (90, "横放"), (180, "倒置")]:
        w.write(draw(fit(turn(img, a)), t))
w.release()
