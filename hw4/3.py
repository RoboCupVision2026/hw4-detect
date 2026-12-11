import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

m = YOLO("best.pt")
f = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 28)
s = sys.argv[1] if len(sys.argv) > 1 else 0
c = cv2.VideoCapture(int(s) if str(s).isdigit() else s)
w = None
while True:
    ok, img = c.read()
    if not ok:
        break
    r = m(img, conf=0.5, verbose=False)[0]
    p = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(p)
    for b in r.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        t = f"{m.names[int(b.cls)]} {float(b.conf):.2f}"
        d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
        x, y, u, v = d.textbbox((x1, y1 - 34), t, font=f)
        d.rectangle([x, y, u, v], fill=(0, 255, 0))
        d.text((x1, y1 - 34), t, font=f, fill=(0, 0, 0))
    img = cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)
    if w is None:
        h, k = img.shape[:2]
        w = cv2.VideoWriter("demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (k, h))
    w.write(img)
    cv2.imshow("hw4", img)
    if cv2.waitKey(1) == ord("q"):
        break
c.release()
w.release()
cv2.destroyAllWindows()
