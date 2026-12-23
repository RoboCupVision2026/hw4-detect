from ultralytics import YOLO

model = YOLO('runs/detect/train/weights/best.pt')

for r in model(0, stream=True, show=True, verbose=False):
    for b in r.boxes:
        x, y = b.xywh[0, :2].tolist()
        print(r.names[int(b.cls.item())], round(x), round(y))