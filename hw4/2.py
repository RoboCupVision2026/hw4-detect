from ultralytics import YOLO

m = YOLO("yolo11s.pt")
m.train(data="data.yaml", epochs=100, imgsz=640, batch=32, device=0, degrees=180, flipud=0.5, name="hw4")
