from ultralytics import YOLO

model = YOLO('runs/detect/train/weights/best.pt')

model.val(data='data.yaml', split='test', device=0)