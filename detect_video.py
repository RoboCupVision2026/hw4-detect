import cv2
from ultralytics import YOLO
model = YOLO('runs/detect/train-3/weights/best.pt')
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame)
    for r in results:
        boxes_data = r.boxes.data.cpu().numpy()
        for obj in boxes_data:
            x1, y1, x2, y2, confidence, cls_id = obj
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cls_id = int(cls_id)
            cls_name = model.names[int(cls_id)]
            print(f"Detected {cls_name} with confidence {confidence:.2f} at ({x1}, {y1}), ({x2}, {y2})")
    annotated_frame = results[0].plot()
    cv2.imshow('YOLOv8 Detection', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()