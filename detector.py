"""One YOLO11 pass with two narrowly scoped color checks."""
from dataclasses import dataclass
from pathlib import Path
import cv2
from ultralytics import YOLO


@dataclass
class Detection:
    xyxy: list
    name: str
    localization_confidence: float
    source: str = "yolo11n"


def corrected_name(name, crop):
    """Only correct the two reported directions, within an existing box."""
    if name not in ("nongfu_spring", "wanglaoji") or crop.size == 0:
        return name
    hue, sat, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    if name == "nongfu_spring":
        visible = (sat >= 75) & (value >= 45)
        purple = visible & (hue >= 112) & (hue <= 145)
        red = visible & ((hue >= 158) | (hue <= 9))
        if purple.mean() >= .06 and purple.sum() > 1.3 * red.sum():
            return "chunyue"
    else:
        pink = (hue >= 149) & (hue <= 172) & (sat >= 65) & (sat <= 212) & (value >= 110)
        if pink.mean() >= .09 or (pink & (hue <= 169)).mean() >= .05:
            return "mouse"
    return name


class Detector:
    def __init__(self, device="0", confidence=0.45):
        weights = Path(__file__).resolve().parent / "best.pt"
        self.model = YOLO(str(weights))
        self.device = device
        self.confidence = confidence

    def predict(self, frame):
        result = self.model.predict(
            frame, device=self.device, imgsz=640, conf=self.confidence,
            verbose=False,
        )[0]
        detections = []
        for box in result.boxes.cpu():
            xyxy = box.xyxy[0].tolist()
            x, y, r, b = [max(0, round(z)) for z in xyxy]
            original = result.names[int(box.cls.item())]
            name = corrected_name(original, frame[y:b, x:r])
            source = "yolo11n" if name == original else f"color_from_{original}"
            detections.append(Detection(xyxy, name, box.conf.item(), source))
        return detections
