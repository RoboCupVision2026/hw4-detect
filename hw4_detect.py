import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import models, transforms
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

BOTTLE_ID = 39
BRAND_CLASSES = json.loads((MODEL_DIR / "classes.json").read_text(encoding="utf-8"))
BRAND_MIN_CONF = 0.25
OTHER_MIN_CONF = 0.25

# COCO 類別中這次要顯示的日常物品
COCO_LABELS = {
    40: "酒杯",
    41: "杯子",
    42: "叉子",
    43: "刀",
    44: "湯匙",
    45: "碗",
    46: "香蕉",
    47: "蘋果",
    49: "橘子",
    50: "花椰菜",
    51: "胡蘿蔔",
    52: "熱狗",
    53: "披薩",
    54: "甜甜圈",
    55: "蛋糕",
    63: "筆電",
    64: "滑鼠",
    65: "遙控器",
    66: "鍵盤",
    67: "手機",
    73: "書",
    74: "時鐘",
}

ROTATE_OPS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_models():
    detector = YOLO(str(MODEL_DIR / "yolo11n.pt"))
    brand_model = models.resnet18(weights=None)
    brand_model.fc = torch.nn.Linear(brand_model.fc.in_features, len(BRAND_CLASSES))
    brand_model.load_state_dict(torch.load(MODEL_DIR / "brand_cls.pt", map_location="cpu"))
    brand_model.eval()
    return detector, brand_model


def classify_brand(crop, brand_model):
    image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        output = brand_model(TRANSFORM(image).unsqueeze(0))
        prob = torch.softmax(output, dim=1)[0].numpy()
    index = int(prob.argmax())
    return BRAND_CLASSES[index], float(prob[index])


def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    return inter / max(1e-6, area1 + area2 - inter)


def map_box(box, rotation, width, height):
    x1, y1, x2, y2 = box
    if rotation == 0:
        out = [x1, y1, x2, y2]
    elif rotation == 1:
        out = [y1, height - 1 - x2, y2, height - 1 - x1]
    elif rotation == 2:
        out = [width - 1 - x2, height - 1 - y2, width - 1 - x1, height - 1 - y1]
    else:
        out = [width - 1 - y2, x1, width - 1 - y1, x2]
    return [
        float(np.clip(out[0], 0, width - 1)),
        float(np.clip(out[1], 0, height - 1)),
        float(np.clip(out[2], 0, width - 1)),
        float(np.clip(out[3], 0, height - 1)),
    ]


def padded_crop(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    pad_x = (x2 - x1) * 0.25
    pad_y = (y2 - y1) * 0.15
    x1 = int(max(0, x1 - pad_x))
    y1 = int(max(0, y1 - pad_y))
    x2 = int(min(w, x2 + pad_x))
    y2 = int(min(h, y2 + pad_y))
    return image[y1:y2, x1:x2]


def detect(detector, brand_model, image, use_tta=False, conf=0.2):
    h, w = image.shape[:2]
    bottle_candidates = []
    other_detections = []

    rotations = range(4) if use_tta else range(1)
    for rotation in rotations:
        frame = image if rotation == 0 else cv2.rotate(image, ROTATE_OPS[rotation])
        result = detector.predict(frame, conf=conf, iou=0.5, verbose=False, device="cpu")[0]

        for box_data in result.boxes:
            cls_id = int(box_data.cls.item())
            det_conf = float(box_data.conf.item())
            box = box_data.xyxy[0].cpu().numpy().tolist()

            if cls_id == BOTTLE_ID:
                crop = padded_crop(frame, box)
                brand, brand_conf = classify_brand(crop, brand_model)
                if brand_conf < BRAND_MIN_CONF:
                    brand = "瓶裝飲料"
                    score = det_conf
                else:
                    score = brand_conf
                bottle_candidates.append({
                    "box": map_box(box, rotation, w, h),
                    "name": brand,
                    "score": score,
                    "brand_conf": brand_conf,
                    "kind": "bottle",
                })
            elif rotation == 0 and cls_id in COCO_LABELS and det_conf >= OTHER_MIN_CONF:
                other_detections.append({
                    "box": [float(v) for v in box],
                    "name": COCO_LABELS[cls_id],
                    "score": det_conf,
                    "kind": "other",
                })

    bottles = []
    for item in sorted(bottle_candidates, key=lambda x: x["brand_conf"], reverse=True):
        if all(iou(item["box"], kept["box"]) < 0.45 for kept in bottles):
            bottles.append(item)

    # 瓶子標籤上的水果圖案可能會被當成橘子，這種框在瓶子內部就丟掉
    filtered = []
    for item in other_detections:
        x1, y1, x2, y2 = item["box"]
        area = max(1.0, (x2 - x1) * (y2 - y1))
        covered = False
        for bottle in bottles:
            bx1, by1, bx2, by2 = bottle["box"]
            ix = max(0.0, min(x2, bx2) - max(x1, bx1))
            iy = max(0.0, min(y2, by2) - max(y1, by1))
            if ix * iy / area > 0.75:
                covered = True
                break
        if not covered:
            filtered.append(item)

    return bottles + filtered


def find_font(size):
    candidates = [
        Path("C:/Windows/Fonts/msjh.ttc"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def draw_detections(image, detections, font_size=None):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas)
    if font_size is None:
        font_size = max(16, min(32, image.shape[1] // 55))
    font = find_font(font_size)
    placed_labels = []

    for item in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in item["box"]]
        color = (230, 55, 45) if item["kind"] == "bottle" else (0, 150, 136)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, image.shape[1] // 500))

        text = f'{item["name"]} {item["score"]:.2f}'
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = right - left, bottom - top
        label_h = text_h + 8
        text_x = max(0, min(x1, canvas.width - text_w - 10))

        # 標籤不要互相壓到，往上找空位
        candidates = [
            y1 - label_h - 6,
            y1 - 2 * label_h - 10,
            y1 - 3 * label_h - 14,
            y1 + 2,
        ]
        text_y = candidates[0]
        for candidate in candidates:
            if candidate < 0 or candidate + label_h > canvas.height:
                continue
            rect = (text_x, candidate, text_x + text_w + 10, candidate + label_h)
            overlap = any(
                not (rect[2] <= other[0] or rect[0] >= other[2]
                     or rect[3] <= other[1] or rect[1] >= other[3])
                for other in placed_labels
            )
            if not overlap:
                text_y = candidate
                break
        if text_y < 0:
            text_y = 0

        draw.rectangle((text_x, text_y, text_x + text_w + 10, text_y + label_h), fill=color)
        draw.text((text_x + 5, text_y + 1), text, font=font, fill=(255, 255, 255))
        placed_labels.append((text_x, text_y, text_x + text_w + 10, text_y + label_h))

    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def process_image(source, output, use_tta=False):
    image = cv2.imread(str(source))
    if image is None:
        raise FileNotFoundError(source)
    detector, brand_model = load_models()
    detections = detect(detector, brand_model, image, use_tta=use_tta)
    annotated = draw_detections(image, detections)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), annotated)
    print(f"找到 {len(detections)} 個物件，已存到 {output}")
    for item in detections:
        print(f'  {item["name"]} {item["score"]:.2f}')


def process_video(source, output, use_tta=False):
    detector, brand_model = load_models()
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detections = detect(detector, brand_model, frame, use_tta=use_tta)
        writer.write(draw_detections(frame, detections))
    cap.release()
    writer.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="要檢測的圖片或影片")
    parser.add_argument("--output", required=True, help="結果圖片或影片路徑")
    parser.add_argument("--tta", action="store_true", help="加上 90、180、270 度旋轉一起偵測")
    args = parser.parse_args()
    source = Path(args.source)
    if source.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"):
        process_video(source, args.output, args.tta)
    else:
        process_image(source, args.output, args.tta)


if __name__ == "__main__":
    main()
