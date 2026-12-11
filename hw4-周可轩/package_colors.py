from pathlib import Path

import cv2
import numpy as np


CLASSES = (
    "water_bottle", "chips_purple", "chips_orange", "chips_yellow", "chocolate",
    "mouse_pink", "mouse_black", "gum_green", "gum_pink",
)
PACKAGE_GROUPS = {
    "chips_purple": "chips", "chips_orange": "chips", "chips_yellow": "chips",
    "gum_green": "gum", "gum_pink": "gum", "chocolate": "chocolate",
}


def color_features(crop):
    crop = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    values = []
    # 同时看整框和中心区域，包装边缘的颜色也有用。
    for region in (hsv, hsv[8:-8, 8:-8]):
        hue, saturation, value = region.transpose(2, 0, 1)
        for cutoff in (50, 105):
            vivid = (saturation >= cutoff) & (value >= 45)
            bins = ((hue[vivid].astype(np.int32) + 5) % 180) // 10
            values.extend(np.bincount(bins, minlength=18) / hue.size)
        values.extend(((saturation < 50).mean(), (value < 45).mean(),
                       (value > 160).mean(), saturation.mean() / 255, value.mean() / 255))
    return np.asarray(values, dtype=np.float32)


class PackageColors:
    def __init__(self):
        with np.load(Path(__file__).with_suffix(".npz")) as weights:
            self.center = weights["center"]
            self.scale = weights["scale"]
            self.hidden_weights = weights["hidden_weights"]
            self.hidden_bias = weights["hidden_bias"]
            self.output_weights = weights["output_weights"]
            self.output_bias = weights["output_bias"]

    def refine(self, frame, box, name):
        if name not in PACKAGE_GROUPS:
            return name
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return name

        features = (color_features(crop) - self.center) / self.scale
        hidden = np.maximum(self.hidden_weights @ features + self.hidden_bias, 0)
        logits = self.output_weights @ hidden + self.output_bias
        index = int(logits.argmax())
        label = CLASSES[index]
        if label not in PACKAGE_GROUPS:
            return name

        confidence = 1 / np.exp(logits - logits[index]).sum()
        cutoff = 0.55 if PACKAGE_GROUPS[name] == PACKAGE_GROUPS[label] else 0.85
        return label if confidence >= cutoff else name
