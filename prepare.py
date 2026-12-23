"""将每次独立拍摄的视频抽帧，按批次放入指定集合。"""
import argparse
from pathlib import Path
import math
import cv2

ROOT = Path(__file__).resolve().parent


def extract(video, split, rate):
    capture = cv2.VideoCapture(str(video.resolve()))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"视频无法打开或帧率无效：{video}")
        # 同一批次重复抽帧可能覆盖已标注的图，或造成训练集泄漏。
        prefix = video.stem + "__"
        for folder in (ROOT / "dataset/images").glob("*"):
            if any(p.name.startswith(prefix) for p in folder.glob("*.jpg")):
                raise ValueError(f"已存在批次 {video.stem}，请核对原视频和数据划分")
        out = ROOT / "dataset/images" / split
        out.mkdir(parents=True, exist_ok=True)
        (ROOT / "dataset/labels" / split).mkdir(parents=True, exist_ok=True)
        step = max(1, round(fps / rate))
        index = saved = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                success, encoded = cv2.imencode(".jpg", frame)
                if not success:
                    raise OSError("JPEG 编码失败")
                (out / f"{prefix}{index:06d}.jpg").write_bytes(encoded.tobytes())
                saved += 1
            index += 1
        if not saved:
            raise ValueError("没有读取到有效画面")
        print(f"{split} 保存 {saved} 张：{out}")
    finally:
        capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("split", choices=["train", "val", "test"])
    parser.add_argument("--fps", type=float, default=2)
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps 必须为正数")
    extract(args.video, args.split, args.fps)
