"""从 raw/ 下的视频抽帧，并丢弃几乎相同的重复帧。

用法:
    python extract_frames.py                         # 默认 2 fps，去重阈值 3.0
    python extract_frames.py --fps 1                 # 每秒 1 帧
    python extract_frames.py --diff-threshold 0      # 关闭去重
"""

import argparse
import json
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="../raw", help="原始视频目录")
    p.add_argument("--out", default="../frames", help="抽帧输出目录")
    p.add_argument("--fps", type=float, default=2.0, help="每秒抽多少帧")
    p.add_argument("--diff-threshold", type=float, default=3.0,
                   help="灰度差均值低于该值视为重复帧并丢弃，0 表示不去重")
    p.add_argument("--max-frames", type=int, default=0,
                   help="每个视频最多保留多少帧，0 表示不限")
    p.add_argument("--map", default="", help="视频文件名到语义名的 JSON 映射")
    return p.parse_args()


def main():
    args = parse_args()
    raw_dir = Path(args.raw)
    out_dir = Path(args.out)

    name_map = {}
    if args.map:
        name_map = json.loads(Path(args.map).expanduser().read_text())

    if not raw_dir.exists():
        raise SystemExit(f"目录不存在: {raw_dir}")

    videos = sorted(p for p in raw_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f"{raw_dir} 下没有视频文件")

    out_dir.mkdir(parents=True, exist_ok=True)
    total_kept = 0

    for video in videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"[跳过] 打不开: {video.name}")
            continue

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, round(src_fps / args.fps))
        dst = out_dir / name_map.get(video.stem, video.stem)
        dst.mkdir(parents=True, exist_ok=True)

        total = 0
        kept = 0
        prev_gray = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if total % step == 0:
                gray = cv2.cvtColor(
                    cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY
                )

                keep = True
                if prev_gray is not None and args.diff_threshold > 0:
                    diff = float(cv2.absdiff(prev_gray, gray).mean())
                    if diff < args.diff_threshold:
                        keep = False

                if keep:
                    cv2.imwrite(str(dst / f"{kept:05d}.jpg"), frame)
                    prev_gray = gray
                    kept += 1
                    if args.max_frames and kept >= args.max_frames:
                        break

            total += 1

        cap.release()
        total_kept += kept
        print(f"{video.name:<40s} 总帧 {total:6d}  抽样 {total // step:5d}  保留 {kept:5d}")

    print(f"\n[完成] 共保留 {total_kept} 张，输出目录: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
