"""过滤模糊帧：用 Laplacian 方差评估清晰度，低于阈值的图片移到 _blur 子目录。

用法:
    python filter_blur.py                 # 只统计，不移动（安全预览）
    python filter_blur.py --apply         # 真正移走模糊帧
    python filter_blur.py --threshold 40  # 阈值调低，更宽松
"""

import argparse
import shutil
from pathlib import Path

import cv2


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", default="../frames", help="帧目录")
    p.add_argument("--threshold", type=float, default=60.0,
                   help="Laplacian 方差阈值，低于该值判为模糊")
    p.add_argument("--apply", action="store_true",
                   help="真正移动文件；不加则只预览")
    p.add_argument("--only", default="",
                   help="只处理名称包含该字符串的目录，例如 tilt")
    p.add_argument("--adaptive", action="store_true",
                   help="按目录中位数自适应阈值（0.45×中位数，限制在 20~90）")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.frames)
    if not root.exists():
        raise SystemExit(f"目录不存在: {root}")

    total_blur = 0
    total_all = 0

    for folder in sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("_")):
        if args.only and args.only not in folder.name:
            continue
        images = sorted(folder.glob("*.jpg"))
        if not images:
            continue

        scored = []
        for img in images:
            gray = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            scored.append((img, score))

        if "background" in folder.name:
            print(f"{folder.name:<40s} 总数 {len(scored):4d}  低纹理负样本，跳过")
            continue

        threshold = args.threshold
        if args.adaptive and scored:
            median = float(sorted(s for _, s in scored)[len(scored) // 2])
            threshold = min(90.0, max(20.0, 0.45 * median))

        blurry = [(p, s) for p, s in scored if s < threshold]
        total_all += len(scored)
        total_blur += len(blurry)

        action = ""
        if args.apply and blurry:
            dst_dir = folder / "_blur"
            dst_dir.mkdir(exist_ok=True)
            for p, _ in blurry:
                shutil.move(str(p), str(dst_dir / p.name))
            action = f"  -> 已移动到 {dst_dir}"

        worst = sorted(blurry, key=lambda x: x[1])[:3]
        detail = "，".join(f"{p.name}({s:.0f})" for p, s in worst)
        print(f"{folder.name:<40s} 总数 {len(scored):4d}  模糊 {len(blurry):3d}"
              f"  阈值 {threshold:5.1f}"
              f"{('  ' + detail) if detail else ''}{action}")

    print(f"\n[汇总] 共 {total_all} 张，判为模糊 {total_blur} 张"
          f"（阈值 {args.threshold:g}）")
    if not args.apply:
        print("这是预览模式，没有移动任何文件。确认阈值合适后加 --apply 再跑一次。")


if __name__ == "__main__":
    main()
