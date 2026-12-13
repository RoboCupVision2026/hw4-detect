import argparse
import sys
from pathlib import Path

from project import ROOT, add_prediction_options, predict, require_file


def main():
    parser = argparse.ArgumentParser(description="检测一张图片并保存带框的结果")
    parser.add_argument("image", nargs="?", type=Path, help="待检测图片的路径")
    add_prediction_options(parser)
    args = parser.parse_args()

    image = args.image
    if image is None and sys.stdin.isatty():
        entered_path = input("请输入图片路径（直接回车使用公交车示例图）：").strip()
        if len(entered_path) >= 2 and entered_path[0] == entered_path[-1] and entered_path[0] in ("'", '"'):
            entered_path = entered_path[1:-1]
        image = Path(entered_path) if entered_path else None

    image = require_file(parser, image or ROOT / "examples" / "bus.jpg")
    predict(parser, args, str(image), "detect_image")


if __name__ == "__main__":
    main()
