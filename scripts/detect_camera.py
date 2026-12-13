import argparse
import subprocess
import sys
from pathlib import Path

from project import ROOT, TRAIN_RUNS, add_prediction_options, predict


DEFAULT_WEIGHTS = TRAIN_RUNS / "daily8_v1" / "weights" / "best.pt"


def main():
    parser = argparse.ArgumentParser(
        description="实时检测四种饮料、两款薯片、洗发水和沐浴露，默认置信度 40%，按 Q 结束"
    )
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号")
    parser.add_argument("--save", action="store_true", help="保存带检测框的视频")
    add_prediction_options(parser)
    parser.set_defaults(weights=DEFAULT_WEIGHTS, conf=0.40)
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("摄像头编号必须为非负整数")
    print(
        f"摄像头 {args.camera}，推理尺寸 {args.imgsz}，最低置信度 {args.conf:.0%}。在预览窗口按 Q 退出。",
        flush=True,
    )
    predict(parser, args, args.camera, "detect_camera", video=True, show=True, save=args.save)


if __name__ == "__main__":
    # VS Code 可能选中了全局 Python。用项目解释器重新运行，保留所有命令行参数。
    venv = ROOT / ".venv"
    python = venv / "Scripts" / "python.exe"
    if python.is_file() and Path(sys.prefix).resolve() != venv.resolve():
        print(f"切换到项目环境：{python}", flush=True)
        raise SystemExit(subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]]))
    main()
