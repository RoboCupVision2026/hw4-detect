import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "data.yaml"
PRETRAINED = ROOT / "models" / "yolo26n.pt"
RUNS = ROOT / "runs"
TRAIN_RUNS = RUNS / "train"
BEST = TRAIN_RUNS / "daily_objects" / "weights" / "best.pt"
SPLITS = ("train", "val", "test")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("请输入大于零的整数")
    return value


def probability(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("置信度必须在 0 到 1 之间")
    return value


def require_file(parser, path):
    if not path.is_file():
        parser.error(f"找不到文件：{path}")
    return path.resolve()


def add_prediction_options(parser):
    parser.add_argument("--weights", type=Path, help="模型权重，优先使用默认训练的 best.pt")
    parser.add_argument("--device", default="0", help="CUDA 显卡编号，也可以指定 cpu")
    parser.add_argument("--imgsz", type=positive_int, default=640, help="推理尺寸")
    parser.add_argument("--conf", type=probability, default=0.25, help="显示检测框的最低置信度")


def predict(parser, args, source, name, *, video=False, show=False, save=True):
    from ultralytics import YOLO

    weights = args.weights or (BEST if BEST.is_file() else PRETRAINED)
    weights = require_file(parser, weights)
    print(f"加载权重：{weights}", flush=True)
    model = YOLO(str(weights))
    results = model.predict(
        source=source,
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        save=save,
        show=show,
        show_labels=True,
        show_conf=True,
        project=str(RUNS),
        name=name,
        stream=video,
        verbose=not video,
    )
    if video:
        # stream=True 逐帧返回结果。遍历生成器才会执行检测和写入视频。
        frame_count = 0
        for frame_count, _ in enumerate(results, 1):
            if not show and frame_count % 120 == 0:
                print(f"已检测 {frame_count} 帧", flush=True)
        if not frame_count and not show:
            raise SystemExit("视频没有可检测的帧")
        if save and frame_count:
            videos = model.predictor.save_dir.iterdir()
            if not any(path.suffix.lower() in {".avi", ".mp4"} and path.stat().st_size > 0 for path in videos):
                raise SystemExit("检测结束，视频文件未成功写入")
    if save:
        print(f"输出目录：{model.predictor.save_dir}")
