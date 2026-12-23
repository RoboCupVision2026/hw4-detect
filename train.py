"""检查 YOLO 标签，生成数据配置，并训练 YOLO11 检测模型。"""
import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"


def check_split(split, names):
    images = sorted((DATA / "images" / split).glob("*.jpg"))
    labels = DATA / "labels" / split
    if not images:
        raise ValueError(f"{split} 没有 JPG 图片，请先抽帧")
    counts = Counter()
    for image in images:
        label = labels / (image.stem + ".txt")
        if not label.exists():
            raise ValueError(f"缺少 {label}。确认是纯背景后可创建空 txt")
        for number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                category, *coords = line.split()
                cid = int(category)
                x, y, w, h = map(float, coords)
                if not (0 <= cid < len(names) and 0 < w <= 1 and 0 < h <= 1
                        and 0 <= x <= 1 and 0 <= y <= 1
                        and w / 2 - 1e-5 <= x <= 1 - w / 2 + 1e-5
                        and h / 2 - 1e-5 <= y <= 1 - h / 2 + 1e-5):
                    raise ValueError
            except ValueError:
                raise ValueError(f"{label} 第 {number} 行类别或坐标有误：{line}") from None
            counts[names[cid]] += 1
    if not counts:
        raise ValueError(f"{split} 没有任何目标框")
    print(split, len(images), "张图片，各类框数", dict(counts))
    missing = set(names) - set(counts)
    if missing:
        print(f"注意：{split} 尚未覆盖", sorted(missing))
    return {p.stem.split("__")[0] for p in images}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只校验数据并生成 data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--test", type=Path, help="使用指定权重评估独立测试集")
    args = parser.parse_args()
    names = (ROOT / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
    if not names or any(not n or n != n.strip() for n in names) or len(set(names)) != len(names):
        parser.error("classes.txt 每行填写一个不重复的类别名，去掉空行与首尾空格")
    splits = ["train", "val"]
    if args.test or any((DATA / "images/test").glob("*.jpg")):
        splits.append("test")
    batches = set()
    for split in splits:
        current = check_split(split, names)
        if current & batches:
            raise ValueError(f"拍摄批次跨集合：{current & batches}")
        batches.update(current)

    # JSON 数组也是合法 YAML，保持类别顺序与标注工具一致。
    config = DATA / "data.yaml"
    lines = [f"path: {json.dumps(DATA.as_posix(), ensure_ascii=False)}"]
    lines.extend(f"{s}: images/{s}" for s in splits)
    lines.append("names: " + json.dumps(names, ensure_ascii=False))
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.check:
        return

    from ultralytics import YOLO

    if args.test:
        model = YOLO(str(args.test))
        if list(model.names.values()) != names:
            raise ValueError("模型类别顺序与 classes.txt 不一致")
        model.val(data=str(config), split="test", workers=0)
        return

    model = YOLO("yolo11n.pt")
    model.train(data=str(config), imgsz=640, epochs=args.epochs, batch=args.batch,
                # 缓存训练图片，旋转增强配合实际拍摄的横放、倒置样本。
                workers=2, cache="ram", degrees=15, flipud=0.25,
                project=str(ROOT / "runs"), name="objects")
    print("训练权重：", model.trainer.best)


if __name__ == "__main__":
    main()
