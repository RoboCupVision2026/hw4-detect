#!/usr/bin/env python3
"""03 CPU 训练 (YOLO11n + 冻结 backbone)
用法:
  .venv/bin/python scripts/03_train.py                 # 默认 120 epochs
  .venv/bin/python scripts/03_train.py 60              # 指定 epochs
  .venv/bin/python scripts/03_train.py 120 resume      # 中断后从上次继续
"""
import shutil
import sys
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    resume = len(sys.argv) > 2 and sys.argv[2] == "resume"
    yaml = ROOT / "data" / "dataset.yaml"
    if not yaml.exists():
        sys.exit("data/dataset.yaml 不存在, 先运行 02_prep_dataset.py")

    n_img = len(list((ROOT / "data" / "dataset" / "images" / "train").glob("*.jpg")))
    print(f"训练集 {n_img} 张, epochs={epochs}, CPU 训练, 预计 1~4 小时 (每 epoch 约 {n_img // 8} 步)")

    model = YOLO(str(ROOT / "models" / "yolo11n.pt"))
    t0 = time.time()
    model.train(
        data=str(yaml),
        epochs=epochs,
        imgsz=640,
        batch=8,
        device="cpu",
        workers=4,
        freeze=10,          # 冻结 backbone 前 10 层, 提速且防过拟合
        patience=30,        # 30 epoch 无提升提前停止
        seed=0,
        amp=False,
        resume=resume,
        project=str(ROOT / "runs"),
        name="hw4",
    )
    dt = time.time() - t0
    print(f"[完成] 耗时 {dt / 3600:.2f} 小时")

    best = ROOT / "runs" / "hw4" / "weights" / "best.pt"
    if best.exists():
        (ROOT / "models").mkdir(exist_ok=True)
        shutil.copy(best, ROOT / "models" / "hw4_best.pt")
        print(f"[权重] 已复制 -> models/hw4_best.pt")
    print("[下一步] 录演示视频后运行 scripts/04_demo.py, 或先用 04_demo.py 开摄像头看效果")


if __name__ == "__main__":
    main()
