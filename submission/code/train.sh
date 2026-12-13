#!/usr/bin/env bash
# 8 类 YOLO11s 训练脚本（从官方 yolo11s.pt 开始，200 轮）
# 用法：在提交文件夹根目录执行 bash code/train.sh
set -e
cd "$(dirname "$0")/.."

yolo detect train \
  model=yolo11s.pt \
  data=dataset/data.yaml \
  epochs=200 imgsz=640 batch=16 device=0 workers=8 amp=True \
  optimizer=SGD lr0=0.01 lrf=0.01 momentum=0.937 weight_decay=0.0005 \
  warmup_epochs=3 cos_lr=True patience=40 close_mosaic=20 \
  degrees=180 translate=0.1 scale=0.5 fliplr=0.5 flipud=0.5 \
  mixup=0.0 hsv_h=0.015 hsv_s=0.6 hsv_v=0.4 seed=0 deterministic=True \
  project=runs name=objects
