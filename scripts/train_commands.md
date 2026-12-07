# 复现训练 / 评估 / 预测命令

## 环境

- Python：Kaggle 3.13.16；本地 3.14.4
- Ultralytics：8.4.226
- 正式训练 GPU：Tesla T4（Kaggle）

## 安装

```bash
pip install -r requirements.txt
```

## 本地 CPU 冒烟（仅验证流程）

```bash
yolo detect train model=yolo26n.pt data=data/data.yaml \
  epochs=1 imgsz=416 batch=4 device=cpu workers=0 \
  project=runs name=cpu_run plots=True
```

## 正式训练（GPU）

在仓库根目录运行（`data/data.yaml` 使用相对路径）：

```bash
yolo detect train model=yolo26n.pt \
  data=data/data.yaml \
  epochs=60 imgsz=640 batch=16 device=0 workers=2 \
  project=runs name=gpu_run patience=20 plots=True
```

## 验证 / 测试

```bash
yolo detect val model=weights/best.pt data=data/data.yaml split=val imgsz=640 batch=16 device=0
yolo detect val model=weights/best.pt data=data/data.yaml split=test imgsz=640 batch=16 device=0
```

## 预测视频

```bash
yolo predict model=weights/best.pt source=path/to/video.mp4 \
  imgsz=640 conf=0.25 device=0 save=True project=runs name=demo
```
