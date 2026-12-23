# 基于 YOLO11 的饮料与零食目标检测

计算机视觉培训作业。自录视频、自建数据集，用 YOLO11 完成 8 类目标的实时检测，窗口显示检测框，终端同步打印目标中心的像素坐标。

作者：许原硕、李昕锐

## 1. 实现的功能

- 摄像头或视频文件输入，实时画出检测框并标注类别与置信度；
- 终端按固定间隔打印每个目标的类别、中心像素坐标、框的左上/右下坐标和置信度；
- 支持多目标同时检测，画面内可同时出现多个类别的物品；
- 可选的目标跟踪与框平滑，移动和旋转物体时框不会逐帧跳动；
- 支持保存带框视频，方便生成演示材料。

## 2. 运行环境

| 项目 | 版本 |
|---|---|
| 系统 | Ubuntu 22.04.5 LTS |
| GPU | NVIDIA RTX 5070 Laptop 12GB |
| 驱动 | 620.73.04（open kernel module） |
| CUDA | 13.0（PyTorch 自带 UMD 13.5） |
| Python | 3.10.22（conda 环境 yolo11） |
| PyTorch | 2.14.1+cu130 |
| Ultralytics | 8.4.247 |
| OpenCV | 5.1.0 |

依赖安装：

```bash
conda create -n yolo11 python=3.10 -y
conda activate yolo11
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install ultralytics opencv-python pyyaml
```

## 3. 数据集

### 3.1 类别

| id | 名称 | 物品 |
|---|---|---|
| 0 | red_water | 红标瓶装水（农夫山泉） |
| 1 | green_water | 绿标瓶装水（怡宝、农夫山泉绿标） |
| 2 | cola | 可口可乐 |
| 3 | sprite | 雪碧 |
| 4 | shampoo | 泵头洗发水 |
| 5 | chips_original | 乐事薯片原味 |
| 6 | chips_tomato | 乐事薯片番茄味 |
| 7 | iced_tea | 冰红茶 |

### 3.2 采集

手机竖屏拍摄，分辨率 720×1280，共 42 段视频，每段 10–40 秒。覆盖以下变化：

- 姿态：直立、横放、倒置、倾斜、手持、旋转；
- 距离：近景为主，补充部分中远景；
- 背景：木质桌面、地板、显示器前、纸巾和杂物较多的环境；
- 组合：可乐与水、雪碧与绿瓶水、冰红茶与薯片等同框场景，用于学习类别边界。

### 3.3 处理流程

```
raw/  原始视频
  ↓ extract_frames.py    2fps 抽帧 + 相邻帧去重
frames/  图片 + YOLO 标签
  ↓ filter_blur.py       Laplacian 方差过滤模糊帧
  ↓ auto_label.py        自动预标注（COCO bottle 检测 + 颜色规则）
  ↓ 人工修正              labelImg 逐帧检查，修框和改类别
  ↓ build_dataset.py     按视频划分 train/val，避免相邻帧泄漏
newdataset/  train 1090 张 / val 323 张
```

说明：

- 划分以**视频为单位**，同一段视频的帧不会同时出现在训练集和验证集，防止指标虚高；
- 自动预标注只用于减少重复劳动，所有边界框都经过人工检查；
- 标注文件为 YOLO 格式，每行 `class_id cx cy w h`，坐标归一化到 0–1。

### 3.4 验证集分布

| 类别 | 验证图片 | 实例数 |
|---|---:|---:|
| red_water | 56 | 56 |
| green_water | 60 | 61 |
| cola | 58 | 58 |
| sprite | 40 | 40 |
| shampoo | 33 | 33 |
| chips_original | 34 | 34 |
| chips_tomato | 24 | 24 |
| iced_tea | 33 | 33 |
| 合计 | 323 | 339 |

## 4. 训练

使用 COCO 预训练的 YOLO11s 微调，从头训练 150 轮，第 94 轮取得最佳结果，40 轮无提升后早停于第 134 轮，耗时约 49 分钟。

```bash
yolo detect train \
  model=yolo11s.pt \
  data=config/data.yaml \
  epochs=150 \
  imgsz=896 \
  batch=8 \
  device=0 \
  workers=8 \
  patience=40 \
  degrees=30 \
  scale=0.7 \
  hsv_h=0.02 \
  hsv_s=0.5 \
  hsv_v=0.5 \
  mosaic=0.8 \
  close_mosaic=15 \
  copy_paste=0.3 \
  cos_lr=True \
  multi_scale=0.4 \
  cache=ram \
  project=runs \
  name=v10
```

关键参数的选择理由：

- `imgsz=896`：洗发水泵头、瓶身文字等细节在 640 下会糊掉，896 下仍可辨认；
- `hsv_s=0.5`：可乐与红标瓶装水颜色接近，饱和度增强过强会破坏这一判别线索，因此比默认值调低；
- `degrees=30`：手持旋转和横放场景较多，需要更大的旋转扰动；
- `copy_paste=0.3`：把目标贴到不同背景，迫使模型依赖形状而不是背景；
- `mosaic=0.8` 配合 `close_mosaic=15`：前期增强尺度变化，最后 15 轮关闭 mosaic，让定位收敛更准。

## 5. 结果

### 5.1 总体指标

| 指标 | 数值 |
|---|---:|
| Precision | 0.880 |
| Recall | 0.788 |
| mAP50 | 0.829 |
| mAP50-95 | 0.538 |

### 5.2 各类指标

| 类别 | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| red_water | 0.905 | 1.000 | 0.985 | 0.725 |
| green_water | 0.775 | 0.705 | 0.722 | 0.515 |
| cola | 0.897 | 0.879 | 0.928 | 0.627 |
| sprite | 0.925 | 0.825 | 0.880 | 0.641 |
| shampoo | 0.977 | 1.000 | 1.000 | 0.833 |
| chips_original | 0.933 | 0.706 | 0.865 | 0.384 |
| chips_tomato | 0.759 | 0.526 | 0.535 | 0.191 |
| iced_tea | 0.866 | 0.667 | 0.721 | 0.386 |

训练曲线、混淆矩阵与 PR 曲线见 `docs/`：

- `docs/results.svg`
- `docs/confusion_matrix.svg`
- `docs/BoxPR_curve.svg`
- `docs/val_batch0_pred.jpg`

## 6. 使用方法

### 6.1 摄像头演示

```bash
cd src
python infer.py --source 0 --conf 0.30
```

窗口左上角显示 FPS，每个目标画出绿色框、中心红点，框上方是中文名称和置信度，例如 `农夫山泉红瓶 0.96`；终端按 `--print-interval` 的间隔打印：

```
冰红茶 0.91         center=( 384, 532) box=(318, 236, 451, 828)
农夫山泉红瓶 0.88   center=( 742, 405) box=(690, 233, 795, 578)
```

### 6.2 视频文件

```bash
python infer.py --source ../demo/test.mp4 --conf 0.30 --save ../demo/out.mp4
```

### 6.3 参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--source` | `0` | 摄像头编号、视频路径或 RTSP/HTTP 地址 |
| `--model` | `weights/best.pt` | 权重路径 |
| `--conf` | 0.30 | 置信度下限，低于该值的框不输出 |
| `--iou` | 0.5 | NMS 的 IoU 阈值 |
| `--imgsz` | 960 | 推理分辨率，降低可提速但小目标会漏 |
| `--print-interval` | 0.5 | 终端打印间隔（秒） |
| `--save` | 无 | 保存带框视频的路径 |
| `--show` | 1 | 是否弹出窗口，0 为关闭 |
| `--smooth` | 0.6 | 框平滑系数，越大越稳但跟随越慢 |
| `--no-track` | 关闭 | 加此参数关闭跟踪，查看原始逐帧结果 |

按 `ESC` 或 `q` 退出。

## 7. 目录结构

```
.
├── README.md
├── requirements.txt
├── config/
│   ├── data.yaml          数据集路径与类别定义
│   └── classes.txt        labelImg 使用的类别表
├── src/
│   ├── infer.py           推理演示：窗口画框 + 终端坐标
│   ├── extract_frames.py  抽帧与去重
│   ├── filter_blur.py     模糊帧过滤
│   ├── auto_label.py      自动预标注
│   ├── build_dataset.py   按视频划分数据集
│   └── preview_labels.py  标注结果可视化检查
├── weights/
│   └── best.pt            YOLO11s 训练权重（19 MB）
├── docs/
│   ├── results.svg
│   ├── confusion_matrix.svg
│   ├── BoxPR_curve.svg
│   ├── val_batch0_pred.jpg
│   └── results.csv
└── demo/
    └── demo.mp4           演示录屏
```

## 8. 复现步骤

1. 按第 2 节安装依赖；
2. 将自录视频放入 `raw/`，执行 `python src/extract_frames.py`；
3. 执行 `python src/filter_blur.py --adaptive --apply` 过滤模糊帧；
4. 执行 `python src/auto_label.py` 生成预标注，再用 labelImg 人工检查修正；
5. 执行 `python src/build_dataset.py` 生成 train/val 划分；
6. 按第 4 节命令训练；
7. 用 `python src/infer.py --source 0 --conf 0.30` 验证效果。

权重已包含在 `weights/best.pt`，只想看效果可跳过 2–6 步，直接执行第 7 步。

## 9. 与评分标准的对应

| 评分项 | 本项目情况 | 依据 |
|---|---|---|
| 基础检测 5 分 | 竖直摆放的矿泉水稳定检出，窗口画框、终端打印坐标 | 第 5 节指标，`red_water` mAP50 0.985 |
| 新增类别 5 分 | 矿泉水之外 7 类：绿瓶水、可乐、雪碧、洗发水、薯片原味、薯片番茄、冰红茶 | 第 3.1 节类别表 |
| 同类款式 4 分 | 农夫山泉红瓶/绿瓶；乐事原味/番茄味 | 演示画面标签分别显示品牌与口味 |
| 多角度 4 分 | 竖放、倾斜、横放、倒置均有训练与验证样本 | 第 3.2 节采集说明 |
| 实际效果 2 分 | 复杂背景、不同距离、多物品同框场景均有覆盖 | 第 3.2、5 节 |

演示画面中的名称直接可区分款式，例如：

```
农夫山泉红瓶 0.96
绿瓶水 0.88
乐事原味 0.92
乐事番茄 0.87
```

## 10. 演示视频

`demo/demo.mp4`，1080×1850，约 70 秒，画面同时包含检测窗口和终端坐标输出，覆盖：

1. 竖直矿泉水基础检测；
2. 新增类别（可乐、雪碧、冰红茶、洗发水、薯片）；
3. 同类款式区分：`red_water` 与 `green_water` 对应农夫山泉红瓶/绿瓶，`chips_original` 与 `chips_tomato` 对应乐事原味/番茄味；
4. 不同角度：旋转、横放；
5. 复杂背景与多物品同框。

画面标签使用模型内部的英文类名，与第 3.1 节的类别表一一对应；后加入的中文显示名（如 `农夫山泉红瓶 0.96`）在 `src/infer.py` 的 `DISPLAY` 中配置，重新运行即可看到。

## 11. 已知限制

- 固定 8 类闭集检测，画面中的其他饮料或零食不会被识别，也不会报成这 8 类；
- 训练数据以近景为主，目标高度低于画面 1/5 时召回下降明显，演示时建议让目标占画面 1/4 以上；
- `chips_tomato` 与 `chips_original` 包装高度相似，番茄味的 mAP50 只有 0.535，是当前最弱的一类；
- 每类主要覆盖一到两个品牌，更换包装后需要补拍数据重新训练。
