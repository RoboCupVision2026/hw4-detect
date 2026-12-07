# 视觉组第 4 次作业 · 日常物品目标检测

## 提交信息

- 姓名：赵冠棋
- 学号：2253715275

## 1. 项目概述

- 任务：检测日常物品，包括矿泉水、可乐、雪碧、果茶、海之言和薯片罐等 8 个类别，并区分同类商品的不同款式。
- 模型：`YOLO26n`，基于 Ultralytics 8.4.226 训练。
- 流程：按《YOLO 物品检测实操手册》完成拍摄 → 抽帧 → MakeSense 标注 → 数据校验 → Kaggle T4 训练 → 本地 CPU 演示。
- 正式训练：Kaggle GPU（Tesla T4），60 epochs，imgsz 640，batch 16。
- 演示：本地 CPU，对一段未参与训练的新场景视频做检测。

## 2. 文件构成

| 文件 / 目录 | 说明 |
|---|---|
| `README.md` | 本文件：运行方法、类别、场景、结果摘要 |
| `REPORT.md` | 详细实验报告：数据、训练、指标、失败例、局限 |
| `requirements.txt` | 运行依赖 |
| `weights/best.pt` | 训练完成的模型权重 |
| `demo/demo.mp4` | 带框演示视频（中文类别名 + 置信度） |
| `demo/demo_frame.jpg` | 演示视频抽帧示例 |
| `results/` | `results.csv`、训练曲线、混淆矩阵、验证/预测图 |
| `data/images/` | 训练/验证/测试图片（420 / 30 / 30） |
| `data/labels/` | 对应 YOLO 标签（390 / 30 / 30） |
| `data/data.yaml` | 数据集配置（相对路径） |
| `data/README.md` | 数据集说明、统计、划分、角度覆盖 |
| `data/classes.txt` | 8 个类别名（行序即类别编号） |
| `data/negatives.txt` | 负样本清单 |
| `scripts/train_commands.md` | 复现训练/评估/预测的命令 |
| `scripts/render_demo_zh.py` | 中文标签 demo 渲染脚本 |

> 图片和标签已随仓库提交到 `data/images/`、`data/labels/`；`data/README.md` 记录了数据来源、数量与划分。

## 3. 运行方法

安装依赖：

```bash
pip install -r requirements.txt
```

用 `best.pt` 对视频推理：

```bash
yolo predict model=weights/best.pt source=path/to/video.mp4 \
  imgsz=640 conf=0.25 device=0 save=True project=runs name=demo
```

参数说明：

| 参数 | 说明 |
|---|---|
| `model` | 模型权重路径 |
| `source` | 图片、视频或目录 |
| `imgsz=640` | 推理输入尺寸 |
| `conf=0.25` | 置信度阈值 |
| `device=0` | GPU 编号；纯 CPU 用 `device=cpu` |
| `save=True` | 保存带框结果 |
| `project` / `name` | 输出目录 |

CPU 本地运行：

```bash
yolo predict model=weights/best.pt source=path/to/video.mp4 \
  imgsz=640 conf=0.25 device=cpu save=True project=runs name=demo
```

检测结果默认在 `runs/demo/`。

> `demo/demo.mp4` 已经是带中文框的成品，**不要作为再次推理的输入**；要重新推理请用原始视频。
> 直接 `yolo predict` 时，Ultralytics 使用模型内置的英文类名；中文渲染脚本见 `scripts/render_demo_zh.py`。

## 4. 支持的物品类别与款式

| id | 模型标签 | 中文显示名 | 说明 |
|---:|---|---|---|
| 0 | `coke_bottle` | 可口可乐 | 可乐瓶 |
| 1 | `sprite_bottle` | 雪碧 | 雪碧瓶 |
| 2 | `tea_bottle` | 果茶 | 果茶瓶 |
| 3 | `blue_bottle` | 海之言 | 蓝色饮料瓶 |
| 4 | `red_water_bottle` | 农夫山泉（红） | 矿泉水款式 |
| 5 | `green_water_bottle` | 农夫山泉（绿） | 矿泉水款式 |
| 6 | `red_chip_can` | 乐事薯片（红罐） | 薯片罐 |
| 7 | `pink_chip_can` | 乐事薯片（粉罐） | 薯片罐 |

> 模型内部使用英文标签；`demo/demo.mp4` 已按上表中文名渲染。

## 5. 已覆盖的摆放角度与测试场景

- **摆放角度**：竖放、倾斜、横放；倒置未单独验证。
- **背景**：瓷砖地板、椅子/坐垫、书桌、置物架、格子桌布大桌、窗台、黄色台面、带花纹墙纸的新桌面等。
- **拍摄条件**：不同距离（近/中/远）、不同朝向、部分遮挡和多物品同框；含强光、偏暗和阴影场景。
- **演示场景**：蓝色桌面 + 花纹墙纸，未参与训练的新场景，包含多物体同框与不同摆放角度。

## 6. 实际检测效果

正式训练 `gpu_run`（Tesla T4，60 epochs）：

| 数据集 | 图像数 | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| val（s07） | 30 | 0.917 | 0.919 | **0.982** | **0.947** |
| test（s16） | 30 | 0.979 | 0.989 | **0.999** | **0.946** |

说明：

- val 覆盖 6 类（无 `blue_bottle`、`green_water_bottle`）；test 覆盖 5 类（无 `coke_bottle`、`sprite_bottle`、`red_chip_can`）。
- test 的 0.999 偏高：s16 的地板场景与训练集 s14/s15 较接近，且 test 只有 30 张。
- 演示视频在 CPU 上约 28 ms/帧；能检出雪碧、果茶、海之言、乐事薯片（红/粉罐）；农夫山泉（绿）在约 10 秒处被误判为农夫山泉（红）。
- 典型失败：农夫山泉（红）与（绿）在横放/低对比时易混；演示视频约 10 秒处绿瓶被误判为红瓶。

## 7. 对应评分点

| 评分项 | 本项目情况 |
|---|---|
| 基础检测 | 矿泉水瓶在竖放、倾斜、横放场景均可检测 |
| 新增物品类别 | 可口可乐、雪碧、果茶、海之言、薯片罐等，超过 3 类 |
| 同类商品不同款式 | 农夫山泉（红/绿）、海之言；乐事薯片（红/粉罐） |
| 多角度检测 | 覆盖竖放、倾斜、横放；倒置未单独验证 |
| 实际检测效果 | 新场景演示、复杂背景、多物品同框；存在农夫山泉（红/绿）混淆的失败例 |

> 评分由课程老师根据演示和说明文档评定，本表只说明已实现的功能。

## 8. 数据与训练

数据：16 段视频（s01–s16），其中 s10 为空场景负样本；正样本 450 张（15 段 × 30），负样本 30 张。

| split | 图像 | 正样本 | 负样本 | 标签 | 批次 |
|---|---:|---:|---:|---:|---|
| train | 420 | 390 | 30 | 390 | s01–s06、s08、s09、s11–s15 |
| val | 30 | 30 | 0 | 30 | s07 |
| test | 30 | 30 | 0 | 30 | s16 |

正式训练命令（Kaggle T4）：

```bash
yolo detect train model=yolo26n.pt \
  data=/kaggle/working/dataset/data.yaml \
  epochs=60 imgsz=640 batch=16 device=0 workers=2 \
  project=/kaggle/working/runs name=gpu_run patience=20 plots=True
```

本地 CPU 冒烟（仅验证流程，不作为效果模型）：

```bash
yolo detect train model=yolo26n.pt data=data/data.yaml \
  epochs=1 imgsz=416 batch=4 device=cpu workers=0 \
  project=runs name=cpu_run plots=True
```

## 9. 已知局限

1. val/test 各只有 30 张，且来自同一批拍摄场景，指标偏乐观。
2. test 未覆盖可口可乐、雪碧、乐事薯片（红罐）；val 未覆盖海之言、农夫山泉（绿）。
3. 农夫山泉（红）与（绿）在特定角度/光线下会混淆。
4. 训练集仅 450 张，跨场景泛化能力有限；倒置角度未单独验证。
5. 模型内置英文标签；直接 `yolo predict` 重跑时默认显示英文类名，仓库内 demo 为中文预渲染版。

## 10. 参考

- 课程作业要求（视觉组第 4 次作业）
- 《YOLO 物品检测实操手册》
- Ultralytics Docs：https://docs.ultralytics.com
