# 日常物品目标检测（视觉组第 4 次作业）实验报告

> 交付物：`weights/best.pt`、本报告、`demo/demo.mp4`。
> 数据：`data/`（图片、标签、统计、类别、划分）。
> 训练：Kaggle Tesla T4；本地 CPU 只做流程验证。

## 0. 摘要

- 任务：8 类日常物品检测，区分矿泉水/薯片罐的不同款式。
- 模型：YOLO26n（2.5M 参数），Ultralytics 8.4.226。
- 数据：16 段视频，450 张正样本 + 30 张负样本；train 420 / val 30 / test 30。
- 结果：val mAP50 0.982 / mAP50-95 0.947；test mAP50 0.999 / mAP50-95 0.946（test 仅 5 类）。
- 演示：新场景视频，本地 CPU 约 28 ms/帧；主要失败为农夫山泉（红/绿）混淆。

## 1. 数据采集与清洗

### 1.1 采集

- 手机拍摄，1080p / 约 30fps，横屏，共 **16 段**视频（s01–s16），每段约 16–31 秒。
- 场景覆盖：瓷砖地板、椅子/坐垫、书桌、置物架、格子桌布大桌、窗台、黄色台面、花纹墙纸桌面等。
- 光照覆盖：常亮、偏暗、强光/阴影、窗边逆光。
- 角度覆盖：竖放、倾斜、横放；部分片段含遮挡、出画和多物品同框。
- **s10 是空场景**，只用于负样本（无目标）。

### 1.2 抽帧与筛选

- 使用 FFmpeg 按 `fps=2` 抽帧，命名 `sXX_XXXXX.jpg`。
- 每段按时间顺序筛选约 30 张，保留清晰帧并故意保留少量模糊/暗光难例。
- 最终：正样本 **450 张**（15 段 × 30），负样本 **30 张**（s10）。
- 负样本不创建 TXT，训练时按背景图处理。

### 1.3 划分

按拍摄批次整段划分，避免同一段视频的近似帧跨集合：

| split | 图像 | 正样本 | 负样本 | 标签 | 批次 |
|---|---:|---:|---:|---:|---|
| train | 420 | 390 | 30 | 390 | s01–s06、s08、s09、s11–s15 |
| val | 30 | 30 | 0 | 30 | s07 |
| test | 30 | 30 | 0 | 30 | s16 |

## 2. 类别体系

| id | 标签 | 中文显示名 | 类别族 |
|---:|---|---|---|
| 0 | `coke_bottle` | 可口可乐 | 碳酸饮料 |
| 1 | `sprite_bottle` | 雪碧 | 碳酸饮料 |
| 2 | `tea_bottle` | 果茶 | 茶饮料 |
| 3 | `blue_bottle` | 海之言 | 蓝色饮料 |
| 4 | `red_water_bottle` | 农夫山泉（红） | 矿泉水 |
| 5 | `green_water_bottle` | 农夫山泉（绿） | 矿泉水 |
| 6 | `red_chip_can` | 乐事薯片（红罐） | 薯片 |
| 7 | `pink_chip_can` | 乐事薯片（粉罐） | 薯片 |

标注框总数 1650：

| 类别 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 框数 | 208 | 145 | 270 | 180 | 241 | 178 | 164 | 264 |

## 3. 训练

### 3.1 正式训练（Kaggle T4）

```bash
yolo detect train model=yolo26n.pt \
  data=/kaggle/working/dataset/data.yaml \
  epochs=60 imgsz=640 batch=16 device=0 workers=2 \
  project=/kaggle/working/runs name=gpu_run patience=20 plots=True
```

| 项目 | 值 |
|---|---|
| 环境 | Python 3.13.16 / Ultralytics 8.4.226 / torch 2.11.0+cu130 |
| GPU | Tesla T4 14912MiB（单卡） |
| epochs | 60 |
| imgsz / batch | 640 / 16 |
| 训练时长 | 322 秒（约 5.4 分钟，约 0.09 GPU 小时） |
| 权重 | `weights/best.pt`（5.2 MB） |

### 3.2 本地 CPU 冒烟

```bash
yolo detect train model=yolo26n.pt data=data/data.yaml \
  epochs=1 imgsz=416 batch=4 device=cpu workers=0 \
  project=runs name=cpu_run plots=True
```

1 epoch，约 47 秒；val mAP50 0.488 / mAP50-95 0.352。**仅用于验证数据与流程，不作为效果模型。**

## 4. 结果

### 4.1 val（s07，30 图 / 177 框）

| 类别 | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| coke_bottle | 0.854 | 0.977 | 0.994 | 0.970 |
| sprite_bottle | 0.974 | 1.000 | 1.000 | 0.987 |
| tea_bottle | 0.984 | 1.000 | 1.000 | 0.970 |
| red_water_bottle | 0.988 | 0.871 | 0.981 | 0.941 |
| red_chip_can | 0.744 | 1.000 | 0.951 | 0.924 |
| pink_chip_can | 0.956 | 0.667 | 0.964 | 0.892 |
| **all** | **0.917** | **0.919** | **0.982** | **0.947** |

最佳轮次为第 53 轮：mAP50 0.9817 / mAP50-95 0.9488；第 60 轮为 0.9802 / 0.9433。
val 不含 `blue_bottle`、`green_water_bottle`，这两类没有 val 指标。

### 4.2 test（s16，30 图 / 150 框）

| 类别 | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| tea_bottle | 1.000 | 0.976 | 1.000 | 0.981 |
| blue_bottle | 0.984 | 1.000 | 1.000 | 0.861 |
| red_water_bottle | 0.959 | 1.000 | 0.998 | 0.912 |
| green_water_bottle | 0.967 | 0.971 | 0.998 | 0.981 |
| pink_chip_can | 0.983 | 1.000 | 1.000 | 0.994 |
| **all** | **0.979** | **0.989** | **0.999** | **0.946** |

test 不含 `coke_bottle`、`sprite_bottle`、`red_chip_can`。
test 的 0.999 偏高：s16 的地板场景与 train 的 s14/s15 较接近，且 test 只有 30 张。

### 4.3 收敛与过拟合

- 第 7 轮 mAP50 已到 0.93，第 21 轮到 0.97，之后进入平台期。
- train box_loss 与 val box_loss 都在 0.30–0.31；val cls_loss 稳定在 0.62 左右，没有持续上升。
- 未观察到明显过拟合；`best.pt` 取第 53 轮。

## 5. 演示

- 视频：`demo/demo.mp4`，21.6 秒，1080p / 约 30fps，新场景（蓝色桌面 + 花纹墙纸）。
- 推理：本地 CPU，约 27.8 ms/帧；检测到雪碧、果茶、海之言、乐事薯片（红/粉罐）；农夫山泉（绿）在约 10 秒处被误判为农夫山泉（红）。
- 每个结果均显示目标框、中文类别名和置信度。
- 失败点：约 10 秒处，站立的农夫山泉（绿）被误判为农夫山泉（红）0.41，绿瓶漏检。

## 6. 典型失败案例

1. **农夫山泉（红/绿）混淆**
   - test 图 `s16_00020.jpg`：横放的农夫山泉（绿）被识别为农夫山泉（红）0.37，绿瓶漏检。
   - 演示视频约 10 秒：站立的农夫山泉（绿）被识别为农夫山泉（红）0.41。
   - 原因：透明瓶身 + 彩色标签，在横放、低对比、反光时标签信息不足。
2. **pink_chip_can 召回偏低**
   - val 召回 0.667（27 个目标漏检约 1/3）；test 中召回 1.0，说明与场景/角度有关。
3. **red_chip_can 精确率偏低**
   - val 精确率 0.744，存在误检。

## 7. 评分点对应

| 评分项 | 本项目情况 |
|---|---|
| 基础检测 | 矿泉水竖放、倾斜、横放均可检测 |
| 新增类别 | 可口可乐、雪碧、果茶、海之言、薯片罐等 |
| 同类款式 | 农夫山泉（红/绿）、海之言；乐事薯片（红/粉罐） |
| 多角度 | 覆盖竖放、倾斜、横放；倒置未单独验证 |
| 实际效果 | 新场景演示、复杂背景、多物品同框；有农夫山泉（红/绿）混淆失败例 |

## 8. 局限

1. val/test 各仅 30 张，来自同一批拍摄场景，指标偏乐观。
2. test 未覆盖 3 类，val 未覆盖 2 类，类别评估不完整。
3. 农夫山泉（红/绿）在特定角度和光线下混淆。
4. 训练集 450 张，跨场景泛化有限；倒置角度未验证。
5. 模型内置英文标签；直接 `yolo predict` 重跑时默认英文类名，仓库内 demo 为中文预渲染版。

## 9. 复现

1. 按 `data/README.md` 准备数据集，生成 `data/data.yaml`；
2. GPU 训练：
   ```bash
   yolo detect train model=yolo26n.pt data=data/data.yaml \
     epochs=60 imgsz=640 batch=16 device=0 workers=2 \
     project=runs name=gpu_run patience=20 plots=True
   ```
3. 评估：
   ```bash
   yolo detect val model=weights/best.pt data=data/data.yaml split=test imgsz=640 batch=16 device=0
   ```
4. 预测：
   ```bash
   yolo predict model=weights/best.pt source=path/to/video.mp4 imgsz=640 conf=0.25 device=0 save=True
   ```

## 10. 参考

- 课程作业要求（视觉组第 4 次作业）
- 《YOLO 物品检测实操手册》
- Ultralytics Docs：https://docs.ultralytics.com
