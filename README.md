# RoboCup HW4 五类商品检测

在自采图像中用 YOLO26n 检测两款瓶装水、两种薯片包装和护发素。`objects_full_v1` 从官方 `yolo26n.pt` 初始化，`objects_full_v1-2` 从 v1 的最佳权重继续微调。提交使用 v1-2 权重。

## 同条件测试结果

本报告沿用 2026-12-05 的同条件测试指标与逐图对照。本次核对的 test 标签含多目标画面的返工，早期 v1 的 123 框测试保留在历史记录中。

| 指标 | v1 | v1-2 | 变化（百分点） |
| --- | ---: | ---: | ---: |
| Precision | 0.9038 | 0.8422 | -6.2 |
| Recall | 0.6923 | 0.8514 | +15.9 |
| mAP50 | 0.8417 | 0.9044 | +6.3 |
| mAP50–95 | 0.5370 | 0.5951 | +5.8 |

测试集共 53 张图、128 个标注目标。v1-2 的综合检测效果 mAP50–95 提高 5.8 个百分点（0.5370 → 0.5951）。预测正确率下降，目标检出率提高。

![评估指标对比][fig-metrics]

两版权重使用同一组测试图片、人工框和验证参数。`split=test`，`imgsz=640`，`batch=4`，`device=0`，`workers=0`，`conf=0.001`，`iou=0.7`。

验证的 `conf` 控制哪些候选框可用于计算 PR 曲线，`iou` 用于预测后处理。Precision 和 Recall 是 Ultralytics 按平均 F1 曲线选取工作点后的类别平均值。AP50 使用 IoU 0.50 的 PR 曲线，AP50–95 对 0.50 至 0.95（步长 0.05）的 AP 取平均，mAP 再按类别取平均。

### 逐类对比

![各类别 AP50–95 对比][fig-classes]

| 类别 | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| 农夫山泉（water_brand_a） | 0.9053 → 0.7548 | 0.6885 → 0.7869 | 0.8261 → 0.7915 | 0.5507 → 0.5257 |
| 怡宝（water_brand_b） | 0.8047 → 0.9605 | 0.9618 → 0.8119 | 0.9559 → 0.9407 | 0.6400 → 0.6989 |
| 乐事墨西哥鸡汁番茄味（chips_flavor_a） | 0.8090 → 0.8288 | 0.8750 → 0.9083 | 0.8905 → 0.9322 | 0.4848 → 0.5991 |
| 乐事黄瓜味（chips_flavor_b） | 1.0000 → 0.8206 | 0.9364 → 0.7500 | 0.9703 → 0.8573 | 0.6568 → 0.5151 |
| 护发素（shampoo） | 1.0000 → 0.8464 | 0.0000 → 1.0000 | 0.5659 → 1.0000 | 0.3528 → 0.6369 |

表内数值按 v1 → v1-2 排列。

按 AP50–95，3 类提高，2 类下降。护发素（shampoo）提升最大（+28.4 个百分点）。下降项为农夫山泉（water_brand_a）（-2.5 个百分点）、乐事黄瓜味（chips_flavor_b）（-14.2 个百分点）。

护发素在测试集仅有 5 个标注目标，样本量有限。

## 同图检测框与置信度

左列为 v1，右列为 v1-2。绿实线是人工框，橙虚线是预测框。两版预测均取 `conf=0.25`，同类框按 IoU 由高到低一对一匹配，IoU ≥ 0.5 计为检出。剩余预测框计误框，剩余人工框计漏检。

先按逐图 F1 增量排序，持平时再按已匹配框的平均 IoU 增量排序。其中 28/53 张有改善。下图展示按改善排序选出的 6 张。表中 IoU 和置信度仅对两版均有同类重叠预测的共同人工目标取平均。

![测试样本框选对照，第 1 页][fig-boxes-1]

| 测试图 | 误框数 | 漏检数 | 框重合度（IoU） | 置信度 |
| --- | ---: | ---: | ---: | ---: |
| `p03_00001.jpg` | 2 → 0 | 2 → 0 | 0.84 → 0.87 | 0.80 → 0.80 |
| `s03_00019.jpg` | 1 → 0 | 0 → 0 | 0.66 → 0.70 | 0.66 → 0.89 |
| `s03_00018.jpg` | 1 → 0 | 0 → 0 | 0.83 → 0.85 | 0.66 → 0.60 |

本页 3 张图的误检减少，1 张图的漏检减少。

有 1 张图的预测框更贴近人工标注，同时置信度下降。

![测试样本框选对照，第 2 页][fig-boxes-2]

| 测试图 | 误框数 | 漏检数 | 框重合度（IoU） | 置信度 |
| --- | ---: | ---: | ---: | ---: |
| `s03_00023.jpg` | 1 → 0 | 0 → 0 | 0.92 → 0.85 | 0.83 → 0.88 |
| `p03_00021.jpg` | 0 → 0 | 4 → 3 | 0.85 → 0.84 | 0.78 → 0.87 |
| `s13_00077.jpg` | 2 → 0 | 1 → 1 | 0.79 → 0.84 | 0.64 → 0.51 |

本页 2 张图的误检减少，1 张图的漏检减少。

有 1 张图的预测框更贴近人工标注，同时置信度下降。

## 支持的商品

五个标签对应以下实拍商品。

| ID | 模型标签 | 商品与规格 |
| ---: | --- | --- |
| 0 | `water_brand_a` | 农夫山泉红标瓶装水，550 mL |
| 1 | `water_brand_b` | 怡宝绿标瓶装水，555 mL |
| 2 | `chips_flavor_a` | 乐事墨西哥鸡汁番茄味薯片，75 g |
| 3 | `chips_flavor_b` | 乐事黄瓜味薯片，75 g |
| 4 | `shampoo` | 海洋丝缎蝶贝珍珠芯丝缎护发素 |

## 数据集

从 `raw_videos/` 的手机自采视频抽帧，在 `frames/` 中人工筛选，使用 MakeSense 标注矩形框并导出 YOLO TXT，再由 `import_yolo_labels.py` 将图片与标签按拍摄批次配对导入。`c01` 的同一段视频包含两种薯片包装。

以下统计由 `dataset/data.yaml` 指向的本地文件生成。有效框采用合法类别 ID、0 到 1 的归一化坐标及正宽高。

| 划分 | 图片 | TXT 标签 | 有效框 | 空标签 | 缺标签 | 无配对图片的标签 | 无效标注行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 110 | 109 | 151 | 0 | 1 | 0 | 0 |
| val | 86 | 84 | 124 | 0 | 2 | 0 | 0 |
| test | 53 | 53 | 128 | 0 | 0 | 0 | 0 |
| 合计 | 249 | 246 | 403 | 0 | 3 | 0 | 0 |

| ID 与标签 | train 图片／框 | val 图片／框 | test 图片／框 |
| --- | ---: | ---: | ---: |
| 0 `water_brand_a` | 54 / 65 | 54 / 56 | 47 / 61 |
| 1 `water_brand_b` | 22 / 22 | 21 / 21 | 30 / 30 |
| 2 `chips_flavor_a` | 15 / 15 | 15 / 15 | 16 / 16 |
| 3 `chips_flavor_b` | 13 / 13 | 17 / 17 | 16 / 16 |
| 4 `shampoo` | 36 / 36 | 15 / 15 | 5 / 5 |

含多个类别的图片会计入对应的每个类别。

| 划分 | 批次前缀及图片数 |
| --- | --- |
| train | `c01`（20）、`p01`（11）、`p04`（25）、`s01`（23）、`s04`（4）、`s05`（11）、`s11`（16） |
| val | `c02`（18）、`p02`（15）、`s02`（28）、`s06`（7）、`s12`（18） |
| test | `c03`（12）、`p03`（5）、`s03`（14）、`s13`（22） |

当前训练划分的 `p04` 批次有 25 张图片，其中有 25 个护发素标注框。

缺标签图片为 `s04_00001.jpg`（train）、`s02_00020.jpg`（val）、`s02_00027.jpg`（val），是否为刻意保留的背景图待确认。

跨集合重复的图片内容有 0 组（按文件 SHA-256），共有 0 个前缀跨集合出现。`test` 图片与标签清单指纹前 12 位为 `4ee6d3b850e3`。近似帧或相同场景还需通过内容比对辨别。

## 模型与训练历史

下表的配置来自 `args.yaml`，已核对的实际优化器来自权重。轮数按 `results.csv` 中记录的轮次统计，热力图取每次训练在验证集上 mAP50–95 最高的一行。

| 训练 | 初始化权重 | 配置轮数 | 已记录轮数 | 验证峰值轮次 | imgsz | batch | device / workers | 优化器 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `smoke` | `yolo26n.pt` | 1 | 1 | 1 | 416 | 4 | cpu / 0 | AdamW |
| `objects_full_v1` | `yolo26n.pt` | 60 | 60 | 39 | 640 | 8 | 0 / 2 | AdamW |
| `objects_full_v1-2` | `runs/objects_full_v1/weights/best.pt` | 30 | 30 | 21 | 640 | 8 | 0 / 2 | AdamW |

`smoke`、`objects_full_v1`、`objects_full_v1-2` 的权重验证指标与各自 CSV 峰值行一致，轮次以 CSV 记录为准。

`smoke` 为单轮流程试训。

共同训练配置为 `seed=0`、`degrees=0.0`、`flipud=0.0`、`fliplr=0.5`、`mosaic=1.0`、`close_mosaic=10`。

权重记录的 Ultralytics 版本为 8.4.225。

历史验证指标对应各次训练实际使用的标签版本。单因素收益需用固定数据和设置另行做对照。

![历次训练的验证集指标][fig-history]

## Demo 与局限

五类 Demo 时长 46.25 秒，720 × 1280，20 fps。视频展示了直立及手持倾斜的水瓶、横放和直立的护发素、两种薯片包装及多目标近距离同框，框旁标注模型类别与置信度。

- 约 13 秒，横放的护发素为 0.43，约 21 秒直立时为 0.87。两种薯片在约 21 秒和 29 秒均有正确检出。
- 约 5 秒背景袋子被预测为 `shampoo`（0.50），约 37 秒背景鞋子被预测为农夫山泉（0.39）。约 41 秒怡宝瓶被错判为农夫山泉（0.63）。

这些分数来自视频画面。测试划分已在迭代后查看过，且只覆盖少数实拍场景。新的场景、距离和包装版本仍需额外留出测试样本。

## 文件与复现

提交仓库根目录包含以下文件。

| 文件 | 用途 |
| --- | --- |
| `weights/best.pt` | 五类 v1-2 权重 |
| `demo/demo_full.mp4` | 五类带框 Demo |
| `demo/demo_water.mp4` | 单类水瓶阶段的历史 Demo |
| `metrics.png`、`class_comparison.png`、`training_comparison.png` | 总体指标、逐类 AP 与训练验证图 |
| `test_boxes_01.png`、`test_boxes_02.png` | 同图预测框、人工框与置信度对照 |
| `report_metadata.json` | 数据统计、文件指纹、实验设置与结果记录 |

在已有 PyTorch 和 Ultralytics 的 `robocup` 环境中运行。在提交仓库根目录，将 `input.mp4` 替换为待检测的无框原片路径。

```bash
conda activate robocup
yolo detect predict model=weights/best.pt source=input.mp4 imgsz=640 conf=0.25 iou=0.7 device=0
```

在本地训练项目 `yolo_objects_full/` 根目录，可用自采原片复现五类 Demo。`device=0` 指定第 0 块 GPU，`conf` 控制输出框的最低置信度。

```bash
yolo detect predict model=runs/objects_full_v1-2/weights/best.pt source=raw_videos/demo_full.mp4 \
  imgsz=640 conf=0.25 iou=0.7 device=0 project=runs name=demo_reproduce
```

双模型复现也在训练项目根目录执行。`dataset/data.yaml` 的 `path` 应指向本地数据集根目录。命令读取现有权重，生成新的 `runs/comparisons/` 子目录。

```bash
python compare_yolo_full.py runs/objects_full_v1/weights/best.pt runs/objects_full_v1-2/weights/best.pt \
  --split test --data dataset/data.yaml --imgsz 640 --device 0 --conf 0.25 \
  --top-k 6 --rows 3 \
  --history runs/smoke/results.csv runs/objects_full_v1/results.csv runs/objects_full_v1-2/results.csv \
  --linked-images
```

## 项目成员

- `1105910482@qq.com`
- `estiado@qq.com`
- `daiyazhuo0309@outlook.com`

本提交为小组补充了薯片和护发素的识别，也展示了两款瓶装水和两种薯片口味的区分。

## 参考

- [RoboCup HW4 作业要求](https://github.com/RoboCupVision2026/hw4-detect/blob/main/README.md)
- [Ultralytics 检测数据格式](https://docs.ultralytics.com/datasets/detect/)
- [Ultralytics 训练](https://docs.ultralytics.com/modes/train/)
- [Ultralytics 验证](https://docs.ultralytics.com/modes/val/)
- [Ultralytics 预测](https://docs.ultralytics.com/modes/predict/)
- [Ultralytics 检测指标](https://docs.ultralytics.com/guides/yolo-performance-metrics/)

[fig-metrics]: metrics.png
[fig-classes]: class_comparison.png
[fig-boxes-1]: test_boxes_01.png
[fig-boxes-2]: test_boxes_02.png
[fig-history]: training_comparison.png
