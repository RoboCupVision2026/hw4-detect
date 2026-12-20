# 1. 项目目录结构

当前目录结构如下（括号内为文件数量）：

```text
.
├── readme.md
├── YOLO物品检测实操手册 (2).docx
└── hw4-detect/
    ├── best.pt
    ├── demo.jpg
    ├── demo.avi
    ├── results.csv
    └── dataset/
        ├── batches.txt
        ├── classes.txt
        ├── data.yaml
        ├── images/
        │   ├── train/  (278 张)
        │   ├── val/    (80 张)
        │   └── test/   (65 张)
        └── labels/
            ├── train/  (276 个标注文件)
            ├── val/    (72 个标注文件)
            ├── test/   (64 个标注文件)
            ├── train.cache
            ├── val.cache
            └── test.cache
```

数据集配置、类别清单和批次划分记录分别位于 `hw4-detect/dataset/data.yaml`、`hw4-detect/dataset/classes.txt` 和 `hw4-detect/dataset/batches.txt`。

# 2. 模型与训练记录

    模型权重：hw4-detect/best.pt

    训练日志/指标表：hw4-detect/results.csv

    Ultralytics 版本：8.4.238

    运行环境：Ubuntu 22.04，Conda 环境 yolo-objects，Python 3.12.16，PyTorch 2.15.0+cu132，本次训练使用 CPU（AMD Ryzen 9 8940HX）。

实际训练命令：
```bash
cd hw4-detect

yolo detect train model=yolo26n.pt data=dataset/data.yaml \
epochs=1 imgsz=416 batch=4 device=cpu workers=0 \
project="$PWD/runs" name=smoke plots=True
```

    说明：本次为快速验证性训练（epochs=1），后续可增加轮数、提升 imgsz 并切换到 GPU 训练。

# 3. 推理成果、最终测试指标与失败案例
## 3.1 带框照片

    文件：hw4-detect/demo.jpg

## 3.2 带框视频

    文件：hw4-detect/demo.avi


## 3.3 最终测试指标（split=test，65 张图，177 个实例）

| 指标 | 数值 |
| --- | ---: |
| Precision (Box P) | 0.926 |
| Recall (R) | 0.878 |
| mAP50 | 0.941 |
| mAP50-95 | 0.798 |

| 类别 | Images | Instances | P | R | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pen_black | 19 | 19 | 0.987 | 1.000 | 1.000 | 0.767 |
| pen_blue | 21 | 21 | 0.998 | 1.000 | 1.000 | 0.792 |
| bread_g | 29 | 29 | 0.801 | 0.966 | 0.954 | 0.863 |
| bread_b | 30 | 30 | 1.000 | 0.434 | 0.816 | 0.707 |
| exercise_book | 24 | 24 | 0.885 | 0.964 | 0.982 | 0.956 |
| water | 29 | 29 | 0.901 | 0.940 | 0.976 | 0.818 |
| power_bank | 25 | 25 | 0.909 | 0.840 | 0.863 | 0.679 |

运行验证命令后，结果输出到 `hw4-detect/runs/objects_v1_test/`（包含混淆矩阵、PR 曲线等）。

验证命令：
```bash
cd hw4-detect

BEST="best.pt"
yolo detect val model="$BEST" data=dataset/data.yaml \
split=test imgsz=640 batch=4 device=cpu \
project="$PWD/runs" name=objects_v1_test plots=True
```



# 5. 复现步骤
```bash

conda activate yolo-objects
cd hw4-detect

# 验证/测试
yolo detect val model=best.pt \
data=dataset/data.yaml split=test imgsz=640 batch=4 device=cpu \
project="$PWD/runs" name=objects_v1_test plots=True

# 视频预测
yolo detect predict model=best.pt \
source=[输入视频路径] device=cpu project="$PWD/runs" name=demo_video
```