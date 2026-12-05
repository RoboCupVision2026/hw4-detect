# YOLO 物体识别模型

## 1. 文件构成

| 文件名 | 文件说明 |
| :--- | :--- |
| `best.pt` | 训练完成的模型权重，可识别塑料瓶、金属罐头和购物纸袋 |
| `sample.mp4` | 模型识别效果展示视频，包含多物体同画面、不同角度旋转、遮挡与重叠等场景 |
| `confusion_matrix_normalized.png` | 模型在独立测试集上的归一化混淆矩阵，用于评估不同类别之间的混淆风险 |
| `*_label.jpg` | 部分测试集的真实标注数据 |
| `*_pred.jpg` | 对应的模型预测结果 |
| `*_curve.png` | 模型在测试集上的各项性能指标曲线 |

## 2. 运行方法

使用以下命令调用 YOLO 模型进行目标检测：

```bash
yolo predict model=/weights/best.pt source=sample.MP4 imgsz=640 conf=0.50 agnostic_nms=True save=True project=runs name=sample_test
```

### 参数说明

| 参数 | 说明 |
| :--- | :--- |
| `model` | 模型权重文件路径 |
| `source` | 待检测的视频或图片路径 |
| `imgsz=640` | 模型推理的输入图像尺寸 |
| `conf=0.50` | 置信度阈值 |
| `agnostic_nms=True` | 启用类别无关的非极大值抑制（NMS） |
| `save=True` | 保存检测结果 |
| `project=runs` | 输出结果的根目录 |
| `name=sample_test` | 本次检测任务的名称 |

> **注意：** 请根据实际情况修改 `/weights/best.pt` 的路径，
> 并将 `sample.MP4` 替换为实际需要检测的视频或图片的路径。

检测结果默认保存在 `runs/sample_test/` 目录下。

## 3. 数据集说明

训练集（Training Set）、验证集（Validation Set）与测试集（Test Set）
共计包含 **3814 张图片**，其中大量图像素材来自互联网。

模型支持识别以下三种物体：

- 塑料瓶（Plastic Bottle）
- 金属罐头（Metal Can）
- 购物纸袋（Paper Shopping Bag）

## 4. 项目成员

同组成员 GitHub 账号（邮箱）：

- `1105910482@qq.com`
- `estiado@qq.com`
