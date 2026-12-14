# 作业提交包说明

**项目**：基于 YOLO11s 的 13 类商品实时检测系统

## 一、包内内容

```
提交包_20261211/
├── 01_模型/
│   └── best.pt                     最终模型权重（验证集最佳，epoch 68）
├── 02_说明文档/
│   ├── 商品检测系统说明文档.docx    Word 版说明文档（推荐提交）
│   ├── 商品检测系统说明文档.pdf     PDF 版说明文档
│   ├── 商品检测系统说明文档.md      Markdown 源文件
│   ├── 系统运行截图_*.jpg           实时检测运行截图
│   └── 图片/                        文档内嵌的训练曲线、混淆矩阵、PR 曲线
├── 03_演示视频/
│   └── 模型展示.mp4
├── 04_源代码/
│   ├── realtime_detect.py           实时摄像头检测程序
│   ├── start_detect.sh              一键启动脚本
│   ├── train.py                     训练、环境自检、断点续训、测试脚本
│   ├── requirements.txt             Python 依赖
│   └── classes.txt                  13 类类别顺序
├── 05_训练与评估结果/
│   ├── results.csv / results.png    逐轮训练指标与曲线
│   ├── confusion_matrix*.png        混淆矩阵
│   ├── BoxPR_curve.png              PR 曲线
│   ├── val_batch0_pred.jpg          验证集预测示例
│   ├── hardware_and_memory.json     显存峰值记录
│   ├── args.yaml                    实际训练参数
│   └── train_console.log            完整训练日志
└── 06_数据与校验记录/
    ├── cleaning_validation.json     数据清洗统计
    ├── new_data_manifest.csv        新增数据逐图清单
    ├── data.yaml                    数据集与类别配置
    └── PACKAGE_CHECKS.json          打包前校验结果
```

## 二、系统功能

1. 13 类商品目标检测，输出检测框、类别与置信度；
2. USB 摄像头实时检测，画面实时绘制检测框、类别、置信度和 FPS；
3. 终端每 0.5 秒输出目标类别、置信度、左上/右下角及中心点像素坐标；
4. 摄像头自动曝光、自动白平衡，可选背光补偿；
5. GPU（RTX 5060）推理，无 GPU 时自动回退 CPU；
6. 训练侧提供数据校验、CUDA 实测自检、权重校验、显存记录、断点续训与测试评估。

## 三、运行方法

系统在以下环境实测通过：

- Ubuntu Linux，NVIDIA GeForce RTX 5060 Laptop GPU（8 GB）
- Python 3.10.12，PyTorch 2.14.1+cu130，Ultralytics 8.4.226

将 `best.pt` 放到项目的 `weights/best.pt`，然后：

```bash
cd /home/lxy/yolo_project
./start_detect.sh
```

程序默认使用 `/dev/video2` 摄像头，按 `Q` 退出。指定其他摄像头：

```bash
YOLO_CAMERA=/dev/video0 ./start_detect.sh
```

重新训练（数据集位于 `/home/lxy/桌面/rtx5060_retrain/dataset`）：

```bash
cd /home/lxy/桌面/rtx5060_retrain
python train.py --check-env
python train.py
```

## 四、说明

- 本包未包含 721 张训练图片（约 78 MB），数据集仍保留在原位置 `/home/lxy/桌面/rtx5060_retrain/dataset`，如评阅需要可另行提供。
- 18:07 之前录制的两段视频使用的是重训前的旧模型，未纳入本包。
- 模型、训练结果与视频均来自同一次完整训练（`runs/objects_clean_v2`，最佳 epoch 68）：验证集 mAP@0.5 = 0.952，测试集 mAP@0.5 = 0.972。

### 分工说明：
团队成员按照项目任务进行分工协作。其中，两名成员主要负责数据集的收集、整理及目标检测标注工作，为模型训练提供规范的数据支持；本人主要负责模型的搭建、训练与优化，包括训练环境配置、模型参数调整、训练过程监控以及模型性能评估等工作；项目最后阶段的演示视频录制、实验结果整理及相关项目材料的撰写与汇总，由三名成员共同协作完成。
