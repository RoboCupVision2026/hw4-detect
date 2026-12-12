# 作业提交包说明

**项目**：基于 YOLO11s 的 13 类商品实时检测系统

**小组成员**：黄政（组长），梁煜炜，李新宇

**提交日期**：2026-12-11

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
│   ├── demo_part1.mp4               演示视频（上，0–54 秒）
│   └── demo_part2.mp4               演示视频（下，54–108 秒，含薯片斜放/旋转）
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

## 二、个人承担部分
本人负责的工作：
- **原始数据采集**：采集视频后切帧，数据集共 721 张照片：train 591 / val 66 / test 64。
- **数据标注**：利用开源模型自动化打标签，共13类。
- **拍摄视频**：和组员一起参与演示视频拍摄。

## 三、系统功能

1. 13 类商品目标检测，输出检测框、类别与置信度；
2. USB 摄像头实时检测，画面实时绘制检测框、类别、置信度和 FPS；
3. 终端每 0.5 秒输出目标类别、置信度、左上/右下角及中心点像素坐标；
4. 摄像头自动曝光、自动白平衡，可选背光补偿；
5. GPU（RTX 5060）推理，无 GPU 时自动回退 CPU；
6. 训练侧提供数据校验、CUDA 实测自检、权重校验、显存记录、断点续训与测试评估。

## 四、运行方法

系统在以下环境实测通过：

- Ubuntu Linux，NVIDIA GeForce RTX 5060 Laptop GPU（8 GB）
- Python 3.10.12，PyTorch 2.14.1+cu130，Ultralytics 8.4.226

在提交包内运行（推荐）：

```bash
cd 04_源代码
python realtime_detect.py
```

程序会自动查找 `../01_模型/best.pt`；也可以显式指定模型和摄像头：

```bash
python realtime_detect.py --model ../01_模型/best.pt --camera 0
```

Linux 默认摄像头 `/dev/video2`，Windows 默认摄像头索引 `0`；其他设备用 `--camera` 指定：

```bash
python realtime_detect.py --camera /dev/video0
```

画面出现同一目标多个类别框时，可加 `--agnostic-nms` 做跨类别 NMS。

重新训练需要把 `dataset/` 放到 `04_源代码/dataset/`，并把 `yolo11s.pt`、`source.json` 放到 `04_源代码/weights/`；这些训练资源未随提交包提供，需从原训练机获取：

```bash
cd 04_源代码
python train.py --check-env
python train.py
```

## 五、说明

- 本包未包含 721 张训练图片（约 73.7 MB）。
- 演示视频按 GitHub 网页上传的单文件 25 MB 上限切成两段：`demo_part1.mp4`（0–54 秒）与 `demo_part2.mp4`（54–108 秒），内容与顺序连续；薯片斜放/旋转演示在第二段约 34–38 秒处（对应原始时间轴 88–92 秒）。
- 模型、训练结果与视频均来自同一次完整训练（`runs/objects_clean_v2`，最佳 epoch 68）：验证集 mAP@0.5 = 0.952，测试集 mAP@0.5 = 0.972。
