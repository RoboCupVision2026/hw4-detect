
import argparse
import cv2
import os
import torch
import time
from pathlib import Path
from ultralytics import YOLO


# ==================================================
# 1. 项目路径配置
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

# 模型路径：优先 04_源代码/weights/best.pt，其次提交包布局的 01_模型/best.pt
def find_model_path():

    candidates = [
        PROJECT_DIR / "weights/best.pt",
        PROJECT_DIR.parent / "01_模型/best.pt",
        PROJECT_DIR.parent / "weights/best.pt",
        Path("weights/best.pt"),
        Path("01_模型/best.pt"),
    ]

    for candidate in candidates:

        if candidate.exists():

            return candidate.resolve()

    return candidates[0]


MODEL_PATH = find_model_path()


# ==================================================
# 2. 检测参数配置
# ==================================================

CONF_THRESHOLD = 0.25

# 是否做跨类别 NMS；演示时可打开，压掉同一目标的重复类别框
AGNOSTIC_NMS = False

IMAGE_SIZE = 640

# Linux 默认 /dev/video2（罗技 C270），Windows 默认摄像头索引 0
if os.name == "nt":
    CAMERA_DEVICE = 0
else:
    CAMERA_DEVICE = os.environ.get("YOLO_CAMERA", "/dev/video2")

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# 自动曝光：True = 由摄像头自动调整；False = 使用下面的手动固定值
CAMERA_AUTO_EXPOSURE = True

# 仅自动曝光关闭时生效。C270 单位约 100µs，室内一般 50~200
CAMERA_EXPOSURE = 100

# 自动白平衡
CAMERA_AUTO_WB = True

# 背光补偿：主体背对窗户/强光而偏暗时设为 1；画面整体过曝时保持 0
CAMERA_BACKLIGHT = 0

# 终端打印间隔
PRINT_INTERVAL = 0.5

WINDOW_NAME = "YOLO USB Camera Detection"


# ==================================================
# 3. 加载YOLO模型
# ==================================================

def load_model():

    print("=" * 55)
    print("       YOLO USB摄像头实时目标检测系统")
    print("=" * 55)
    print(f"\n模型路径：{MODEL_PATH}")

    # 检查模型文件
    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"找不到模型文件：{MODEL_PATH}"
        )

    # 判断GPU是否可用
    if torch.cuda.is_available():

        device = 0

        print("\n检测到 NVIDIA GPU")

        print(
            "GPU型号：",
            torch.cuda.get_device_name(0)
        )

    else:

        device = "cpu"

        print("\n未检测到GPU，使用CPU进行推理")

    # 加载模型
    print("\n正在加载YOLO模型...")

    model = YOLO(str(MODEL_PATH))

    print("模型加载成功！")

    # 输出类别
    print("\n模型识别类别：")

    for class_id, class_name in model.names.items():

        print(f"{class_id}: {class_name}")

    print("\n" + "=" * 55)

    return model, device


# ==================================================
# 4. 摄像头自动曝光/白平衡配置
# ==================================================

def configure_camera(cap):

    # V4L2：3 = 自动曝光（光圈优先），1 = 手动曝光
    auto_exposure = 3 if CAMERA_AUTO_EXPOSURE else 1

    cap.set(
        cv2.CAP_PROP_AUTO_EXPOSURE,
        auto_exposure
    )

    cap.set(
        cv2.CAP_PROP_AUTO_WB,
        1 if CAMERA_AUTO_WB else 0
    )

    cap.set(
        cv2.CAP_PROP_BACKLIGHT,
        CAMERA_BACKLIGHT
    )

    # 自动曝光关闭时，才写入固定曝光值
    if not CAMERA_AUTO_EXPOSURE:

        cap.set(
            cv2.CAP_PROP_EXPOSURE,
            CAMERA_EXPOSURE
        )

    print("\n摄像头自动控制已配置：")

    print(
        "自动曝光：",
        "开" if CAMERA_AUTO_EXPOSURE else "关"
    )

    print(
        "自动白平衡：",
        "开" if CAMERA_AUTO_WB else "关"
    )

    print("背光补偿：", CAMERA_BACKLIGHT)

    # 打印回读值，便于确认摄像头是否接受设置
    print(
        "实际自动曝光值：",
        cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
    )

    print(
        "实际曝光值：",
        cap.get(cv2.CAP_PROP_EXPOSURE)
    )

    print(
        "实际白平衡自动值：",
        cap.get(cv2.CAP_PROP_AUTO_WB)
    )


# ==================================================
# 5. 打开USB摄像头
# ==================================================

def open_camera():

    print("\n正在连接USB摄像头...")

    print(f"摄像头设备：{CAMERA_DEVICE}")

    # 字符串设备路径（Linux）先检查文件是否存在；Windows 摄像头索引不需要检查
    if isinstance(CAMERA_DEVICE, str) and not Path(CAMERA_DEVICE).exists():

        raise FileNotFoundError(
            f"找不到摄像头设备：{CAMERA_DEVICE}"
        )

    # Linux 用 V4L2，Windows 用 DirectShow
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2

    cap = cv2.VideoCapture(
        CAMERA_DEVICE,
        backend
    )

    # 某些 OpenCV 构建可能没有 DirectShow/V4L2 后端，回退到默认后端
    if not cap.isOpened():

        cap.release()

        cap = cv2.VideoCapture(CAMERA_DEVICE)

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            "USB摄像头打开失败！\n"
            "请检查USB连接或摄像头是否被其他程序占用。"
        )

    # 设置分辨率
    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    # 等待摄像头初始化
    time.sleep(1)

    # 开启自动曝光、自动白平衡（必须在设置分辨率之后）
    configure_camera(cap)

    # 等待自动曝光稳定
    time.sleep(0.5)

    # 测试读取画面
    ret, frame = cap.read()

    if not ret or frame is None:

        cap.release()

        raise RuntimeError(
            "摄像头已打开，但无法读取画面！"
        )

    height, width = frame.shape[:2]

    print("\nUSB摄像头启动成功！")

    print(
        f"实际画面尺寸：{width} × {height}"
    )

    return cap


# ==================================================
# 6. 输出检测物体的像素坐标
# ==================================================

def print_detection_results(results, model):

    boxes = results[0].boxes

    print("\n========== YOLO 实时检测结果 ==========")

    if boxes is None or len(boxes) == 0:

        print("当前未检测到目标")

    else:

        print(f"检测到 {len(boxes)} 个目标\n")

        # 获取检测框坐标
        xyxy_list = boxes.xyxy.cpu().tolist()

        # 获取类别编号
        cls_list = boxes.cls.cpu().tolist()

        # 获取置信度
        conf_list = boxes.conf.cpu().tolist()

        for i, (xyxy, cls_id, confidence) in enumerate(
            zip(
                xyxy_list,
                cls_list,
                conf_list
            ),
            start=1
        ):

            # 左上角和右下角坐标
            x1, y1, x2, y2 = map(int, xyxy)

            # 中心点坐标
            cx = (x1 + x2) // 2

            cy = (y1 + y2) // 2

            # 类别名称
            class_name = model.names[int(cls_id)]

            print(f"目标 {i}")

            print(f"类别：{class_name}")

            print(f"置信度：{confidence:.2%}")

            print(
                f"左上角坐标：({x1}, {y1}) px"
            )

            print(
                f"右下角坐标：({x2}, {y2}) px"
            )

            print(
                f"中心点坐标：({cx}, {cy}) px"
            )

            print("-" * 40)

    print("=======================================")


# ==================================================
# 7. YOLO实时检测主程序
# ==================================================

def main():

    global MODEL_PATH, CAMERA_DEVICE, CONF_THRESHOLD, CAMERA_WIDTH, CAMERA_HEIGHT, AGNOSTIC_NMS

    parser = argparse.ArgumentParser(
        description="YOLO USB 摄像头实时目标检测"
    )

    parser.add_argument(
        "--model",
        default=None,
        help="模型权重路径（默认自动查找 weights/best.pt 或 ../01_模型/best.pt）"
    )

    parser.add_argument(
        "--camera",
        default=None,
        help="摄像头设备，如 /dev/video2 或 0"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=CONF_THRESHOLD,
        help="置信度阈值，默认 0.25"
    )

    parser.add_argument(
        "--width",
        type=int,
        default=CAMERA_WIDTH,
        help="采集宽度"
    )

    parser.add_argument(
        "--height",
        type=int,
        default=CAMERA_HEIGHT,
        help="采集高度"
    )

    parser.add_argument(
        "--agnostic-nms",
        action="store_true",
        help="跨类别 NMS，压掉同一目标的重复类别框"
    )

    args = parser.parse_args()

    if args.model:

        MODEL_PATH = Path(args.model).expanduser().resolve()

    if args.camera is not None:

        CAMERA_DEVICE = (
            int(args.camera)
            if args.camera.isdigit()
            else args.camera
        )

    CONF_THRESHOLD = args.conf
    CAMERA_WIDTH = args.width
    CAMERA_HEIGHT = args.height
    AGNOSTIC_NMS = args.agnostic_nms

    # 加载模型
    model, device = load_model()

    # 打开USB摄像头
    cap = open_camera()

    print("\n实时检测已经启动！")

    print(f"当前摄像头：{CAMERA_DEVICE}")

    print("按 Q 键退出程序。")

    print(
        f"终端每隔 {PRINT_INTERVAL} 秒输出一次检测结果。"
    )

    # FPS初始化
    prev_time = time.time()

    fps = 0.0

    # 终端输出时间初始化
    last_print_time = 0.0

    try:

        while True:

            # ------------------------------------------
            # 读取USB摄像头画面
            # ------------------------------------------

            ret, frame = cap.read()

            if not ret or frame is None:

                print("无法读取USB摄像头画面！")

                break

            # ------------------------------------------
            # YOLO目标检测
            # ------------------------------------------

            results = model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=CONF_THRESHOLD,
                device=device,
                agnostic_nms=AGNOSTIC_NMS,
                verbose=False
            )

            # ------------------------------------------
            # 绘制检测框
            # ------------------------------------------

            annotated_frame = results[0].plot()

            # ------------------------------------------
            # 计算FPS
            # ------------------------------------------

            current_time = time.time()

            elapsed_time = current_time - prev_time

            if elapsed_time > 0:

                current_fps = 1.0 / elapsed_time

                # 平滑FPS
                fps = (
                    0.8 * fps
                    + 0.2 * current_fps
                )

            prev_time = current_time

            # ------------------------------------------
            # 在画面中显示FPS
            # ------------------------------------------

            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # ------------------------------------------
            # 定时输出检测物体坐标
            # ------------------------------------------

            if current_time - last_print_time >= PRINT_INTERVAL:

                print_detection_results(
                    results,
                    model
                )

                last_print_time = current_time

            # ------------------------------------------
            # 显示USB摄像头画面
            # ------------------------------------------

            cv2.imshow(
                WINDOW_NAME,
                annotated_frame
            )

            # ------------------------------------------
            # 按Q键退出
            # ------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                print("\n正在退出检测程序...")

                break

    finally:

        # 释放摄像头
        cap.release()

        # 关闭窗口
        cv2.destroyAllWindows()

        print("\nUSB摄像头资源已释放。")

        print("YOLO实时检测程序已结束。")


# ==================================================
# 8. 程序入口
# ==================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\n用户中断程序。")

    except Exception as e:

        print(f"\n程序发生错误：{e}")

