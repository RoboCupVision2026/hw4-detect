import cv2
from ultralytics import YOLO

# 1. 加载模型
model = YOLO("best.pt") 

# 2. 打开测试视频
cap = cv2.VideoCapture("demo.mp4")

# 3. 获取视频信息并设置保存
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_result.mp4', fourcc, fps, (width, height))

print("开始处理视频，请查看终端坐标输出...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 4. 预测（设置 conf=0.25）
    results = model(frame, device="cpu", conf=0.25)

    # 5. 解析结果并画框
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            
            # 【新增】：获取置信度
            conf = float(box.conf[0])
            
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            
            # 终端打印坐标（也顺便打印出置信度）
            print(f"检测到 [{cls_name}] (置信度:{conf:.2f}) -> 像素坐标: X中心:{center_x}, Y中心:{center_y}")
            
            # 画框
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            
            # 【修改】：把标签名字和置信度拼在一起 (例如: milk_tea_yellow 0.85)
            label_text = f"{cls_name} {conf:.2f}"
            
            # 把文字画在框的左上角
            cv2.putText(frame, label_text, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 6. 保存画好框的视频帧
    out.write(frame)

# 释放资源
cap.release()
out.release()
print("视频处理完成，已保存为 output_result.mp4！")