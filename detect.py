"""YOLO11 五目标检测。支持摄像头编号或原视频文件。"""
import argparse
from pathlib import Path
import time

import cv2
import torch
from ultralytics import YOLO

NAMES = ['农夫山泉绿瓶', '娃哈哈格瓦斯', '舒肤佳沐浴露', '飘柔洗发水', '奶龙']
LABELS = ['Nongfu Green', 'Wahaha Kvass', 'Safeguard Body Wash', 'Rejoice Shampoo', 'Nailong']
COLORS = ['#65efaa','#ffbc54','#63dfff','#ffa6e4','#ffe863']
ROOT = Path(__file__).resolve().parent


def load_model():
    model = YOLO(ROOT/'best.pt')
    if list(model.names.values()) != ['water_bottle','kvass','shower_gel','shampoo','nailong']:
        raise ValueError('请使用本项目的五类别 best.pt')
    return model


def predict(model, frame, device, conf=.4):
    result = model.predict(frame, device=device, conf=conf, imgsz=640,
                           agnostic_nms=True, iou=.7, verbose=False)[0]
    return result.boxes.data.cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='0', help='摄像头编号或视频路径')
    parser.add_argument('--conf', type=float, default=.4)
    parser.add_argument('--no-window', action='store_true')
    args = parser.parse_args()
    model = load_model()
    device = 0 if torch.cuda.is_available() else 'cpu'
    camera = args.source.isdecimal()
    cap = cv2.VideoCapture(int(args.source) if camera else args.source)
    title = 'YOLO11 V5 | Q / Esc'
    if not cap.isOpened():
        raise SystemExit(f'无法打开 {args.source}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    wait = 1/fps if not camera and fps>0 else 0
    index = 0
    try:
        while True:
            start = time.monotonic()
            ok, im = cap.read()
            if not ok:
                if not index:
                    raise SystemExit('没有可解码的视频帧')
                break
            index += 1
            h,w = im.shape[:2]
            scale = min(1280/w, 800/h, 1)
            canvas = cv2.resize(im, (round(w*scale),round(h*scale))) if not args.no_window else None
            for l,t,r,b,p,k in predict(model,im,device,args.conf):
                k = int(k)
                cx,cy = round((l+r)/2),round((t+b)/2)
                print(f'frame={index} {model.names[k]} {NAMES[k]} conf={p:.2f} x={cx} y={cy}',flush=True)
                if canvas is None:
                    continue
                color = tuple(bytes.fromhex(COLORS[k][1:])[::-1])
                x,y,u,v = [round(a*scale) for a in (l,t,r,b)]
                cv2.rectangle(canvas,(x,y),(u,v),color,2)
                cv2.circle(canvas,(round(cx*scale),round(cy*scale)),4,color,-1)
                s = f'{LABELS[k]} {p:.2f}'
                length = cv2.getTextSize(s,0,.55,1)[0][0]+10
                x = max(0,min(x,canvas.shape[1]-length))
                y = max(0,y-24)
                cv2.rectangle(canvas,(x,y),(x+length,y+23),color,-1)
                cv2.putText(canvas,s,(x+4,y+17),0,.55,(15,20,25),1,cv2.LINE_AA)
            if canvas is not None:
                cv2.imshow(title,canvas)
                delay=max(1,round(1000*(wait-time.monotonic()+start)))
                if (cv2.waitKey(delay)&255) in (27,81,113) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                    break
    finally:
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__=='__main__':
    main()
