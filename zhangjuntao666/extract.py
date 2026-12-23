import cv2
from pathlib import Path

root = Path(__file__).parent

for v in sorted((root / 'videos').glob('*.MOV')):
    name = v.stem[:8]
    out = root / 'frames' / name
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(v)) # 打开视频
    fps = cap.get(cv2.CAP_PROP_FPS)
    i = n = 0

    while True:
        ok, img = cap.read() # 读取下一帧
        if not ok:
            break
        if i == round(n * fps / 2):
            path = out / f'{name}_{n:03}.jpg'
            if not cv2.imwrite(str(path), img):
                raise OSError(path)
            n += 1 # 已经保存的图片数量

        i += 1 # 当前原视频的帧编号
    cap.release()
    print(name, n)