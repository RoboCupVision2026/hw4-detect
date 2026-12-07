#!/usr/bin/env python3
"""生成演示视频：检测框 + 中文名称 + 置信度。

构成：
  1. 14 个类别各一段 ~6s 实拍片段（自动挑选"角度变化最大"的窗口）
  2. 3 段合成多物品同框场景（从测试帧裁剪多个目标拼到一个画面）
  3. 片头/片尾 + 每段标题卡

用法: python demo/render_demo.py --weights weights/best.pt --conf 0.25 --imgsz 640
"""
import argparse, os, json, glob, subprocess, tempfile
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import imageio_ffmpeg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
NAMES_ZH = {
    0: '东方树叶(大瓶)', 1: '东方树叶(小瓶)',
    2: '小鱼干(银袋)', 3: '小鱼干(黄袋)',
    4: '冰红茶(1L)', 5: '冰红茶(500ml)',
    6: '矿泉水(蓝标)', 7: '矿泉水(绿标)',
    8: '辣条(大包)', 9: '辣条(小包)',
    10: '牛奶(瓶装)', 11: '牛奶(盒装)',
    12: '泡面(袋装)', 13: '泡面(桶装)',
}
VIDEO_DIR = os.environ.get('HW4_VIDEO_DIR', '')  # 可选：原始视频目录（不给则用仓库内测试帧）
W, H = 540, 960   # 输出分辨率（竖屏）
FPS = 10


def font(size):
    return ImageFont.truetype(FONT, size, index=0)


def draw_dets(img, dets, scale=1.0):
    """dets: list of (xyxy, cls, conf)"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    f = font(int(20 * scale)); fb = font(int(20 * scale))
    for (x1, y1, x2, y2), c, conf in dets:
        col = (0, 220, 80)
        dr.rectangle([x1, y1, x2, y2], outline=col, width=max(2, int(3 * scale)))
        text = f'{NAMES_ZH.get(c, str(c))} {conf:.2f}'
        tw = dr.textlength(text, font=fb)
        ty = max(0, y1 - 26 * scale)
        dr.rectangle([x1, ty, x1 + tw + 8, ty + 24 * scale], fill=col)
        dr.text((x1 + 4, ty + 1), text, font=fb, fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def text_card(lines, size=(W, H), bg=(18, 18, 18)):
    img = np.zeros((size[1], size[0], 3), np.uint8); img[:] = bg
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(pil)
    y = size[1] // 2 - 40 * len(lines)
    for i, (txt, sz, col) in enumerate(lines):
        f = font(sz); tw = dr.textlength(txt, font=f)
        dr.text(((size[0] - tw) / 2, y), txt, font=f, fill=col)
        y += sz + 18
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


class Writer:
    def __init__(self, path, size=(W, H), fps=FPS):
        self.gen = imageio_ffmpeg.write_frames(path, size, fps=fps, codec='libx264',
                                               pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
                                               macro_block_size=1, ffmpeg_log_level='error')
        self.gen.send(None)

    def write(self, frame):
        self.gen.send(np.ascontiguousarray(frame))

    def close(self):
        self.gen.close()


def detect_frame(model, frame, imgsz, conf, device='0'):
    r = model.predict(frame, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    out = []
    for b in r.boxes:
        out.append(([float(x) for x in b.xyxy[0].tolist()], int(b.cls[0]), float(b.conf[0])))
    return out


def pick_window(items, n=60):
    """在该视频的所有已标注帧里挑角度变化最大的窗口（n 帧）。items 需含 frame/theta。"""
    recs = sorted(items, key=lambda r: r['frame'])
    if len(recs) <= n:
        return recs[0]['frame'], recs[-1]['frame']
    best, best_span = None, -1
    for i in range(0, len(recs) - n, max(1, n // 3)):
        thetas = [r['theta'] for r in recs[i:i + n]]
        span = max(thetas) - min(thetas)
        if span > best_span:
            best_span, best = span, (recs[i]['frame'], recs[i + n - 1]['frame'])
    return best


def read_frames(video, f0, f1, step=3):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    frames = []
    i = f0
    while i <= f1:
        ok, fr = cap.read()
        if not ok:
            break
        if (i - f0) % step == 0:
            frames.append((i, fr))
        i += 1
    cap.release()
    return frames


def fit(img, size=(W, H)):
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def make_multi_scene(model, meta, imgsz, conf, classes, seed=0, device='0'):
    """把若干类别的测试帧目标裁剪拼到一张真实背景上，合成多物品同框场景"""
    rng = np.random.RandomState(seed)
    # 背景：随机取一张测试图（略模糊），比纯色块自然
    bg_items = [it for it in meta['items'] if it['split'] == 'test']
    _bgit = bg_items[rng.randint(len(bg_items))]
    bg = cv2.imread(os.path.join(ROOT, 'data', 'images', 'test',
                                 f"{_bgit['video']}_{_bgit['frame']:05d}.jpg"))
    if bg is None:
        bg = np.full((H, W, 3), 80, np.uint8)
    canvas = cv2.resize(bg, (W, H))
    canvas = cv2.GaussianBlur(canvas, (5, 5), 0)
    slots = [(20, 90, 150, 330), (205, 120, 140, 300), (385, 80, 130, 290),
             (25, 520, 170, 340), (240, 560, 150, 310), (430, 520, 95, 280)]
    for slot, cls in zip(slots, classes):
        items = [it for it in meta['items'] if it['label'] == cls and it['split'] == 'test']
        if not items:
            continue
        it = items[rng.randint(len(items))]
        name = f"{it['video']}_{it['frame']:05d}"
        img = cv2.imread(os.path.join(ROOT, 'data', 'images', 'test', name + '.jpg'))
        lb = open(os.path.join(ROOT, 'data', 'labels', 'test', name + '.txt')).read().split()
        iw, ih = it['img_w'], it['img_h']
        cx, cy, bw, bh = float(lb[1]) * iw, float(lb[2]) * ih, float(lb[3]) * iw, float(lb[4]) * ih
        x1, y1 = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
        x2, y2 = int(min(iw, cx + bw / 2)), int(min(ih, cy + bh / 2))
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        sx, sy, sw, sh = slot
        ch, cw = crop.shape[:2]
        sc = min(sw / cw, sh / ch)
        crop = cv2.resize(crop, (max(1, int(cw * sc)), max(1, int(ch * sc))))
        h, w = crop.shape[:2]
        h, w = min(h, H - sy), min(w, W - sx)
        crop = crop[:h, :w]
        # 羽化边缘，减少拼接痕迹
        m = np.zeros((h, w), np.float32)
        m[3:h - 3, 3:w - 3] = 1.0
        m = cv2.GaussianBlur(m, (7, 7), 0)[..., None]
        roi = canvas[sy:sy + h, sx:sx + w].astype(np.float32)
        canvas[sy:sy + h, sx:sx + w] = (crop.astype(np.float32) * m + roi * (1 - m)).astype(np.uint8)
    dets = detect_frame(model, canvas, imgsz, conf, device)
    return draw_dets(canvas, dets, scale=1.0), dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=os.path.join(ROOT, 'weights', 'best.pt'))
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--out', default=os.path.join(ROOT, 'demo', 'demo.mp4'))
    ap.add_argument('--device', default='0')
    ap.add_argument('--videos', default='', help='原始视频目录（可选；缺省时从 data/images/test 渲染）')
    a = ap.parse_args()
    meta = json.load(open(os.path.join(ROOT, 'data', 'meta.json')))
    model = YOLO(a.weights)
    w = Writer(a.out)
    w.write(text_card([('日常物品目标检测', 44, (255, 255, 255)),
                       ('14 类 / 7 组同类款式 · YOLO 检测', 24, (180, 220, 180)),
                       ('每帧显示：目标框 + 物品名称 + 置信度', 20, (200, 200, 200))]))
    for _ in range(8):
        pass
    # 1) 每类实拍片段（有原始视频就用视频，否则用仓库内的测试帧序列）
    global VIDEO_DIR
    if a.videos:
        VIDEO_DIR = a.videos
    has_videos = bool(VIDEO_DIR) and os.path.isdir(VIDEO_DIR)
    for cls in range(14):
        vid = next(it['video'] for it in meta['items'] if it['label'] == cls)
        if has_videos and os.path.exists(os.path.join(VIDEO_DIR, vid + '.mp4')):
            f0, f1 = pick_window([it for it in meta['items'] if it['video'] == vid], n=60)
            frames = read_frames(os.path.join(VIDEO_DIR, vid + '.mp4'), f0, f1, step=3)
        else:
            items = sorted([it for it in meta['items'] if it['label'] == cls and it['split'] == 'test'],
                           key=lambda r: r['frame'])
            frames = [(it['frame'], cv2.imread(os.path.join(ROOT, 'data', 'images', 'test',
                                                           f"{it['video']}_{it['frame']:05d}.jpg")))
                      for it in items]
            frames = [(f, fr) for f, fr in frames if fr is not None]
        if len(frames) > 60:  # 每类最多 6 秒
            idx = np.linspace(0, len(frames) - 1, 60).astype(int)
            frames = [frames[i] for i in idx]
        w.write(text_card([(f'类别 {cls + 1}/14', 20, (150, 150, 150)),
                           (NAMES_ZH[cls], 40, (255, 255, 255)),
                           ('实拍片段 · 不同角度 / 距离', 20, (180, 180, 180))]))
        for _ in range(4):
            w.write(text_card([(NAMES_ZH[cls], 30, (255, 255, 255))]))
        for _, fr in frames:
            fr = fit(fr)
            dets = detect_frame(model, fr, a.imgsz, a.conf, a.device)
            w.write(draw_dets(fr, dets))
    # 2) 合成多物品同框
    scenes = [([0, 4, 6, 10], 0), ([2, 3, 8, 9], 1), ([1, 5, 7, 11, 12, 13], 2)]
    for classes, seed in scenes:
        img, dets = make_multi_scene(model, meta, a.imgsz, a.conf, classes, seed=seed, device=a.device)
        w.write(text_card([('多物品同框', 36, (255, 255, 255)),
                           (f'{" / ".join(NAMES_ZH[c] for c in classes)}', 18, (180, 220, 180))]))
        for _ in range(15):
            w.write(img)
    w.write(text_card([('演示结束', 40, (255, 255, 255)),
                       ('模型：YOLO11s · 输入 640 · 测试集为未参与训练的时间段', 18, (180, 180, 180))]))
    for _ in range(10):
        w.write(text_card([('演示结束', 40, (255, 255, 255))]))
    w.close()
    print('saved', a.out)


if __name__ == '__main__':
    main()
