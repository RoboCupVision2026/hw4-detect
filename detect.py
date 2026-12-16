#!/usr/bin/env python3
"""检测脚本（交付包内置）。

用法:
    python detect.py 视频.mp4                    # 三模型融合：nongfu + chips + pockey
    python detect.py 视频.mp4 --model chips       # 只用薯片模型
    python detect.py 图片.jpg 文件夹/             # 图片/视频/目录都行
    python detect.py 视频.mp4 --conf 0.45 --conf-pockey 0.25

输出:
    out/<文件名>/<文件名>_result.mp4    （视频）
    out/<文件名>/<文件名>_result.jpg    （图片）
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WDIR = HERE / "weights"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".ts", ".webm"}

# 每个模型：权重文件名、类号->显示名
MODELS = {
    "nongfu": ("nongfu_best.pt", [(0, "nongfu")]),
    "chips": ("chips_best.pt", [(0, "cucumber_bag"), (1, "cucumber_bucket"), (2, "lime_bag")]),
    "pockey": ("pockey_best.pt", [(0, "matcha_pockey")]),
}
COLORS = {  # BGR
    "nongfu": (255, 120, 0),
    "cucumber_bag": (0, 200, 0),
    "cucumber_bucket": (0, 140, 255),
    "lime_bag": (255, 220, 0),
    "matcha_pockey": (255, 0, 255),
}


def ensure_env():
    """缺 cv2/ultralytics 时：本机若有 yolo-objects 环境就自动切过去，否则给中文提示。"""
    try:
        import cv2  # noqa: F401
        import ultralytics  # noqa: F401
        return
    except ImportError:
        pass
    env_py = Path("/home/caden/miniconda3/envs/yolo-objects/bin/python")
    if env_py.exists() and Path(sys.executable).resolve() != env_py.resolve():
        os.execv(str(env_py), [str(env_py), os.path.abspath(__file__), *sys.argv[1:]])
    sys.exit(
        "缺少运行依赖（cv2 / ultralytics）。\n"
        "请先安装：\n"
        "    pip install -r requirements.txt\n"
        "本机已有环境时：\n"
        "    conda activate yolo-objects\n"
        "    python detect.py examples/sample.jpg"
    )


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def dedupe(dets, thr=0.5):
    dets = sorted(dets, key=lambda d: -d[0])
    keep = []
    for conf, name, box in dets:
        if any(iou(box, b) > thr for _, _, b in keep):
            continue
        keep.append((conf, name, box))
    return keep


def draw(im, dets):
    import cv2
    for conf, name, (x1, y1, x2, y2) in dets:
        c = COLORS.get(name, (0, 0, 255))
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
        txt = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(0, int(y1) - th - 4)
        cv2.rectangle(im, (int(x1), ty), (int(x1) + tw + 4, ty + th + 4), c, -1)
        cv2.putText(im, txt, (int(x1) + 2, ty + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def video_meta(p):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=width,height,r_frame_rate",
                              "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip()
        w, h, fr = out.split(",")[:3]
        num, den = (fr.split("/") + ["1"])[:2] if "/" in fr else (fr, "1")
        return int(w), int(h), float(num) / float(den or 1)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="物品检测（三模型融合 / 单模型）")
    ap.add_argument("paths", nargs="+", help="图片/视频/目录路径")
    ap.add_argument("--model", default="all", choices=["all", "nongfu", "chips", "pockey"],
                    help="all=三模型融合（默认）；也可只跑一个")
    ap.add_argument("--conf", type=float, default=0.45, help="通用置信度阈值")
    ap.add_argument("--conf-nongfu", type=float, default=None)
    ap.add_argument("--conf-chips", type=float, default=None)
    ap.add_argument("--conf-pockey", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45, help="单模型 NMS IoU")
    ap.add_argument("--dedupe-iou", type=float, default=0.5, help="跨模型去重 IoU")
    ap.add_argument("--imgsz", type=int, default=960, help="模型推理尺寸，固定 960")
    ap.add_argument("--device", default="", help="空=自动（有 GPU 用 0，否则 cpu）；可写 0 或 cpu")
    ap.add_argument("--out", default=str(HERE / "out"))
    args = ap.parse_args()

    ensure_env()
    import cv2
    from ultralytics import YOLO

    confs = {"nongfu": args.conf, "chips": args.conf, "pockey": args.conf}
    if args.conf_nongfu is not None:
        confs["nongfu"] = args.conf_nongfu
    if args.conf_chips is not None:
        confs["chips"] = args.conf_chips
    if args.conf_pockey is not None:
        confs["pockey"] = args.conf_pockey

    names = ["nongfu", "chips", "pockey"] if args.model == "all" else [args.model]

    files = []
    for p in args.paths:
        pth = Path(p).expanduser()
        if not pth.exists() and (HERE / pth).exists():
            pth = HERE / pth          # 允许从别的目录运行，路径按脚本所在目录兜底
        if pth.is_dir():
            files += [f for f in sorted(pth.rglob("*")) if f.suffix.lower() in IMG_EXT | VID_EXT]
        elif pth.is_file():
            files.append(pth)
        else:
            print(f"[跳过] 找不到 {pth}")
    if not files:
        sys.exit("没有可处理的文件")
    models = {}
    for n in names:
        w = WDIR / MODELS[n][0]
        if not w.exists():
            sys.exit(f"权重不存在: {w}")
        models[n] = YOLO(str(w))

    device = args.device or None
    outroot = Path(args.out)
    for f in files:
        is_vid = f.suffix.lower() in VID_EXT
        outdir = outroot / f.stem
        outdir.mkdir(parents=True, exist_ok=True)
        gmin = min(confs[n] for n in names) * 0.5
        streams = {n: models[n].predict(source=str(f), imgsz=args.imgsz, conf=gmin, iou=args.iou,
                                        device=device, stream=True, verbose=False, save=False)
                   for n in names}
        writer, counts, nframe, t0 = None, {}, 0, time.time()
        for packs in zip(*streams.values()):
            res = dict(zip(names, packs))
            im = res[names[0]].orig_img.copy()
            dets = []
            for n in names:
                cmap = dict(MODELS[n][1])
                for b in res[n].boxes:
                    c = int(b.cls[0])
                    if c in cmap and float(b.conf[0]) >= confs[n]:
                        dets.append((float(b.conf[0]), cmap[c], tuple(float(v) for v in b.xyxy[0])))
            if len(names) > 1:
                dets = dedupe(dets, args.dedupe_iou)
            for _, nm, _ in dets:
                counts[nm] = counts.get(nm, 0) + 1
            draw(im, dets)
            nframe += 1
            if is_vid:
                if writer is None:
                    meta = video_meta(f)
                    fps = meta[2] if meta else 25.0
                    tmp = outdir / (f.stem + "_raw.mp4")
                    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (im.shape[1], im.shape[0]))
                writer.write(im)
            else:
                cv2.imwrite(str(outdir / (f.stem + "_result.jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if writer is not None:
            writer.release()
            tmp = outdir / (f.stem + "_raw.mp4")
            final = outdir / (f.stem + "_result.mp4")
            ok = False
            try:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                                "-preset", "fast", "-crf", "23", "-an", str(final)], check=True)
                ok = final.exists() and final.stat().st_size > 0
            except Exception:
                ok = False
            if ok:
                tmp.unlink(missing_ok=True)
            else:
                final = tmp
            print(f"[视频] {f.name}  {nframe} 帧  {time.time()-t0:.1f}s -> {final}")
        else:
            print(f"[图片] {f.name} -> {outdir}")
        print("   框数（逐帧累计）:", counts)
    print(f"\n全部结果在: {outroot}")


if __name__ == "__main__":
    main()
