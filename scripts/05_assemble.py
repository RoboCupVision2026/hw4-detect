#!/usr/bin/env python3
"""05 拼接最终演示视频: 所有 *annotated.mp4 按固定顺序 -> 1080p H.264 合并
用法: .venv/bin/python scripts/05_assemble.py
输出: videos/demo_annotated.mp4
"""
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent
VDIR = ROOT / "videos" / "OPPO-PKZ110的相册" / "最近照片" / "2026-12"
ORDER = ["VID_20261223_224314_annotated.mp4",   # 1. 教室复杂背景: 红瓶
         "VID20261224111707_annotated.mp4",     # 2. 绿瓶距离 + 红绿同框(款式区分)
         "VID20261224113926_annotated.mp4"]     # 3. 宿舍多物品: 魔爪/红瓶/洗发水
FF = imageio_ffmpeg.get_ffmpeg_exe()


def main():
    clips = [VDIR / n for n in ORDER if (VDIR / n).exists()]
    # 其余新来的标注片段按修改时间追加
    extras = sorted([p for p in VDIR.glob("*_annotated.mp4") if p.name not in ORDER],
                    key=lambda p: p.stat().st_mtime)
    clips += extras
    if not clips:
        print("没有找到标注好的视频, 先运行 04_demo.py")
        return
    print("拼接顺序:")
    for c in clips:
        print(f"  {c.name}")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 统一转 1920x1080 30fps H.264
        for i, c in enumerate(clips):
            out = td / f"clip{i}.mp4"
            r = subprocess.run(
                [FF, "-y", "-i", str(c), "-vf", "scale=1920:1080", "-r", "30",
                 "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-an", str(out)],
                capture_output=True, text=True)
            if r.returncode != 0:
                print(f"[失败] {c.name}: {r.stderr[-300:]}")
                return
            print(f"[转码] {c.name} -> clip{i}.mp4")
        # concat
        lst = td / "list.txt"
        lst.write_text("\n".join(f"file '{td / f'clip{i}.mp4'}'" for i in range(len(clips))),
                       encoding="utf-8")
        final = ROOT / "videos" / "demo_annotated.mp4"
        r = subprocess.run([FF, "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                            "-c", "copy", str(final)], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[失败] 拼接: {r.stderr[-300:]}")
            return
    size = final.stat().st_size / 1e6
    print(f"[完成] {final} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
