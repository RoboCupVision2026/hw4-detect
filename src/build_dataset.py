"""build_dataset.py — 把 frames/ + 自动生成的 txt 组装成 YOLO 数据集。

规则:
  - 跳过 _blur / _extra 等以下划线开头的目录
  - 文件名加目录前缀，避免不同视频的 00000.jpg 冲突
  - background 目录按比例拆分到 train/val（负样本两边都要有）
  - 每类按视频累计帧数凑够 20% 进 val（至少 1 个、最多 3 个视频）

用法:
    python build_dataset.py
    python build_dataset.py --val-folders red_water_small_upright_close_01
"""

import argparse
import shutil
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", default="../frames")
    p.add_argument("--dataset", default="../dataset")
    p.add_argument("--val-folders", default="",
                   help="额外整段进 val 的目录，逗号分隔")
    p.add_argument("--val-ratio", type=float, default=0.2,
                   help="每类验证集目标帧数比例")
    p.add_argument("--neg-val-ratio", type=float, default=0.25,
                   help="背景负样本进验证集的比例")
    return p.parse_args()


def main():
    args = parse_args()
    frames = Path(args.frames).expanduser().resolve()
    dataset = Path(args.dataset).expanduser().resolve()
    val_set = {s.strip() for s in args.val_folders.split(",") if s.strip()}

    # 每个类别按视频累计帧数凑够 val_ratio 进验证集：
    # 至少 1 个视频，最多 3 个；优先取排序靠后的视频，保证验证集来自独立视频
    from collections import defaultdict
    keys = ("red_water", "green_water", "cola", "sprite", "shampoo",
            "chips_original", "chips_tomato", "iced_tea", "jelly")
    groups = defaultdict(list)
    for d in sorted(p for p in frames.iterdir() if p.is_dir() and not p.name.startswith("_")):
        name = d.name
        k = next((x for x in keys if name.startswith(x)), None)
        if k is None:
            k = "pair" if "pair" in name else ("background" if "background" in name else "misc")
        groups[k].append(d)
    print("[划分] 每类验证集:")
    from itertools import combinations
    for k in keys:
        ds = sorted(groups.get(k, []))
        if not ds:
            continue
        counts = [len(list(d.glob("*.jpg"))) for d in ds]
        total = sum(counts)
        target = max(1, round(total * args.val_ratio))
        best = None
        # 枚举 1~3 个视频的组合，取帧数最接近 target 的一组
        for n in range(1, min(3, len(ds)) + 1):
            for combo in combinations(range(len(ds)), n):
                acc = sum(counts[i] for i in combo)
                score = (abs(acc - target), n)
                if best is None or score < best[0]:
                    best = (score, combo, acc)
        _, combo, acc = best
        chosen = [ds[i].name for i in combo]
        val_set.update(chosen)
        print(f"  {k:<16s} 总 {total:4d} 帧 -> 验证 {acc:4d} 帧 "
              f"({acc / total:.0%}) / {len(chosen)} 个视频")
    print(f"[划分] 验证集视频 {len(val_set)} 个: {', '.join(sorted(val_set))}")

    # 清空旧数据，避免残留
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            d = dataset / kind / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

    stats = {"train": {"img": 0, "box": 0}, "val": {"img": 0, "box": 0}}

    for folder in sorted(d for d in frames.iterdir()
                         if d.is_dir() and not d.name.startswith("_")):
        images = sorted(folder.glob("*.jpg"))
        if not images:
            continue

        is_background = "background" in folder.name
        n_val = int(len(images) * args.neg_val_ratio) if is_background else 0
        val_indices = set(range(0, n_val))

        for idx, img in enumerate(images):
            if is_background:
                split = "val" if idx in val_indices else "train"
            else:
                split = "val" if folder.name in val_set else "train"

            new_stem = f"{folder.name}__{img.stem}"
            dst_img = dataset / "images" / split / (new_stem + ".jpg")
            dst_lbl = dataset / "labels" / split / (new_stem + ".txt")

            shutil.copy2(img, dst_img)

            src_lbl = img.with_suffix(".txt")
            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)
            else:
                dst_lbl.write_text("")

            lines = [ln for ln in dst_lbl.read_text().splitlines() if ln.strip()]
            stats[split]["img"] += 1
            stats[split]["box"] += len(lines)

    total_img = stats["train"]["img"] + stats["val"]["img"]
    total_box = stats["train"]["box"] + stats["val"]["box"]
    print(f"train: {stats['train']['img']:4d} 张, {stats['train']['box']:4d} 个框")
    print(f"val  : {stats['val']['img']:4d} 张, {stats['val']['box']:4d} 个框")
    print(f"合计 : {total_img:4d} 张, {total_box:4d} 个框")

    # 统计每个类别的图片数和框数
    from collections import Counter
    cnt = {"train": Counter(), "val": Counter()}
    imgs = {"train": Counter(), "val": Counter()}
    for split in ("train", "val"):
        for txt in (dataset / "labels" / split).glob("*.txt"):
            lines = [ln for ln in txt.read_text().splitlines() if ln.strip()]
            for c in {int(ln.split()[0]) for ln in lines}:
                imgs[split][c] += 1
            for ln in lines:
                cnt[split][int(ln.split()[0])] += 1
    names = {0: "red_water", 1: "green_water", 2: "cola", 3: "sprite",
             4: "shampoo", 5: "chips_original", 6: "chips_tomato",
             7: "iced_tea", 8: "jelly"}
    print("\n每类图片/框数:")
    print(f"  {'类别':<16s}{'train图':>8}{'val图':>7}{'框数':>7}")
    for cid in sorted(names):
        print(f"  {names[cid]:<16s}{imgs['train'][cid]:>8d}{imgs['val'][cid]:>7d}"
              f"{cnt['train'][cid] + cnt['val'][cid]:>7d}")
    print(f"\n数据集目录: {dataset}")


if __name__ == "__main__":
    main()
