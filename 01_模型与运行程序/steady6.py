"""对连续视频做轻量去重和短时品牌跟踪。只采用当前帧中实际检测到的框。"""
from dataclasses import dataclass
import math

import cv2


def overlap(a, b):
    area = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area
    return area/union if union > 0 else 0.


@dataclass
class Track:
    row: list
    label: int
    hits: int = 0
    changed: int = 0
    elongated: int = 0


class VideoFilter:
    def __init__(self, names, fps=30, conf=.35, confirm=True, support=True):
        self.water = {idx for idx, name in names.items()
                      if name in ('water_yibao', 'water_chunyue', 'water_chunshuile')}
        self.conf = conf
        self.low = conf * .65 if support else conf
        self.instant = max(conf, .70) if confirm else conf
        fps = fps if math.isfinite(fps) and 0 < fps <= 240 else 30
        self.min_hits = max(4, round(.25*fps))
        self.limit = max(3, round(1.0*fps))
        self.side = max(2, round(.18*fps))
        self.reset()

    def reset(self):
        self.tracks = []
        self.previous = None

    def apply(self, rows, frame=None, shape=None):
        if frame is not None:
            shape = frame.shape[:2]
        if frame is not None:
            thumb = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_LINEAR)
            if self.previous is not None and sum(cv2.mean(cv2.absdiff(thumb, self.previous))[:3]) > 135:
                self.tracks = []
            self.previous = thumb
        # 每个候选仅依附一个位置。重叠非常高的重复框只取一个。
        groups = []
        for row in sorted((list(r) for r in rows if r[4] >= self.low), key=lambda r: -r[4]):
            for group in groups:
                if overlap(group[0], row) > .86:
                    group.append(row)
                    break
            else:
                groups.append([row])

        # 同时检查前后两个方向，避免在两瓶水相交时把品牌转移给另一瓶。
        links = []
        for i, g in enumerate(groups):
            label = int(g[0][5])
            for j, old in enumerate(self.tracks):
                if label != old.label and not (label in self.water and old.label in self.water):
                    continue
                ov = overlap(g[0], old.row)
                if ov >= .34:
                    links.append((ov, i, j))
        matches, used = {}, set()
        for ov, i, j in sorted(links, reverse=True):
            if i not in matches and j not in used:
                clear = not any((x == i or y == j) and (x, y) != (i, j) and z >= ov-.18
                                for z, x, y in links)
                matches[i] = (self.tracks[j], ov, clear)
                used.add(j)

        new, output, tracked = [], [], set()
        for i, g in enumerate(groups):
            row = g[0]
            label = int(row[5])
            old, ov, clear = matches.get(i, (None, 0., False))
            t = Track(row, label, int(row[4] >= max(.65, self.conf)))
            held = False
            interior = (shape is None or min(row[0], row[1], shape[1]-row[2], shape[0]-row[3]) > 2.)
            if not interior:
                t.hits = 0
            if old is not None:
                if label == old.label:
                    t.hits += old.hits if clear and interior else 0
                elif (interior and clear and old.hits >= self.min_hits and ov >= .50
                      and old.changed < self.limit and row[4] >= self.conf):
                    w, h = row[2]-row[0], row[3]-row[1]
                    side = max(w, h) > 1.70*min(w, h)
                    count = old.elongated+1 if side else 0
                    if count <= self.side:
                        same = next((r for r in g if int(r[5]) == old.label and r[4] >= self.conf), None)
                        held = same is None
                        row = same if same is not None else row[:5] + [float(old.label)]
                        t = Track(row, old.label, old.hits, old.changed+1, count)
            new.append(t)
            # 新出现的低分框需在下一帧再次出现。没有当前框就不显示。
            if row[4] < self.instant and (old is None or old.label != t.label):
                continue
            if row[4] < self.conf and (not clear or old.row[4] < self.conf or old.hits < 2):
                continue
            if held:
                tracked.add(len(output))
            output.append(row)
        self.tracks = new
        # tracked 是沿用的类别，不把另一品牌的分数当成它的置信度显示。
        return output, tracked
