#!/usr/bin/env python3
"""把 angles.json 画成旋转增广对比图。"""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(OUT, 'results', 'angles.json')))
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'Noto Sans CJK HK', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
tags = [r['tag'] for r in rows]
keys = ['map50_all', 'upright', 'tilted', 'horizontal']
labels = ['总体 mAP50', '竖直(upright)', '倾斜(tilted)', '水平(horizontal)']
import numpy as np
x = np.arange(len(keys)); w = 0.8 / max(len(tags), 1)
fig, ax = plt.subplots(figsize=(7, 4))
for i, (tag, r) in enumerate(zip(tags, rows)):
    vals = [r.get(k) or 0 for k in keys]
    ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=tag)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('mAP50'); ax.grid(axis='y', alpha=.3)
ax.legend(title='rotation aug'); plt.title('E1: 旋转增广消融（按目标朝向切片）')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'results', 'angles.png'), dpi=150)
print('plot saved')
