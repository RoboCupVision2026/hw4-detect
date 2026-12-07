#!/usr/bin/env python3
"""把 sweep.json 画成两张图：分辨率-mAP / 置信度-PRF。"""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(OUT, 'results', 'sweep.json')))
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'Noto Sans CJK HK', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

rows = res['resolution']
sz = [r['imgsz'] for r in rows]
m50 = [r['mAP50'] for r in rows]
m = [r['mAP50_95'] for r in rows]
f1 = [r['f1'] for r in rows]
fig, ax1 = plt.subplots(figsize=(6, 4))
ax1.plot(sz, m50, 'o-', label='mAP50')
ax1.plot(sz, m, 's-', label='mAP50-95')
ax1.set_xlabel('inference imgsz'); ax1.set_ylabel('mAP'); ax1.grid(alpha=.3); ax1.legend()
ax2 = ax1.twinx(); ax2.plot(sz, f1, '^--', color='tab:red', label='F1@conf0.25')
ax2.set_ylabel('F1'); ax2.legend(loc='lower right')
plt.title('E4: 推理分辨率 vs 精度')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'results', 'sweep_resolution.png'), dpi=150)

th = res['threshold']
c = [t['conf'] for t in th]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(c, [t['precision'] for t in th], 'o-', label='precision')
ax.plot(c, [t['recall'] for t in th], 's-', label='recall')
ax.plot(c, [t['f1'] for t in th], '^-', label='F1')
ax.set_xlabel('conf threshold'); ax.set_ylabel('score'); ax.grid(alpha=.3); ax.legend()
plt.title(f"E4: 置信度阈值扫描 (imgsz={res['best_imgsz']})")
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'results', 'sweep_conf.png'), dpi=150)
print('plots saved')
