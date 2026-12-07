#!/usr/bin/env python3
"""汇总 results/*.json 为 summary.json（支持分批训练后汇总）。"""
import glob, json, os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, '*.json')))
        if not f.endswith(('summary.json', 'stress.json'))]
order = ['yolo11n', 'yolo11s', 'yolo11m', 'yolov8n', 'yolov8s', 'yolov8m']
rows.sort(key=lambda r: order.index(r['model']) if r['model'] in order else 99)
json.dump(rows, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
print('| model | params(M) | mAP50 | mAP50-95 | P | R | infer(ms) |')
print('|---|---|---|---|---|---|---|')
for r in rows:
    print(f"| {r['model']} | {r['params_m']} | {r['map50']} | {r['map50_95']} | "
          f"{r['precision']} | {r['recall']} | {r['speed_ms']} |")
