from pathlib import Path
from ultralytics import YOLO
import yaml

names = Path('labels.txt').read_text().split()
assert len(names) == 8

cfg = dict(path=str(Path('dataset').resolve()), names=names)

for s in ('train', 'val', 'test'):
    cfg[s] = 'images/' + s

Path('data.yaml').write_text(yaml.safe_dump(cfg))

model = YOLO('yolo11n.pt')

model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    batch=8,
    device=0
)