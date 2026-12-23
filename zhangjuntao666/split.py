from pathlib import Path
from shutil import copy

imgs = list(Path('selected').glob('*.jpg'))
Path('check').mkdir(exist_ok=True)

for p in imgs:
    t = Path('ann') / (p.stem + '.txt')
    if not t.exists() or not t.read_text().strip():
        copy(p, 'check')

    n = int(p.name[4:8])
    s = 'train' if n < 18 else 'val' if n < 22 else 'test'

    a = Path('dataset/images', s)
    b = Path('dataset/labels', s)

    for d in (a, b):
        d.mkdir(parents=True, exist_ok=True)

    copy(p, a)
    if t.exists():
        copy(t, b)
    else:
        (b / t.name).touch()

for d in Path('dataset/images').iterdir():
    print(d.name, len(list(d.glob('*.jpg'))))