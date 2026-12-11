import glob
import os
import shutil
import yaml

n = ["农夫山泉", "可口可乐", "百事可乐", "雪碧", "芬达", "冰红茶", "尖叫", "旺仔牛奶", "红牛", "王老吉", "乐事原味", "乐事番茄味"]
a = {0: 1, 1: 2, 2: 3, 3: 4, 4: 0, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9}
b = yaml.safe_load(open("data/lays/data.yaml"))["names"]
c = {b.index(k): 10 for k in ["Salt", "Classic Salt", "Classic", "Original"]}
c[b.index("Tomato Ketchup")] = 11


def copy(i, l, m, s):
    t = []
    for x in open(l).read().split("\n"):
        if not x.strip():
            continue
        k = int(x.split()[0])
        if k not in m:
            return
        v = [float(y) for y in x.split()[1:]]
        if len(v) > 4:
            p, q = v[0::2], v[1::2]
            v = [(min(p) + max(p)) / 2, (min(q) + max(q)) / 2, max(p) - min(p), max(q) - min(q)]
        t.append(" ".join([str(m[k])] + [f"{y:.6f}" for y in v]))
    if not t:
        return
    f = os.path.splitext(os.path.basename(i))[0]
    shutil.copy(i, f"data/all/{s}/images/{f}{os.path.splitext(i)[1]}")
    open(f"data/all/{s}/labels/{f}.txt", "w").write("\n".join(t) + "\n")


shutil.rmtree("data/all", ignore_errors=True)
for s in ["train", "val"]:
    os.makedirs(f"data/all/{s}/images")
    os.makedirs(f"data/all/{s}/labels")
for s in ["train", "val"]:
    for l in glob.glob(f"data/drink/labels/{s}/*.txt"):
        i = glob.glob(l.replace("labels", "images")[:-4] + ".*")[0]
        copy(i, l, a, s)
for s, d in [("train", "train"), ("valid", "val"), ("test", "val")]:
    for l in glob.glob(f"data/lays/{s}/labels/*.txt"):
        i = glob.glob(l.replace("labels", "images")[:-4] + ".*")[0]
        copy(i, l, c, d)
yaml.safe_dump({"path": os.path.abspath("data/all"), "train": "train/images", "val": "val/images", "names": dict(enumerate(n))}, open("data.yaml", "w"), allow_unicode=True)
for s in ["train", "val"]:
    print(s, len(os.listdir(f"data/all/{s}/images")))
