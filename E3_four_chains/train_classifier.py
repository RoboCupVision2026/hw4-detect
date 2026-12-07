#!/usr/bin/env python3
"""E3 链 B（级联）的款式分类器：用 GT 框裁 crop，训练 ResNet18 做 14 类款式分类。

crop 用 letterbox 保持长宽比（这样长宽/尺寸信息不会在 resize 时被抹掉）。

用法: python E3_four_chains/train_classifier.py [--epochs 25]
"""
import argparse, os, json, glob
import numpy as np, cv2, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import common

ROOT = common.ROOT
OUT = os.path.join(ROOT, 'E3_four_chains', 'results')
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_letterbox(img, box, margin=0.08, size=SIZE):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - w * margin)); x2 = min(img.shape[1], int(x2 + w * margin))
    y1 = max(0, int(y1 - h * margin)); y2 = min(img.shape[0], int(y2 + h * margin))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        crop = img
    h0, w0 = crop.shape[:2]
    s = size / max(h0, w0)
    nw, nh = max(1, int(round(w0 * s))), max(1, int(round(h0 * s)))
    crop = cv2.resize(crop, (nw, nh))
    canvas = np.full((size, size, 3), 114, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = crop
    return canvas


class CropDS(Dataset):
    def __init__(self, split, train=False):
        self.items = []
        gts = common.load_gt(split)
        for img, bs in gts.items():
            path = os.path.join(common.DATA, 'images', split, img + '.jpg')
            im = cv2.imread(path)
            if im is None:
                continue
            for b in bs:
                self.items.append((im, [b[1], b[2], b[3], b[4]], int(b[0])))
        self.train = train
        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=12, translate=(0.05, 0.05), scale=(0.85, 1.15)),
            transforms.ColorJitter(0.25, 0.25, 0.25, 0.05),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        ])
        self.tf_val = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        im, box, lab = self.items[i]
        c = crop_letterbox(im, box)
        c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
        t = self.tf(c) if self.train else self.tf_val(c)
        return t, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    tr = CropDS('train', train=True); va = CropDS('val')
    print('train crops', len(tr), 'val crops', len(va), flush=True)
    dl_tr = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=6, drop_last=True)
    dl_va = DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=6)

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, common.NCLS)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = 0.0; best_state = None; hist = []
    for ep in range(a.epochs):
        model.train(); tot = cor = 0; lsum = 0.0
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); out = model(x); loss = lossf(out, y)
            loss.backward(); opt.step()
            lsum += loss.item() * len(y); cor += (out.argmax(1) == y).sum().item(); tot += len(y)
        sched.step()
        model.eval(); vtot = vcor = 0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(dev), y.to(dev)
                vcor += (model(x).argmax(1) == y).sum().item(); vtot += len(y)
        vacc = vcor / vtot
        hist.append(dict(epoch=ep + 1, train_loss=round(lsum / tot, 4), train_acc=round(cor / tot, 4),
                         val_acc=round(vacc, 4)))
        print(hist[-1], flush=True)
        if vacc > best:
            best = vacc; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    torch.save(dict(state_dict=best_state, classes=common.CLASSES, size=SIZE), os.path.join(OUT, 'classifier.pt'))

    # 每族款式准确率 + 混淆矩阵
    per_family = {}
    conf = np.zeros((common.NCLS, common.NCLS), int)
    with torch.no_grad():
        for x, y in dl_va:
            x, y = x.to(dev), y.to(dev)
            p = model(x).argmax(1).cpu().numpy()
            for t, q in zip(y.cpu().numpy(), p):
                conf[t, q] += 1
    for f in range(common.NFAM):
        mem = common.FAMILY_MEMBERS[f]
        idx = [i for i in mem if conf[i].sum() > 0]
        if not idx:
            per_family[common.FAMILY_NAMES[f]] = None; continue
        acc = sum(conf[i, i] for i in idx) / sum(conf[i].sum() for i in idx)
        per_family[common.FAMILY_NAMES[f]] = round(float(acc), 4)
    res = dict(best_val_acc=round(float(best), 4), per_family_val_acc=per_family,
               confusion=conf.tolist(), history=hist,
               weights=os.path.join(OUT, 'classifier.pt'))
    json.dump(res, open(os.path.join(OUT, 'classifier.json'), 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('best_val_acc', 'per_family_val_acc')}, indent=1))


if __name__ == '__main__':
    main()
