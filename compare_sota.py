"""Fine-tuning of the state-of-the-art models of Table 12 on the same split
(ViT-B/16, Swin-T, EfficientNet-B0, EfficientNet-B3), with PyTorch + timm.

  python compare_sota.py --model vit_base_patch16_224 --seed 11
  python compare_sota.py --all          # 4 models x 5 seeds
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

import config as C
from src.data import load_image, read_split
from src.train_head import metrics

MODELS = {
    "vit_base_patch16_224": "ViT-B/16",
    "swin_tiny_patch4_window7_224": "Swin-T",
    "efficientnet_b0": "EfficientNet-B0",
    "efficientnet_b3": "EfficientNet-B3",
}


class Split(Dataset):
    def __init__(self, name, tf):
        self.paths, self.labels = read_split(name)
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(load_image(self.paths[i])), int(self.labels[i])


def transforms(model, train):
    cfg = model.pretrained_cfg
    norm = T.Normalize(cfg["mean"], cfg["std"])
    aug = [T.RandomRotation(C.AUGMENT["rotation_deg"]), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
           T.ColorJitter(brightness=C.AUGMENT["brightness"])] if train else []
    return T.Compose(aug + [T.ToTensor(), norm])


def run(name, seed, epochs, lr=1e-4, wd=0.05):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(name, pretrained=True, num_classes=2).to(dev)
    dl = lambda s, tr: DataLoader(Split(s, transforms(model, tr)), batch_size=C.BATCH_SIZE,
                                  shuffle=tr, num_workers=2)
    tr, va, te = dl("train", True), dl("val", False), dl("test", False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.CrossEntropyLoss()

    def evaluate(loader):
        model.eval(); ys, ps = [], []
        with torch.no_grad():
            for x, y in loader:
                ps.append(model(x.to(dev)).argmax(1).cpu()); ys.append(y)
        return metrics(torch.cat(ys).numpy(), torch.cat(ps).numpy())

    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        for x, y in tr:
            opt.zero_grad()
            loss_fn(model(x.to(dev)), y.to(dev)).backward()
            opt.step()
        sched.step()
        f1 = evaluate(va)["f1"]
        if f1 > best:
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"{name} seed {seed} epoch {ep + 1}/{epochs} val F1={f1:.4f}")
    model.load_state_dict(best_state)
    res = {"model": MODELS[name], "seed": seed, "test": evaluate(te),
           "params_M": sum(p.numel() for p in model.parameters()) / 1e6}

    # inference time per image, batch size 1
    model.eval(); x = torch.randn(1, 3, C.IMG_SIZE, C.IMG_SIZE, device=dev)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            model(x)
        if dev == "cuda":
            torch.cuda.synchronize()
    res["inference_ms"] = 1000 * (time.perf_counter() - t0) / 200
    C.ensure_dirs()
    (C.RESULT_DIR / f"sota_{name}_s{seed}.json").write_text(json.dumps(res, indent=2))
    print(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="efficientnet_b0")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--epochs", type=int, default=C.FINAL_EPOCHS)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    jobs = [(m, s) for m in MODELS for s in C.REPEAT_SEEDS] if a.all else [(a.model, a.seed)]
    for m, s in jobs:
        run(m, s, a.epochs)
