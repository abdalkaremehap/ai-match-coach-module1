"""Jersey step 5b: our own single-stage number model (idea from Grad et al., CVPRW 2025:
one network that both decides whether a number is visible and reads it, with a confidence).

    python -m src.jersey.own_model            # train on the laptop, then read valid/test and vote

Network: ResNet18 (ImageNet weights) on the 64x64 torso crop, three heads on the 512-d feature:
    length  3 classes: 0 = no readable number, 1 = one digit, 2 = two digits
    digit1  10 classes: the first digit (the only one for 1-digit numbers)
    digit2  10 classes: the second digit (only trained on 2-digit numbers)
Confidence of a crop = P(length) * P(digit1) [* P(digit2)]; "not readable" = length 0.
Because it reads digit by digit, it can read numbers that never appear in training (e.g. 42, 59, 99).

Training data (train split only):
    readable:     crops of numbered tracks with step-4 readability >= 0.9 (label = track number),
                  sampled with weight 1/sqrt(count of that number) so "10" does not dominate
    not readable: the step-3 NOT READABLE crops (label length 0)
Each epoch draws half readable, half not readable. The epoch is picked on valid (track accuracy).
Output: models/jersey_own_r18.pt, data/jersey/own_<split>.csv (same columns as the PARSeq reads).
"""
import csv
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.jersey.legibility import augment, evaluate, load_batch, load_reads_legib, vote
from src.jersey.torso import JERSEY, ROOT

WEIGHTS = ROOT / "models" / "jersey_own_r18.pt"
EPOCHS, PER_EPOCH, BATCH, LR = 12, 24000, 128, 5e-4


class NumberNet(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
        self.backbone = m
        self.drop = nn.Dropout(0.2)
        self.length, self.digit1, self.digit2 = nn.Linear(512, 3), nn.Linear(512, 10), nn.Linear(512, 10)

    def forward(self, x):
        f = self.drop(self.backbone(x))
        return self.length(f), self.digit1(f), self.digit2(f)


def targets(rows: list[dict], device):
    """label -1 (not readable) -> length 0; otherwise length 1/2 and the digits (-100 = ignored)."""
    L, d1, d2 = [], [], []
    for r in rows:
        n = int(r["num"])
        if n < 0:
            L.append(0); d1.append(-100); d2.append(-100)
        elif n < 10:
            L.append(1); d1.append(n); d2.append(-100)
        else:
            L.append(2); d1.append(n // 10); d2.append(n % 10)
    return [torch.tensor(v, device=device) for v in (L, d1, d2)]


@torch.no_grad()
def read(model, rows: list[dict], device, batch: int = 512):
    """-> list of (number or None, confidence)."""
    model.eval()
    out = []
    for i in range(0, len(rows), batch):
        with torch.autocast("cuda", enabled=device == "cuda"):
            lo, a, b = (t.float().softmax(-1) for t in model(load_batch(rows[i:i + batch], device)))
        pl, L = lo.max(-1)
        p1, d1 = a.max(-1)
        p2, d2 = b.max(-1)
        for k in range(len(L)):
            if L[k] == 0:
                out.append((None, float(pl[k])))
            elif L[k] == 1:
                out.append((int(d1[k]) if d1[k] > 0 else None, float(pl[k] * p1[k])))
            else:
                n = int(d1[k]) * 10 + int(d2[k])
                out.append((n if d1[k] > 0 else None, float(pl[k] * p1[k] * p2[k])))
    return out


def write_reads(model, split: str, device) -> None:
    rows = list(csv.DictReader(open(JERSEY / f"{split}_crops.csv")))
    res = read(model, rows, device)
    with open(JERSEY / f"own_{split}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seq", "track", "frame", "jersey", "h", "text", "conf"])
        for r, (n, c) in zip(rows, res):
            wr.writerow([r["seq"], r["track"], r["frame"], r["jersey"], r["h"], "" if n is None else n, f"{c:.4f}"])


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(0)
    torch.manual_seed(0)
    crops = csv.DictReader(open(JERSEY / "train_crops.csv"))
    leg = csv.DictReader(open(JERSEY / "legib_train.csv"))
    pos = [dict(c, num=c["jersey"]) for c, l in zip(crops, leg)
           if int(c["jersey"]) >= 0 and float(l["legib"]) >= 0.9]
    neg = [dict(r, num="-1") for r in csv.DictReader(open(JERSEY / "legibility_train.csv")) if r["label"] == "0"]
    count = Counter(r["num"] for r in pos)
    w = torch.tensor([count[r["num"]] ** -0.5 for r in pos])
    print(f"train: {len(pos)} readable crops ({len(count)} numbers), {len(neg)} not readable")

    model = NumberNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * (PER_EPOCH // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best = -1.0
    for ep in range(EPOCHS):
        model.train()
        data = [pos[j] for j in torch.multinomial(w, PER_EPOCH // 2, replacement=True).tolist()]
        data += random.sample(neg, PER_EPOCH // 2)
        random.shuffle(data)
        total = 0.0
        for i in range(0, len(data) - BATCH + 1, BATCH):
            part = data[i:i + BATCH]
            x = augment(load_batch(part, device))
            L, d1, d2 = targets(part, device)
            with torch.autocast("cuda", enabled=device == "cuda"):
                lo, a, b = model(x)
                loss = (F.cross_entropy(lo.float(), L) + F.cross_entropy(a.float(), d1, ignore_index=-100)
                        + (F.cross_entropy(b.float(), d2, ignore_index=-100) if (d2 >= 0).any() else 0))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        # pick the epoch on valid track accuracy (no step-4 filter: the model decides readability itself)
        write_reads(model, "valid", device)
        tr = load_reads_legib("valid", "own")
        acc = max(evaluate(tr, 0.0, c, s)["ok"] for c in (0.1, 0.3, 0.5, 0.7, 0.9) for s in (0.5, 1, 2, 3)) / len(tr)
        print(f"epoch {ep + 1}/{EPOCHS}  loss {total / (len(data) // BATCH):.3f}  valid track accuracy {acc:.1%}",
              flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), WEIGHTS)
    print(f"best valid track accuracy {best:.1%} -> {WEIGHTS}")

    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    for s in ("valid", "test"):
        write_reads(model, s, device)
    print("\n-- our model alone (single stage) --")
    vote(["valid", "test"], reader="own", legib_grid=(0.0,))
    print("\n-- our model + step-4 readability filter --")
    vote(["valid", "test"], reader="own")


if __name__ == "__main__":
    main()
