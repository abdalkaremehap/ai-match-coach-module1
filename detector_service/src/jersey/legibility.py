"""Jersey step 4: readability (legibility) classifier: torso crop -> "is a full number visible?".

    python -m src.jersey.legibility train            # trains on the step-3 labels (train), picks the best epoch on valid
    python -m src.jersey.legibility score            # scores every valid/test crop -> data/jersey/legib_<split>.csv
    python -m src.jersey.legibility vote             # step-2 voting again, now only on crops the filter accepts

Model: ResNet18 (ImageNet weights), torso resized to 64x64, one output (logit).
Data:  all READABLE crops + a random 30k of the NOT READABLE ones (from legibility_train.csv), loss weighted
       for the imbalance. Images are read from disk per batch (the laptop has little free RAM).
Augmentation on the GPU: small random zoom/shift and brightness/contrast. No horizontal flip: a mirrored
"21" is not a readable "21".
Test is never used here except in the final 'vote' report; all choices are made on valid.
"""
import argparse
import csv
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.jersey.parseq_baseline import as_number, report
from src.jersey.torso import JERSEY, ROOT, torso

SIZE = 64
N_NEG = 30000
EPOCHS = 10
BATCH = 128
WEIGHTS = ROOT / "models" / "jersey_legibility_r18.pt"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
POOL = ThreadPoolExecutor(8)


def build_model() -> nn.Module:
    import torchvision
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(512, 1)
    return m


def load_batch(rows: list[dict], device) -> torch.Tensor:
    def one(r):
        t = torso(r)
        return cv2.cvtColor(cv2.resize(t, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(np.stack(list(POOL.map(one, rows)))).to(device)
    x = x.permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(device)) / STD.to(device)


def augment(x: torch.Tensor) -> torch.Tensor:
    b = x.shape[0]
    s = torch.empty(b, device=x.device).uniform_(0.85, 1.1)      # zoom
    t = torch.empty(b, 2, device=x.device).uniform_(-0.1, 0.1)   # shift
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = s, s, t
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border",
                      align_corners=False)
    c = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.7, 1.3)   # contrast
    br = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-0.3, 0.3)  # brightness
    return x * c + br


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


@torch.no_grad()
def predict(model, rows: list[dict], device, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(rows), batch):
        with torch.autocast("cuda", enabled=device == "cuda"):
            out.append(torch.sigmoid(model(load_batch(rows[i:i + batch], device)).float()).squeeze(1).cpu())
    return torch.cat(out).numpy()


def train() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(0)
    torch.manual_seed(0)
    tr = list(csv.DictReader(open(JERSEY / "legibility_train.csv")))
    pos = [r for r in tr if r["label"] == "1"]
    neg = random.sample([r for r in tr if r["label"] == "0"], N_NEG)
    data = pos + neg
    va = list(csv.DictReader(open(JERSEY / "legibility_valid.csv")))
    y_va = np.array([int(r["label"]) for r in va])
    print(f"train: {len(pos)} readable + {len(neg)} not readable | valid: {y_va.sum()} + {len(y_va) - y_va.sum()}")

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = EPOCHS * (len(data) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(len(neg) / len(pos), device=device))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best = -1.0
    for ep in range(EPOCHS):
        model.train()
        random.shuffle(data)
        total = 0.0
        for i in range(0, len(data) - BATCH + 1, BATCH):
            part = data[i:i + BATCH]
            x = augment(load_batch(part, device))
            y = torch.tensor([float(r["label"]) for r in part], device=device).unsqueeze(1)
            with torch.autocast("cuda", enabled=device == "cuda"):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(part)
        p = predict(model, va, device)
        ap = average_precision(y_va, p)
        pred = p >= 0.5
        prec = (pred & (y_va == 1)).sum() / max(1, pred.sum())
        rec = (pred & (y_va == 1)).sum() / max(1, (y_va == 1).sum())
        print(f"epoch {ep + 1}/{EPOCHS}  train loss {total / len(data):.4f}  valid AP {ap:.3f}  "
              f"precision {prec:.3f}  recall {rec:.3f} (at 0.5)", flush=True)
        if ap > best:
            best = ap
            torch.save(model.state_dict(), WEIGHTS)
    print(f"best valid AP {best:.3f} -> {WEIGHTS}")


def score(splits: list[str]) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    for s in splits:
        rows = list(csv.DictReader(open(JERSEY / f"{s}_crops.csv")))
        p = predict(model, rows, device)
        with open(JERSEY / f"legib_{s}.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["seq", "track", "frame", "legib"])
            for r, v in zip(rows, p):
                wr.writerow([r["seq"], r["track"], r["frame"], f"{v:.4f}"])
        print(f"{s}: scored {len(rows)} crops, {np.mean(p >= 0.5):.1%} called readable")


def load_reads_legib(split: str, reader: str = "parseq") -> dict:
    """track -> (true number, [(read number or None, reader confidence, readability score), ...])
    reader: which reads file, data/jersey/<reader>_<split>.csv (pretrained PARSeq, fine-tuned, our model)"""
    tracks = defaultdict(lambda: [None, []])
    reads = csv.DictReader(open(JERSEY / f"{reader}_{split}.csv"))
    leg = csv.DictReader(open(JERSEY / f"legib_{split}.csv"))
    for r, l in zip(reads, leg):
        assert r["track"] == l["track"] and r["frame"] == l["frame"]
        t = tracks[(r["seq"], r["track"])]
        t[0] = int(r["jersey"])
        t[1].append((as_number(r["text"]), float(r["conf"]), float(l["legib"])))
    return tracks


def vote_legib(reads: list, l_min: float, c_min: float, s_min: float) -> int:
    score_ = defaultdict(float)
    for n, c, l in reads:
        if n is not None and l >= l_min and c >= c_min:
            score_[n] += c
    if not score_:
        return -1
    best = max(score_, key=score_.get)
    return best if score_[best] >= s_min else -1


def evaluate(tracks: dict, *th) -> dict:
    res = defaultdict(int)
    for gt, reads in tracks.values():
        p = vote_legib(reads, *th)
        res["n"] += 1
        res["ok"] += p == gt
        if gt >= 0:
            res["num"] += 1
            res["num_ok"] += p == gt
            res["num_wrong"] += p not in (gt, -1)
            res["num_unknown"] += p == -1
        else:
            res["unk"] += 1
            res["unk_ok"] += p == -1
    return res


def vote(splits: list[str], reader: str = "parseq", legib_grid=(0.0, 0.3, 0.5, 0.7, 0.9)) -> dict:
    """legib_grid=(0.0,) means: do not use the step-4 readability filter (e.g. for our single-stage model)."""
    val = load_reads_legib("valid", reader)
    grid = [(l, c, s) for l in legib_grid for c in (0.1, 0.3, 0.5, 0.7, 0.9) for s in (0.5, 1, 2, 3)]
    best = max(grid, key=lambda th: evaluate(val, *th)["ok"])
    print(f"[{reader}] thresholds chosen on valid: readability >= {best[0]}, reader conf >= {best[1]}, "
          f"track score >= {best[2]}")
    results = {}
    for s in splits:
        results[s] = evaluate(load_reads_legib(s, reader), *best)
        report(f"{s} [{reader}] (with readability filter)", results[s])
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["train", "score", "vote"])
    ap.add_argument("--splits", nargs="+", default=["valid", "test"])
    ap.add_argument("--reader", default="parseq", help="reads file prefix: parseq, parseq_ft, own")
    a = ap.parse_args()
    {"train": train, "score": lambda: score(a.splits), "vote": lambda: vote(a.splits, a.reader)}[a.action]()
