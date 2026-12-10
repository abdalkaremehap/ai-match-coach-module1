"""Jersey step 5a: fine-tune PARSeq on football torso crops.

    python -m src.jersey.finetune_parseq                 # train (laptop GPU, ~10 min), then read valid/test and vote

Training data: train crops of numbered tracks that the readability classifier (step 4) scores >= 0.9
(~32k crops, ~6x more than the crops pretrained PARSeq could already read), label = the track's number.
Numbers are sampled with weight 1/sqrt(count), so "10" (25% of the data) does not dominate.
Validation (to pick the epoch): the same kind of crops from valid; final judgement is the track vote.
Output: models/jersey_parseq_ft.pt, data/jersey/parseq_ft_<split>.csv, then the voting report.
"""
import csv
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from src.jersey.legibility import augment, vote
from src.jersey.parseq_baseline import H, W, load_parseq, read_split
from src.jersey.torso import JERSEY, ROOT, torso

WEIGHTS = ROOT / "models" / "jersey_parseq_ft.pt"
LEGIB_MIN = 0.9
EPOCHS, PER_EPOCH, BATCH, LR = 6, 16000, 48, 1e-4
POOL = ThreadPoolExecutor(8)


def readable_rows(split: str) -> list[dict]:
    crops = csv.DictReader(open(JERSEY / f"{split}_crops.csv"))
    leg = csv.DictReader(open(JERSEY / f"legib_{split}.csv"))
    return [c for c, l in zip(crops, leg) if int(c["jersey"]) >= 0 and float(l["legib"]) >= LEGIB_MIN]


def batch_tensor(rows: list[dict], device) -> torch.Tensor:
    def one(r):
        return cv2.cvtColor(cv2.resize(torso(r), (W, H), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(np.stack(list(POOL.map(one, rows)))).to(device).permute(0, 3, 1, 2).float() / 255.0
    return (x - 0.5) / 0.5


@torch.inference_mode()
def crop_accuracy(model, rows, device) -> float:
    model.eval()
    ok = 0
    for i in range(0, len(rows), 256):
        part = rows[i:i + 256]
        texts, _ = model.tokenizer.decode(model(batch_tensor(part, device)).softmax(-1))
        ok += sum(t == r["jersey"] for t, r in zip(texts, part))
    return ok / len(rows)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(0)
    torch.manual_seed(0)
    train = readable_rows("train")
    val = random.sample(readable_rows("valid"), 3000)
    count = Counter(r["jersey"] for r in train)
    weights = torch.tensor([count[r["jersey"]] ** -0.5 for r in train])
    print(f"train {len(train)} readable crops, {len(count)} numbers; valid check set {len(val)} crops")

    model = load_parseq(device)
    print(f"pretrained PARSeq, valid crop accuracy: {crop_accuracy(model, val, device):.1%}")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * (PER_EPOCH // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best = -1.0
    for ep in range(EPOCHS):
        model.train()
        idx = torch.multinomial(weights, PER_EPOCH, replacement=True).tolist()
        total = 0.0
        for i in range(0, PER_EPOCH - BATCH + 1, BATCH):
            part = [train[j] for j in idx[i:i + BATCH]]
            x = augment(batch_tensor(part, device))
            with torch.autocast("cuda", enabled=device == "cuda"):
                loss = model.training_step((x, [r["jersey"] for r in part]), 0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 20)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        acc = crop_accuracy(model, val, device)
        print(f"epoch {ep + 1}/{EPOCHS}  loss {total / (PER_EPOCH // BATCH):.3f}  valid crop accuracy {acc:.1%}",
              flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), WEIGHTS)
    print(f"best valid crop accuracy {best:.1%} -> {WEIGHTS}")

    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    for s in ("valid", "test"):
        read_split(s, model=model, name="parseq_ft")
    vote(["valid", "test"], reader="parseq_ft")


if __name__ == "__main__":
    main()
