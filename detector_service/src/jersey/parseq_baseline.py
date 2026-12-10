"""Jersey step 2: baseline with a pretrained text reader (PARSeq, no training) + voting per track.

Needs (once):  pip install timm pytorch_lightning
The model code and weights come from github.com/baudm/parseq via torch.hub (downloaded on first use).

    python -m src.jersey.parseq_baseline --splits valid test      # read every torso crop, cache to csv
    python -m src.jersey.parseq_baseline --splits valid test --vote-only   # only redo the voting

Per crop:  torso (step 1) -> PARSeq -> text + confidence (product of the character probabilities).
           Kept as a number only if the text is 1-2 digits, 1..99.
Per track: each crop with confidence >= C adds its confidence to that number's score.
           Answer = number with the highest score if that score >= S, else -1 ("unknown").
C and S are chosen on valid, then applied unchanged to test (no tuning on test).

Scores (same idea as the SoccerNet jersey challenge, where -1 is a valid answer):
    accuracy  = tracks where answer == label (label -1 included)
    on tracks with a number: correct / wrong number / said unknown
    on tracks without a number (-1): how often it correctly says unknown
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from src.jersey.torso import JERSEY, torso

H, W = 32, 128  # PARSeq input size


def load_parseq(device, pretrained: bool = True):
    """pretrained=False: only the network (to load our fine-tuned weights). Uses the cached hub code when it is
    there (e.g. baked into the Docker image), so no internet is needed at run time."""
    local = Path(torch.hub.get_dir()) / "baudm_parseq_main"
    if local.exists():
        model = torch.hub.load(str(local), "parseq", source="local", pretrained=pretrained)
    else:
        model = torch.hub.load("baudm/parseq", "parseq", pretrained=pretrained, trust_repo=True)
    return model.eval().to(device)


def to_tensor(im: np.ndarray) -> torch.Tensor:
    im = cv2.cvtColor(cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
    return (t - 0.5) / 0.5  # same normalisation as PARSeq training


@torch.inference_mode()
def read_split(split: str, batch: int = 256, model=None, name: str = "parseq") -> Path:
    """Read every torso crop of a split; writes data/jersey/<name>_<split>.csv (name: which reader)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (model or load_parseq(device)).eval().to(device)
    rows = list(csv.DictReader(open(JERSEY / f"{split}_crops.csv")))
    out = JERSEY / f"{name}_{split}.csv"
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seq", "track", "frame", "jersey", "h", "text", "conf"])
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            x = torch.stack([to_tensor(torso(r)) for r in part]).to(device)
            probs = model(x).softmax(-1)
            texts, confs = model.tokenizer.decode(probs)
            for r, t, c in zip(part, texts, confs):
                wr.writerow([r["seq"], r["track"], r["frame"], r["jersey"], r["h"], t, f"{float(c.prod()):.4f}"])
            if i // batch % 20 == 0:
                print(f"{split}: {i + len(part)}/{len(rows)}", flush=True)
    return out


def as_number(text: str) -> int | None:
    return int(text) if text.isdigit() and 1 <= len(text) <= 2 and 1 <= int(text) <= 99 else None


def load_reads(split: str) -> dict:
    """track -> (true number, [(read number or None, confidence), ...])"""
    tracks = defaultdict(lambda: [None, []])
    for r in csv.DictReader(open(JERSEY / f"parseq_{split}.csv")):
        t = tracks[(r["seq"], r["track"])]
        t[0] = int(r["jersey"])
        t[1].append((as_number(r["text"]), float(r["conf"])))
    return tracks


def vote(reads: list, c_min: float, s_min: float) -> int:
    score = defaultdict(float)
    for n, c in reads:
        if n is not None and c >= c_min:
            score[n] += c
    if not score:
        return -1
    best = max(score, key=score.get)
    return best if score[best] >= s_min else -1


def evaluate(tracks: dict, c_min: float, s_min: float) -> dict:
    res = defaultdict(int)
    for gt, reads in tracks.values():
        p = vote(reads, c_min, s_min)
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


def report(name: str, r: dict) -> None:
    print(f"{name}: accuracy {r['ok'] / r['n']:.1%} of {r['n']} tracks | "
          f"tracks with a number ({r['num']}): correct {r['num_ok'] / max(1, r['num']):.1%}, "
          f"wrong {r['num_wrong'] / max(1, r['num']):.1%}, unknown {r['num_unknown'] / max(1, r['num']):.1%} | "
          f"tracks without ({r['unk']}): said unknown {r['unk_ok'] / max(1, r['unk']):.1%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["valid", "test"])
    ap.add_argument("--vote-only", action="store_true", help="reuse the cached PARSeq reads")
    a = ap.parse_args()
    if not a.vote_only:
        for s in a.splits:
            read_split(s)

    # choose the two thresholds on valid only
    val = load_reads("valid")
    grid = [(c, s) for c in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95) for s in (0.5, 1, 2, 3, 5)]
    c_min, s_min = max(grid, key=lambda cs: evaluate(val, *cs)["ok"])
    print(f"thresholds chosen on valid: crop confidence >= {c_min}, track score >= {s_min}")
    for s in a.splits:
        report(s, evaluate(load_reads(s), c_min, s_min))
    # reference: what you get by always answering "unknown"
    for s in a.splits:
        tr = load_reads(s)
        print(f"{s}: always 'unknown' would score {sum(gt == -1 for gt, _ in tr.values()) / len(tr):.1%}")


if __name__ == "__main__":
    main()
