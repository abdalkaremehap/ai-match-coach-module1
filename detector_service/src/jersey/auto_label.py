"""Jersey step 3: label crops as READABLE / NOT READABLE automatically, from PARSeq's readings + the track label.

    python -m src.jersey.auto_label --splits train valid      # needs data/jersey/parseq_<split>.csv (step 2)

SoccerNet gives the number per track, not per frame, so we do not know in which crops it is visible.
Rules (per crop; "read" = PARSeq's text, "conf" = its confidence):

  READABLE (1)       read == the track's number and conf >= POS_CONF
                     -> the full number is visible and a generic reader already gets it
  NOT READABLE (0)   a) the track has no number (-1) and nothing is read confidently (conf < NEG_UNK_CONF)
                     b) a confident read that is a DIFFERENT number (stripes/arms read as "1", or only one
                        digit of a two-digit number visible) -> exactly the crops the filter must reject
                     c) a numbered track, but nothing digit-like is read at all, crop small (h < SMALL_H)
  left out           everything else (uncertain: e.g. low-confidence reads of the right number, or big crops
                     where PARSeq reads nothing; they might be readable)

Known bias: READABLE means "readable by PARSeq". Numbers PARSeq misses (unusual fonts) can end up NOT
READABLE or left out. Check with the sample sheets (outputs/jersey_legibility_<split>.jpg) and report it.

Output: data/jersey/legibility_<split>.csv  (crop, label, rule, jersey, read, conf, h)
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.jersey.parseq_baseline import as_number
from src.jersey.torso import JERSEY, ROOT, torso

POS_CONF = 0.8
NEG_UNK_CONF = 0.5
NEG_WRONG_CONF = 0.9
SMALL_H = 80


def label(gt: int, text: str, conf: float, h: float) -> tuple[int | None, str]:
    n = as_number(text)
    if gt >= 0 and n == gt and conf >= POS_CONF:
        return 1, "pos: reads the track number"
    if gt < 0 and (n is None or conf < NEG_UNK_CONF):
        return 0, "neg a: track without number"
    if n is not None and n != gt and conf >= NEG_WRONG_CONF:
        return 0, "neg b: confident wrong number"
    if gt >= 0 and n is None and not any(ch.isdigit() for ch in text) and h < SMALL_H:
        return 0, "neg c: small, nothing read"
    return None, "left out"


def run(split: str) -> Path:
    crops = list(csv.DictReader(open(JERSEY / f"{split}_crops.csv")))
    reads = list(csv.DictReader(open(JERSEY / f"parseq_{split}.csv")))
    assert len(crops) == len(reads), "parseq csv must be in the same order as the crops csv"
    out = JERSEY / f"legibility_{split}.csv"
    rules = Counter()
    kept = []
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["crop", "label", "rule", "jersey", "read", "conf", "h"] + ["x1", "y1", "w", "h_box"])
        for c, r in zip(crops, reads):
            assert c["track"] == r["track"] and c["frame"] == r["frame"]
            lab, rule = label(int(c["jersey"]), r["text"], float(r["conf"]), float(c["h"]))
            rules[rule] += 1
            if lab is not None:
                wr.writerow([c["crop"], lab, rule, c["jersey"], r["text"], r["conf"], c["h"],
                             c["x1"], c["y1"], c["w"], c["h"]])
                kept.append((c, lab, r["text"]))
    print(f"\n{split}: {len(crops)} crops")
    for k, v in sorted(rules.items()):
        print(f"  {k:34s} {v:7d}  ({v / len(crops):.0%})")
    pos = sum(l for _, l, _ in kept)
    print(f"  -> {pos} readable, {len(kept) - pos} not readable, {len(crops) - len(kept)} left out")
    sheet(split, kept)
    return out


def sheet(split: str, kept: list, n: int = 40, seed: int = 0) -> None:
    """Random torso crops of each label, to check the automatic labels by eye."""
    random.seed(seed)
    rows = []
    for lab in (1, 0):
        pick = random.sample([k for k in kept if k[1] == lab], n)
        cells = []
        for c, _, text in pick:
            t = cv2.resize(torso(c), (64, 64), interpolation=cv2.INTER_NEAREST)
            cv2.putText(t, f"{c['jersey']}/{text[:3]}", (1, 62), 0, 0.35, (0, 255, 255), 1)
            cells.append(t)
        grid = np.vstack([np.hstack(cells[i:i + 20]) for i in range(0, n, 20)])
        head = np.zeros((24, grid.shape[1], 3), np.uint8)
        cv2.putText(head, "READABLE (label/read)" if lab else "NOT READABLE (label/read)", (4, 17), 0, 0.55,
                    (255, 255, 255), 1)
        rows += [head, grid]
    p = ROOT / "outputs" / f"jersey_legibility_{split}.jpg"
    cv2.imwrite(str(p), np.vstack(rows))
    print(f"  sample sheet: {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "valid"])
    for s in ap.parse_args().splits:
        run(s)
