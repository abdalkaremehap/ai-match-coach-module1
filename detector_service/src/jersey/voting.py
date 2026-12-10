"""Jersey step 6: better track voting (rules on top of the fine-tuned PARSeq reads from step 5a).

    python -m src.jersey.voting                       # reader parseq_ft, thresholds chosen on valid, report test
    python -m src.jersey.voting --reader parseq       # same rules on another reads file

Remaining errors after step 5a are mostly (a) another player's number read in a crowded crop and
(b) weak tracks decided on 1-2 reads. Two rules:

1. Occlusion filter (per crop): if another player's box covers more than OCC of this player's torso
   in that frame, the read is ignored (the digits may belong to the other player).
2. Unique numbers (per sequence): two tracks of the same team that are on screen at the same time cannot
   carry the same number. Tracks are assigned greedily, strongest evidence first; a track that loses its
   best number falls back to its next candidate (if strong enough) or to -1.
   The team here is the ground-truth team (left/right); in the full pipeline it comes from team clustering.

All thresholds are chosen on valid only; test is reported once with the chosen setting.
"""
import argparse
import csv
from collections import defaultdict

from src.jersey.parseq_baseline import as_number, report
from src.jersey.torso import BOTTOM, JERSEY, SIDE, TOP

C_GRID = (0.5, 0.7, 0.9)
S_GRID = (0.5, 1, 2, 3)
OCC_GRID = (1.01, 0.5, 0.3, 0.2, 0.1)   # 1.01 = filter off


def _torso_full(r):
    x1, y1, w, h = float(r["x1"]), float(r["y1"]), float(r["w"]), float(r["h"])
    return x1 + SIDE * w, y1 + TOP * h, x1 + (1 - SIDE) * w, y1 + BOTTOM * h


def _covered(t, b):
    """fraction of torso box t covered by player box b"""
    iw = max(0.0, min(t[2], b[2]) - max(t[0], b[0]))
    ih = max(0.0, min(t[3], b[3]) - max(t[1], b[1]))
    return iw * ih / max(1e-6, (t[2] - t[0]) * (t[3] - t[1]))


def load(split: str, reader: str = "parseq_ft") -> dict:
    """track key (seq, track) -> {gt, team, frames, reads: [(number or None, conf, occlusion)]}"""
    crops = list(csv.DictReader(open(JERSEY / f"{split}_crops.csv")))
    reads = list(csv.DictReader(open(JERSEY / f"{reader}_{split}.csv")))
    assert len(crops) == len(reads)
    by_frame = defaultdict(list)
    for c in crops:
        by_frame[(c["seq"], c["frame"])].append(c)
    tracks = {}
    for c, r in zip(crops, reads):
        assert c["track"] == r["track"] and c["frame"] == r["frame"]
        t = _torso_full(c)
        occ = max((_covered(t, (float(o["x1"]), float(o["y1"]), float(o["x2"]), float(o["y2"])))
                   for o in by_frame[(c["seq"], c["frame"])] if o["track"] != c["track"]), default=0.0)
        k = (c["seq"], c["track"])
        d = tracks.setdefault(k, {"gt": int(c["jersey"]), "team": c["team"], "frames": set(), "reads": []})
        d["frames"].add(int(c["frame"]))
        d["reads"].append((as_number(r["text"]), float(r["conf"]), occ))
    return tracks


def candidates(reads, c_min, occ_max):
    score = defaultdict(float)
    for n, c, o in reads:
        if n is not None and c >= c_min and o < occ_max:
            score[n] += c
    return score


def predict(tracks: dict, c_min: float, s_min: float, occ_max: float, unique: bool) -> dict:
    cand = {k: candidates(d["reads"], c_min, occ_max) for k, d in tracks.items()}
    if not unique:
        out = {}
        for k, sc in cand.items():
            best = max(sc, key=sc.get) if sc else None
            out[k] = best if best is not None and sc[best] >= s_min else -1
        return out
    # greedy: strongest (track, number) evidence first
    pairs = sorted(((s, k, n) for k, sc in cand.items() for n, s in sc.items() if s >= s_min), reverse=True)
    out = {k: -1 for k in tracks}
    taken = defaultdict(list)   # (seq, team, number) -> frame sets of tracks that got it
    for s, k, n in pairs:
        if out[k] != -1:
            continue
        d = tracks[k]
        key = (k[0], d["team"], n)
        if any(d["frames"] & f for f in taken[key]):
            continue   # a teammate on screen at the same time already has this number
        out[k] = n
        taken[key].append(d["frames"])
    return out


def evaluate(tracks: dict, pred: dict) -> dict:
    res = defaultdict(int)
    for k, d in tracks.items():
        gt, p = d["gt"], pred[k]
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="parseq_ft")
    a = ap.parse_args()
    val, test = load("valid", a.reader), load("test", a.reader)

    variants = {
        "step 5a voting (no rules)": dict(occ=(1.01,), unique=False),
        "+ occlusion filter": dict(occ=OCC_GRID, unique=False),
        "+ unique numbers": dict(occ=(1.01,), unique=True),
        "+ both": dict(occ=OCC_GRID, unique=True),
    }
    for name, v in variants.items():
        grid = [(c, s, o) for c in C_GRID for s in S_GRID for o in v["occ"]]
        c, s, o = max(grid, key=lambda th: (evaluate(val, predict(val, *th, v["unique"]))["ok"], th[2]))
        print(f"\n== {name}: chosen on valid: conf >= {c}, track score >= {s}, "
              f"occlusion < {'off' if o > 1 else o}")
        report("valid", evaluate(val, predict(val, c, s, o, v["unique"])))
        report("test ", evaluate(test, predict(test, c, s, o, v["unique"])))


if __name__ == "__main__":
    main()
