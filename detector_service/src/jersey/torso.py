"""Jersey step 1: cut the shirt (torso) area out of a player crop made by make_crops.py.

The number on the back sits between the shoulders and the waist. From the player box alone
(no pose model) we take a fixed band of the box:
    height: TOP .. BOTTOM of the box height (from the top of the head)
    width:  SIDE .. 1-SIDE of the box width
This removes the head (hair/face texture), the legs, and most of the grass and neighbouring
players, which also carry digits (e.g. another player's number visible behind).

    python -m src.jersey.torso --split test            # writes outputs/jersey_torso_samples.jpg
"""
import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
JERSEY = ROOT / "data" / "jersey"
MARGIN = 0.10  # must match make_crops.MARGIN
TOP, BOTTOM, SIDE = 0.12, 0.55, 0.12


def torso_box(row: dict, crop_w: int, crop_h: int) -> tuple[int, int, int, int]:
    """Torso rectangle in the coordinates of the saved crop (which has a 10% margin around the box)."""
    x1, y1, w, h = float(row["x1"]), float(row["y1"]), float(row["w"]), float(row["h"])
    ox = x1 - max(0, int(x1 - w * MARGIN))  # where the player box starts inside the crop
    oy = y1 - max(0, int(y1 - h * MARGIN))
    tx1, tx2 = ox + SIDE * w, ox + (1 - SIDE) * w
    ty1, ty2 = oy + TOP * h, oy + BOTTOM * h
    return (int(max(0, tx1)), int(max(0, ty1)), int(min(crop_w, np.ceil(tx2))), int(min(crop_h, np.ceil(ty2))))


def torso(row: dict, crop: np.ndarray | None = None) -> np.ndarray:
    if crop is None:
        crop = cv2.imread(str(JERSEY / row["crop"]))
    x1, y1, x2, y2 = torso_box(row, crop.shape[1], crop.shape[0])
    return crop[y1:y2, x1:x2]


def preview(split: str, n_tracks: int = 6, per_track: int = 10, seed: int = 1) -> Path:
    """Same tracks as outputs/jersey_samples.jpg: whole crop with the torso box drawn, and the torso alone."""
    rows = [r for r in csv.DictReader(open(JERSEY / f"{split}_crops.csv")) if int(r["jersey"]) >= 0]
    tracks = {}
    for r in rows:
        tracks.setdefault((r["seq"], r["track"]), []).append(r)
    random.seed(seed)
    lines = []
    for k in random.sample(sorted(tracks), n_tracks):
        rs = tracks[k]
        cells = []
        for r in (rs[int(i * len(rs) / per_track)] for i in range(per_track)):
            im = cv2.imread(str(JERSEY / r["crop"]))
            x1, y1, x2, y2 = torso_box(r, im.shape[1], im.shape[0])
            t = im[y1:y2, x1:x2].copy()
            cv2.rectangle(im, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 255), 1)
            cells.append(np.vstack([cv2.resize(im, (64, 128), interpolation=cv2.INTER_NEAREST),
                                    cv2.resize(t, (64, 64), interpolation=cv2.INTER_NEAREST)]))
        lab = np.zeros((192, 150, 3), np.uint8)
        cv2.putText(lab, f"#{rs[0]['jersey']} {k[0][-3:]}", (5, 100), 0, 0.6, (255, 255, 255), 2)
        lines.append(np.hstack([lab] + cells))
    out = ROOT / "outputs" / "jersey_torso_samples.jpg"
    cv2.imwrite(str(out), np.vstack(lines))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    print("Wrote", preview(ap.parse_args().split))
