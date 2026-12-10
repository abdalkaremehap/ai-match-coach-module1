"""Jersey step 0: cut every player / goalkeeper out of the frames, using SoccerNet's ground-truth tracks.

    python -m src.jersey.make_crops --splits valid test --frame-stride 3
    python -m src.jersey.make_crops --splits train --frame-stride 3

Output:
    data/jersey/crops/<split>/<SEQ>/<track>_<frame>.jpg   whole player box + 10% margin, original pixels
    data/jersey/<split>_crops.csv     one row per crop: seq, frame, track, role, team, jersey, box, size
    data/jersey/<split>_tracks.csv    one row per track: seq, track, role, team, jersey, n_crops, median height

Labels: SoccerNet gives the jersey number per TRACK, so every crop of a track carries the number,
also in frames where it cannot be seen (player facing the camera, blurred). Step 3 sorts out which
crops are readable. jersey = -1 means the annotators could not tell the number for that track.
Same match split as the detector: train crops for training, valid/test crops only for evaluation.
"""
import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "jersey"
ROLES = ("player", "goalkeeper")  # referees have no number
MARGIN = 0.10

CROP_COLS = ["crop", "seq", "frame", "track", "role", "team", "jersey", "x1", "y1", "x2", "y2", "w", "h"]


def crop_sequence(seq: Path, split: str, stride: int) -> list[dict]:
    d = json.loads((seq / "Labels-GameState.json").read_text(encoding="utf-8"))
    images = {im["image_id"]: im for im in d["images"]}
    by_image = defaultdict(list)
    for a in d["annotations"]:
        at = a.get("attributes") or {}
        if a.get("supercategory") == "object" and at.get("role") in ROLES and a.get("bbox_image"):
            by_image[a["image_id"]].append(a)

    out_dir = OUT / "crops" / split / seq.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, image_id in enumerate(sorted(by_image, key=lambda i: images[i]["file_name"])):
        frame = int(Path(images[image_id]["file_name"]).stem)
        path = seq / "img1" / images[image_id]["file_name"]
        if (frame - 1) % stride or not path.exists():
            continue
        im = cv2.imread(str(path))
        H, W = im.shape[:2]
        for a in by_image[image_id]:
            b, at = a["bbox_image"], a["attributes"]
            x1, y1, w, h = b["x"], b["y"], b["w"], b["h"]
            mx, my = w * MARGIN, h * MARGIN
            cx1, cy1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
            cx2, cy2 = min(W, int(np.ceil(x1 + w + mx))), min(H, int(np.ceil(y1 + h + my)))
            if cx2 - cx1 < 4 or cy2 - cy1 < 8:
                continue
            name = f"{a['track_id']}_{frame:06d}.jpg"
            cv2.imwrite(str(out_dir / name), im[cy1:cy2, cx1:cx2], [cv2.IMWRITE_JPEG_QUALITY, 95])
            jersey = at.get("jersey")
            rows.append({"crop": f"crops/{split}/{seq.name}/{name}", "seq": seq.name, "frame": frame,
                         "track": a["track_id"], "role": at["role"], "team": at.get("team") or "",
                         "jersey": int(jersey) if jersey not in (None, "") else -1,
                         "x1": x1, "y1": y1, "x2": x1 + w, "y2": y1 + h, "w": w, "h": h})
    return rows


def summarise(split: str, rows: list[dict]) -> None:
    tracks = defaultdict(list)
    for r in rows:
        tracks[(r["seq"], r["track"])].append(r)
    with open(OUT / f"{split}_tracks.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seq", "track", "role", "team", "jersey", "n_crops", "median_h"])
        mixed = 0
        for (seq, tr), rs in sorted(tracks.items()):
            nums = {r["jersey"] for r in rs}
            mixed += len(nums) > 1
            wr.writerow([seq, tr, rs[0]["role"], rs[0]["team"], rs[0]["jersey"], len(rs),
                         int(np.median([r["h"] for r in rs]))])
    hs = np.array([r["h"] for r in rows])
    with_num = sum(rs[0]["jersey"] >= 0 for rs in tracks.values())
    print(f"\n{split}: {len(rows)} crops, {len(tracks)} tracks, {with_num} tracks with a number "
          f"({with_num / max(1, len(tracks)):.0%}), {mixed} tracks with more than one number")
    print(f"  player box height (px): median {np.median(hs):.0f}; "
          + ", ".join(f"<{t}: {np.mean(hs < t):.0%}" for t in (60, 80, 100, 150)))
    print(f"  (the number is roughly 1/5 of the box height -> median number height ~{np.median(hs) / 5:.0f} px)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["valid", "test"])
    ap.add_argument("--frame-stride", type=int, default=3, help="use frames 1, 1+N, 1+2N ... (only those on disk)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        seqs = sorted((RAW / split).glob("SNGS-*"))
        with ThreadPoolExecutor(6) as pool:
            parts = list(pool.map(lambda s: crop_sequence(s, split, a.frame_stride), seqs))
        rows = [r for p in parts for r in p]
        with open(OUT / f"{split}_crops.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=CROP_COLS)
            wr.writeheader()
            wr.writerows(rows)
        summarise(split, rows)


if __name__ == "__main__":
    main()
