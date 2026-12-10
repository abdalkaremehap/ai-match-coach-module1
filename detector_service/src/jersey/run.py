"""Jersey numbers for the pipeline (step 8): frames + tracker tracks (+ team per track) -> jersey per track.

    python -m src.jersey.run --source clip.mp4 --tracks io/tracks.json --teams io/teams.json --out io/jerseys.json

Per track: every STRIDE-th frame, the torso band of each player/goalkeeper box is read by the fine-tuned
PARSeq (step 5a); reads where another box covers >= OCC_MAX of the torso are ignored; confident reads vote;
teammates on screen at the same time cannot share a number (step 6). Without --teams the uniqueness rule
is off. Thresholds are the ones chosen on valid in step 6 (outputs/jersey_voting.txt).
Formats: docs/INTERFACES.md. Output per track: jersey (-1 = never readable), conf (share of the vote), n_reads.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.infer.frames import read_frames
from src.jersey.parseq_baseline import as_number, load_parseq, to_tensor
from src.jersey.torso import BOTTOM, ROOT, SIDE, TOP
from src.jersey.voting import _covered, candidates, predict

WEIGHTS = ROOT / "models" / "jersey_parseq_ft.pt"
STRIDE = 3                                  # same as the crops the thresholds were tuned on
C_MIN, S_MIN, OCC_MAX = 0.9, 1.0, 0.5       # chosen on valid in step 6
READ_CLS = (0, 1)                           # players and goalkeepers carry numbers
MIN_H = 24                                  # skip tiny boxes (torso would be a few pixels)


def torso_xyxy(b, W, H):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return (max(0, int(x1 + SIDE * w)), max(0, int(y1 + TOP * h)),
            min(W, int(np.ceil(x2 - SIDE * w))), min(H, int(np.ceil(y1 + BOTTOM * h))))


@torch.inference_mode()
def run(source: str, tracks_json: dict, teams_json: dict | None, weights=WEIGHTS, batch: int = 256) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_parseq(device, pretrained=False)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))

    by_frame = {f["frame"]: f["objects"] for f in tracks_json["frames"]}
    wanted = {n for n in by_frame if (n - 1) % STRIDE == 0}
    teams = (teams_json or {}).get("teams", {})
    video = tracks_json.get("video", "clip")
    tracks = {}
    pending = []   # (track key, occlusion, torso tensor)

    def flush():
        x = torch.stack([t for _, _, t in pending]).to(device)
        texts, confs = model.tokenizer.decode(model(x).softmax(-1))
        for (k, occ, _), t, c in zip(pending, texts, confs):
            tracks[k]["reads"].append((as_number(t), float(c.prod()), occ))
        pending.clear()

    for n, im in read_frames(source, wanted):
        H, W = im.shape[:2]
        objs = by_frame[n]
        for o in objs:
            if o["cls"] not in READ_CLS or o["bbox"][3] - o["bbox"][1] < MIN_H:
                continue
            tid = str(o["track_id"])
            x1, y1, x2, y2 = torso_xyxy(o["bbox"], W, H)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            t_full = (x1, y1, x2, y2)
            occ = max((_covered(t_full, p["bbox"]) for p in objs if p is not o and p["cls"] != 3), default=0.0)
            team = teams.get(tid, {}).get("team", -1)
            k = (video, tid)
            d = tracks.setdefault(k, {"gt": -1, "team": team if team in (0, 1) else f"none-{tid}",
                                      "frames": set(), "reads": []})
            d["frames"].add(n)
            pending.append((k, occ, to_tensor(im[y1:y2, x1:x2])))
            if len(pending) >= batch:
                flush()
    if pending:
        flush()

    pred = predict(tracks, C_MIN, S_MIN, OCC_MAX, unique=bool(teams))
    out = {}
    for k, d in tracks.items():
        sc = candidates(d["reads"], C_MIN, OCC_MAX)
        j = pred[k]
        n_reads = sum(1 for r in d["reads"] if r[0] == j and r[1] >= C_MIN and r[2] < OCC_MAX) if j != -1 else 0
        out[k[1]] = {"jersey": j, "conf": round(sc[j] / sum(sc.values()), 3) if j != -1 else 0.0,
                     "n_reads": n_reads}
    # tracks that were never read (too small / no number class) still get an entry for players and goalkeepers
    for f in tracks_json["frames"]:
        for o in f["objects"]:
            if o["cls"] in READ_CLS:
                out.setdefault(str(o["track_id"]), {"jersey": -1, "conf": 0.0, "n_reads": 0})
    return {"video": video, "jerseys": dict(sorted(out.items(), key=lambda kv: int(kv[0])))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file or folder of frames (same numbering as tracks)")
    ap.add_argument("--tracks", default="io/tracks.json")
    ap.add_argument("--teams", default="io/teams.json", help="optional; missing file -> no uniqueness rule")
    ap.add_argument("--out", default="io/jerseys.json")
    ap.add_argument("--weights", default=str(WEIGHTS))
    a = ap.parse_args()
    tracks = json.loads(Path(a.tracks).read_text(encoding="utf-8"))
    teams = json.loads(Path(a.teams).read_text(encoding="utf-8")) if a.teams and Path(a.teams).exists() else None
    if teams is None:
        print("no teams file: uniqueness rule off")
    res = run(a.source, tracks, teams, a.weights)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    known = sum(v["jersey"] != -1 for v in res["jerseys"].values())
    print(f"{len(res['jerseys'])} tracks, {known} with a number -> {a.out}")


if __name__ == "__main__":
    main()
