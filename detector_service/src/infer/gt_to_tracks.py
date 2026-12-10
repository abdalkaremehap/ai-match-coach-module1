"""Stand-in for the tracker and team-clustering teammates: write tracks.json and teams.json from SoccerNet
ground truth, in the agreed formats (docs/INTERFACES.md). Used to test the jersey container before the
real tracker / clustering outputs exist, and as a reference example of the formats for the teammates.

    python -m src.infer.gt_to_tracks --seq data/raw/test/SNGS-116 --out io
    -> io/tracks.json, io/teams.json, io/jerseys_gt.json (true numbers, to check jerseys.json against)
"""
import argparse
import json
from collections import Counter
from pathlib import Path

CLS = {"player": 0, "goalkeeper": 1, "referee": 2, "ball": 3}


def convert(seq: Path) -> tuple[dict, dict, dict]:
    d = json.loads((seq / "Labels-GameState.json").read_text(encoding="utf-8"))
    frame_of = {im["image_id"]: int(Path(im["file_name"]).stem) for im in d["images"]}
    frames, team_votes, jersey = {}, {}, {}
    for a in d["annotations"]:
        at = a.get("attributes") or {}
        if a.get("supercategory") != "object" or at.get("role") not in CLS or not a.get("bbox_image"):
            continue
        b, tid = a["bbox_image"], a["track_id"]
        frames.setdefault(frame_of[a["image_id"]], []).append(
            {"track_id": tid, "bbox": [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]], "conf": 1.0,
             "cls": CLS[at["role"]]})
        if at["role"] in ("player", "goalkeeper"):
            team_votes.setdefault(tid, Counter())[at.get("team")] += 1
            j = at.get("jersey")
            jersey[str(tid)] = int(j) if j not in (None, "") else -1
        else:
            team_votes.setdefault(tid, Counter())[None] += 1
    im = d["images"][0]
    tracks = {"video": seq.name, "width": im["width"], "height": im["height"], "fps": 25,
              "frames": [{"frame": f, "objects": frames[f]} for f in sorted(frames)]}
    side = {"left": 0, "right": 1}
    teams = {"video": seq.name, "teams": {str(t): {"team": side.get(v.most_common(1)[0][0], -1), "conf": 1.0}
                                          for t, v in team_votes.items()}}
    gt = {"video": seq.name, "jerseys": {t: {"jersey": j} for t, j in jersey.items()}}
    return tracks, teams, gt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="SoccerNet sequence folder (with Labels-GameState.json)")
    ap.add_argument("--out", default="io")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in zip(("tracks", "teams", "jerseys_gt"), convert(Path(a.seq))):
        (out / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8")
        print(f"-> {out / name}.json")


if __name__ == "__main__":
    main()
