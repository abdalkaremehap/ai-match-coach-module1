"""Detector for the pipeline: video (or frame folder) -> detections for every frame (input of the tracker).

    python -m src.infer.detect --source clip.mp4 --out io/detections.json
    python -m src.infer.detect --source data/raw/test/SNGS-116/img1 --out io/detections.json --mot io/det.txt

Model: run 5 (YOLO26s fine-tuned, models/ft_run3_s3_blur.pt), 1536 px, classes
0 player, 1 goalkeeper, 2 referee, 3 ball. Low-confidence boxes (>= 0.1) are kept on purpose: the tracker's
second matching pass uses them. Formats: docs/INTERFACES.md
    JSON: bbox = [x1, y1, x2, y2] in original pixels, frames numbered from 1
    MOT:  frame,-1,x,y,w,h,conf,cls,-1,-1
"""
import argparse
import json
import time
from pathlib import Path

from src.infer.frames import read_frames, video_info

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models" / "ft_run3_s3_blur.pt"
CLASSES = {"0": "player", "1": "goalkeeper", "2": "referee", "3": "ball"}


def detect(source: str, weights=WEIGHTS, imgsz: int = 1536, conf: float = 0.1, batch: int = 4,
           half: bool = True) -> dict:
    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights))
    half = half and torch.cuda.is_available()
    info = video_info(source)
    p = Path(source)
    out = {"video": p.stem if p.is_file() else (p.parent.name if p.name == "img1" else p.name),
           "width": info["width"], "height": info["height"], "fps": info["fps"],
           "classes": CLASSES, "frames": []}
    t0, buf = time.time(), []

    def flush():
        res = model.predict([im for _, im in buf], imgsz=imgsz, conf=conf, half=half, verbose=False)
        for (n, _), r in zip(buf, res):
            b = r.boxes
            out["frames"].append({"frame": n, "detections": [
                {"bbox": [round(float(v), 1) for v in xyxy], "conf": round(float(c), 3), "cls": int(k)}
                for xyxy, c, k in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())]})
        buf.clear()

    for n, im in read_frames(source):
        buf.append((n, im))
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    dt = time.time() - t0
    print(f"{len(out['frames'])} frames in {dt:.1f}s ({len(out['frames']) / max(dt, 1e-6):.1f} fps incl. reading)")
    return out


def write_mot(d: dict, path: Path) -> None:
    with open(path, "w") as f:
        for fr in d["frames"]:
            for o in fr["detections"]:
                x1, y1, x2, y2 = o["bbox"]
                f.write(f"{fr['frame']},-1,{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{o['conf']:.3f},{o['cls']},-1,-1\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file or folder of frames")
    ap.add_argument("--out", default="io/detections.json")
    ap.add_argument("--mot", help="also write MOT det.txt here")
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--imgsz", type=int, default=1536)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    d = detect(a.source, a.weights, a.imgsz, a.conf, a.batch)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(d), encoding="utf-8")
    print(f"-> {a.out}")
    if a.mot:
        write_mot(d, Path(a.mot))
        print(f"-> {a.mot}")


if __name__ == "__main__":
    main()
