"""Read frames from a video file or a folder of images, numbered from 1 (the agreed convention).

A folder is read in sorted file-name order (SoccerNet: img1/000001.jpg = frame 1).
"""
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def video_info(source: str) -> dict:
    p = Path(source)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        h, w = cv2.imread(str(files[0])).shape[:2]
        return {"width": w, "height": h, "fps": 25, "n_frames": len(files)}   # SoccerNet clips are 25 fps
    cap = cv2.VideoCapture(str(p))
    info = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(cap.get(cv2.CAP_PROP_FPS) or 25, 3), "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return info


def read_frames(source: str, wanted=None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame number from 1, BGR image). wanted: optional set of frame numbers to decode (others skipped)."""
    p = Path(source)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        for i, f in enumerate(files, start=1):
            if wanted is None or i in wanted:
                yield i, cv2.imread(str(f))
        return
    if not p.exists():
        raise FileNotFoundError(source)
    cap = cv2.VideoCapture(str(p))
    i = 0
    while True:
        if wanted is not None and i + 1 not in wanted:
            if not cap.grab():          # skip without decoding
                break
            i += 1
            continue
        ok, im = cap.read()
        if not ok:
            break
        i += 1
        yield i, im
    cap.release()
