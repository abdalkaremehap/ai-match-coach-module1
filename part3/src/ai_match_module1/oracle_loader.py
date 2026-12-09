"""Streaming Oracle Ground-Truth loader for SoccerNet-GSR (SN-GSR-2025) clips.

Strictly decodes frames on demand (zero full-clip RAM buffering) so local runs stay
safely inside the 4.2 GB WSL2 memory guardrail.
"""

from __future__ import annotations

import json
import queue
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal

import cv2
import numpy as np

from ai_match_module1.contracts import (
    SideLabel,
    TrackInput,
    soccernet_to_fifa,
)

_CAT_ID_TO_CLASS: dict[int, Literal["player", "goalkeeper", "referee", "ball"]] = {
    1: "player",
    2: "goalkeeper",
    3: "referee",
    4: "ball",
}


@dataclass(frozen=True)
class OraclePitchGT:
    """Ground-truth actor annotation for a single object on one frame."""

    track_id: int
    class_name: Literal["player", "goalkeeper", "referee", "ball"]
    side_label: SideLabel
    jersey_number: str | None
    bbox_xyxy: tuple[float, float, float, float]
    gt_x_sn: float | None = None
    gt_y_sn: float | None = None
    gt_x_fifa: float | None = None
    gt_y_fifa: float | None = None


@dataclass
class OracleFrame:
    """Single streamed frame + Oracle GT tracks + pitch/camera ground truth."""

    clip_name: str
    frame_idx: int
    image_id: str
    timestamp_ms: float
    image_path: Path
    frame_bgr: np.ndarray | None
    oracle_tracks: list[TrackInput] = field(default_factory=list)
    gt_annotations: list[OraclePitchGT] = field(default_factory=list)
    pitch_lines: dict[str, list[dict[str, float]]] = field(default_factory=dict)
    camera_params: dict[str, Any] | None = None


class SNGameStateClipReader:
    """Frame-by-frame streaming reader for a single SN-GSR-2025 clip directory.

    Expected clip layout:
        <clip_dir>/
            Labels-GameState.json
            img1/000001.jpg .. 000750.jpg
    """

    def __init__(self, clip_dir: str | Path) -> None:
        self.clip_dir = Path(clip_dir)
        self.labels_path = self.clip_dir / "Labels-GameState.json"
        if not self.labels_path.exists():
            raise FileNotFoundError(f"Missing Labels-GameState.json in {self.clip_dir}")

        with open(self.labels_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.info: dict[str, Any] = raw.get("info", {})
        self.clip_name: str = str(self.info.get("name", self.clip_dir.name))
        self.fps: float = float(self.info.get("frame_rate", 25.0))
        self.im_dir: Path = self.clip_dir / str(self.info.get("im_dir", "img1"))

        # Sort images deterministically by file_name (000001.jpg .. 000750.jpg)
        self.images: list[dict[str, Any]] = sorted(
            raw.get("images", []),
            key=lambda im: str(im.get("file_name", "")),
        )

        # Group annotations by image_id in O(N) once so streaming is O(1) per frame
        self._anns_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ann in raw.get("annotations", []):
            img_id = str(ann.get("image_id", ""))
            if img_id:
                self._anns_by_image[img_id].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    @staticmethod
    def _parse_side_label(raw_team: Any, class_name: str) -> SideLabel:
        if raw_team == "left":
            return "left"
        if raw_team == "right":
            return "right"
        if class_name == "referee":
            return "neutral"
        return "none"

    def get_frame(
        self,
        frame_idx: int,
        load_image: bool = True,
        expose_gt_side: bool = False,
    ) -> OracleFrame:
        """Load one frame and its Oracle GT annotations without caching images in RAM."""
        if frame_idx < 0 or frame_idx >= len(self.images):
            raise IndexError(f"frame_idx {frame_idx} out of range [0, {len(self.images)})")

        im_meta = self.images[frame_idx]
        image_id = str(im_meta["image_id"])
        image_path = self.im_dir / str(im_meta["file_name"])
        timestamp_ms = (frame_idx / self.fps) * 1000.0

        frame_bgr: np.ndarray | None = None
        if load_image:
            frame_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame_bgr is None:
                raise FileNotFoundError(f"Failed to decode image: {image_path}")

        oracle_tracks: list[TrackInput] = []
        gt_annotations: list[OraclePitchGT] = []
        pitch_lines: dict[str, list[dict[str, float]]] = {}
        camera_params: dict[str, Any] | None = None

        for ann in self._anns_by_image.get(image_id, []):
            cat_id = int(ann.get("category_id", -1))

            if cat_id == 5:
                lines = ann.get("lines")
                if isinstance(lines, dict):
                    pitch_lines = lines
                continue

            if cat_id == 6:
                camera_params = ann.get("parameters") or {
                    k: v
                    for k, v in ann.items()
                    if k not in ("id", "image_id", "supercategory", "category_id")
                }
                continue

            if cat_id not in _CAT_ID_TO_CLASS:
                continue  # Skip category_id=7 ('other')

            bbox_img = ann.get("bbox_image")
            track_id = ann.get("track_id")
            if not isinstance(bbox_img, dict) or track_id is None:
                continue

            tid = int(track_id)
            if tid < 1:
                continue

            x1 = float(bbox_img["x"])
            y1 = float(bbox_img["y"])
            x2 = x1 + float(bbox_img["w"])
            y2 = y1 + float(bbox_img["h"])
            bbox_xyxy = (x1, y1, x2, y2)

            class_name = _CAT_ID_TO_CLASS[cat_id]
            attrs = ann.get("attributes") or {}
            side_label = self._parse_side_label(attrs.get("team"), class_name)
            jersey = attrs.get("jersey")

            gt_x_sn: float | None = None
            gt_y_sn: float | None = None
            gt_x_fifa: float | None = None
            gt_y_fifa: float | None = None
            bbox_pitch = ann.get("bbox_pitch")
            if isinstance(bbox_pitch, dict):
                xm = bbox_pitch.get("x_bottom_middle")
                ym = bbox_pitch.get("y_bottom_middle")
                if xm is not None and ym is not None:
                    gt_x_sn = float(xm)
                    gt_y_sn = float(ym)
                    gt_x_fifa, gt_y_fifa = soccernet_to_fifa(gt_x_sn, gt_y_sn)

            gt_annotations.append(
                OraclePitchGT(
                    track_id=tid,
                    class_name=class_name,
                    side_label=side_label,
                    jersey_number=str(jersey) if jersey is not None else None,
                    bbox_xyxy=bbox_xyxy,
                    gt_x_sn=gt_x_sn,
                    gt_y_sn=gt_y_sn,
                    gt_x_fifa=gt_x_fifa,
                    gt_y_fifa=gt_y_fifa,
                )
            )

            oracle_tracks.append(
                TrackInput(
                    global_track_id=tid,
                    raw_track_id=tid,
                    class_name=class_name,
                    bbox_xyxy=bbox_xyxy,
                    confidence=1.0,
                    occlusion_healed=False,
                    reid_embedding_512=None,
                    side_label=side_label if expose_gt_side else None,
                )
            )

        return OracleFrame(
            clip_name=self.clip_name,
            frame_idx=frame_idx,
            image_id=image_id,
            timestamp_ms=timestamp_ms,
            image_path=image_path,
            frame_bgr=frame_bgr,
            oracle_tracks=oracle_tracks,
            gt_annotations=gt_annotations,
            pitch_lines=pitch_lines,
            camera_params=camera_params,
        )

    def iter_frames(
        self,
        start_idx: int = 0,
        max_frames: int | None = None,
        load_images: bool = True,
        expose_gt_side: bool = False,
    ) -> Iterator[OracleFrame]:
        """Stream frames sequentially from start_idx without buffering the full clip."""
        end_idx = len(self.images)
        if max_frames is not None:
            end_idx = min(end_idx, start_idx + max_frames)
        for idx in range(start_idx, end_idx):
            yield self.get_frame(
                idx,
                load_image=load_images,
                expose_gt_side=expose_gt_side,
            )

    def iter_frames_async(
        self,
        start_idx: int = 0,
        max_frames: int | None = None,
        load_images: bool = True,
        expose_gt_side: bool = False,
        prefetch_size: int = 2,
    ) -> Iterator[OracleFrame]:
        """Bounded O(1)-RAM producer-thread prefetcher overlapping 1080p JPEG decode with GPU inference."""
        end_idx = len(self.images)
        if max_frames is not None:
            end_idx = min(end_idx, start_idx + max_frames)

        q: queue.Queue[OracleFrame | BaseException | None] = queue.Queue(maxsize=max(1, int(prefetch_size)))
        stop_ev = threading.Event()

        def _producer() -> None:
            try:
                for idx in range(start_idx, end_idx):
                    if stop_ev.is_set():
                        break
                    fr = self.get_frame(idx, load_image=load_images, expose_gt_side=expose_gt_side)
                    while not stop_ev.is_set():
                        try:
                            q.put(fr, timeout=0.05)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                q.put(exc)
            finally:
                while True:
                    try:
                        q.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            break

        th = threading.Thread(target=_producer, daemon=True, name="sngsr-frame-prefetch")
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_ev.set()
            # Drain to unblock producer quickly
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=1.0)

    @staticmethod
    def to_schema_c3_payload(
        frame: OracleFrame,
        sliding_window_size_frames: int = 30,
    ) -> dict[str, Any]:
        """Wrap an OracleFrame's tracks into Member 2's SCHEMA_C3 format for integration tests."""
        return {
            "video_id": frame.clip_name,
            "frame_id": frame.frame_idx,
            "timestamp_ms": frame.timestamp_ms,
            "sliding_window_size_frames": int(sliding_window_size_frames),
            "tracks": [
                {
                    "global_track_id": t.global_track_id,
                    "raw_track_id": t.raw_track_id or t.global_track_id,
                    "class_name": t.class_name,
                    "bbox_xyxy": list(t.bbox_xyxy),
                    "occlusion_healed": t.occlusion_healed,
                    "reid_embedding_512": t.reid_embedding_512,
                    "reid_confidence": t.confidence,
                }
                for t in frame.oracle_tracks
            ],
        }
