"""Phase 2 End-to-End Integration Adapters (INTERFACES.md <-> Module 1 Part 3).

Bridges Teammate A (football-m1: YOLO26s + PARSeq) and Teammate B (gp-tracking-slim:
OSNet + Deep-EIoU + CMC + GTA + BallTracker) with our Part 3 pipeline:
- TracksJsonClipReader : Streams .mp4 or img1/ frames + 1-based INTERFACES.md tracks.json
                         with O(1) RAM, optional async prefetch, Labels-GameState.json
                         image_id resolution, and defensive ball track_id=999999 remapping.
- export_teams_json    : Exports INTERFACES.md teams.json (team_A->0, team_B->1, ref/none->-1)
                         with clip-wide GK team consistency against final side_map.
- load_jerseys_json    : Parses PARSeq jerseys.json and attaches jersey_number onto MappedActor2D.
- stitch_tracks_by_jersey : Optional offline tracklet merger for disjoint same-team/same-jersey tracks.
"""

from __future__ import annotations

import json
import queue
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

import cv2
import numpy as np

from ai_match_module1 import PITCH_LENGTH_M
from ai_match_module1.contracts import (
    ClusteredEntity,
    FrameTacticalOutput,
    SideLabel,
    TrackInput,
)

BALL_TRACK_ID = 999999

_CLS_ID_TO_NAME: dict[int, Literal["player", "goalkeeper", "referee", "ball"]] = {
    0: "player",
    1: "goalkeeper",
    2: "referee",
    3: "ball",
}


@dataclass
class TrackedClipFrame:
    """Single streamed frame paired with TrackInput records from INTERFACES.md tracks.json."""

    clip_name: str
    frame_idx: int          # 0-based internal Part 3 frame index (frame_1based - 1)
    frame_1based: int       # Original 1-based INTERFACES.md frame index
    image_id: str           # Exact SN-GSR image_id (from Labels-GameState.json if present) or 6-digit fallback
    timestamp_ms: float
    frame_bgr: np.ndarray | None
    tracks: list[TrackInput]


def _discover_labels_json(source_path: Path, explicit_labels: Path | None) -> Path | None:
    if explicit_labels is not None and explicit_labels.is_file():
        return explicit_labels
    candidates = [
        source_path / "Labels-GameState.json",
        source_path.parent / "Labels-GameState.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _load_frame_to_image_id(labels_json: Path | None) -> dict[int, str]:
    """Map 1-based frame index -> exact 10-digit SN-GSR image_id from Labels-GameState.json."""
    if labels_json is None or not labels_json.is_file():
        return {}
    try:
        raw = json.loads(labels_json.read_text(encoding="utf-8"))
        mapping: dict[int, str] = {}
        for idx, im in enumerate(raw.get("images", []), start=1):
            fname = str(im.get("file_name", ""))
            stem = Path(fname).stem
            fnum = int(stem) if stem.isdigit() else idx
            mapping[fnum] = str(im["image_id"])
        return mapping
    except Exception:
        return {}


class TracksJsonClipReader:
    """Streaming O(1)-RAM reader combining video/img1 frames with INTERFACES.md tracks.json."""

    def __init__(
        self,
        source_path: str | Path,
        tracks_json_path: str | Path,
        labels_json_path: str | Path | None = None,
        accept_interpolated_ball: bool = False,
    ) -> None:
        self.source_path = Path(source_path)
        self.tracks_json_path = Path(tracks_json_path)
        self.accept_interpolated_ball = bool(accept_interpolated_ball)

        payload = json.loads(self.tracks_json_path.read_text(encoding="utf-8"))
        self.clip_name: str = str(payload.get("video", self.source_path.stem))
        self.width: int = int(payload.get("width", 1920))
        self.height: int = int(payload.get("height", 1080))
        self.fps: float = float(payload.get("fps", 25.0))
        self._frames_raw: dict[int, list[dict[str, Any]]] = {
            int(fr["frame"]): list(fr.get("objects", [])) for fr in payload.get("frames", [])
        }
        self.num_frames_in_tracks: int = max(self._frames_raw.keys(), default=0)

        labels_file = _discover_labels_json(
            self.source_path, Path(labels_json_path) if labels_json_path is not None else None
        )
        self.frame_to_image_id: dict[int, str] = _load_frame_to_image_id(labels_file)

        self._image_files: list[Path] | None = None
        if self.source_path.is_dir():
            exts = {".jpg", ".jpeg", ".png", ".bmp"}
            self._image_files = sorted(f for f in self.source_path.iterdir() if f.suffix.lower() in exts)

    def _parse_frame_tracks(self, frame_1based: int) -> list[TrackInput]:
        out: list[TrackInput] = []
        for obj in self._frames_raw.get(frame_1based, []):
            cls_code = int(obj.get("cls", 0))
            cls_name = _CLS_ID_TO_NAME.get(cls_code, "player")
            if cls_name == "ball":
                state = str(obj.get("state", "detected")).lower()
                if (not self.accept_interpolated_ball) and state in ("interpolated", "predicted"):
                    continue
                tid = BALL_TRACK_ID
            else:
                tid = max(1, int(obj["track_id"]))

            bb = obj["bbox"]
            x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            if x2 <= x1 or y2 <= y1:
                continue
            conf = float(min(max(float(obj.get("conf", 1.0)), 0.0), 1.0))
            out.append(
                TrackInput(
                    global_track_id=tid,
                    class_name=cls_name,
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=conf,
                )
            )
        return out

    def iter_frames(
        self,
        start_idx: int = 0,
        max_frames: int | None = None,
        load_images: bool = True,
    ) -> Iterator[TrackedClipFrame]:
        """Sequentially yield TrackedClipFrame objects with O(1) image RAM."""
        if self._image_files is not None:
            total = len(self._image_files)
            end_idx = min(total, start_idx + max_frames) if max_frames is not None else total
            for idx in range(start_idx, end_idx):
                f1 = idx + 1
                img = cv2.imread(str(self._image_files[idx]), cv2.IMREAD_COLOR) if load_images else None
                yield TrackedClipFrame(
                    clip_name=self.clip_name,
                    frame_idx=idx,
                    frame_1based=f1,
                    image_id=self.frame_to_image_id.get(f1, f"{f1:06d}"),
                    timestamp_ms=(idx / max(self.fps, 1.0)) * 1000.0,
                    frame_bgr=img,
                    tracks=self._parse_frame_tracks(f1),
                )
            return

        cap = cv2.VideoCapture(str(self.source_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source_path}")
        try:
            idx = 0
            yielded = 0
            while True:
                if max_frames is not None and yielded >= max_frames:
                    break
                if idx < start_idx:
                    if not cap.grab():
                        break
                    idx += 1
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                f1 = idx + 1
                yield TrackedClipFrame(
                    clip_name=self.clip_name,
                    frame_idx=idx,
                    frame_1based=f1,
                    image_id=self.frame_to_image_id.get(f1, f"{f1:06d}"),
                    timestamp_ms=(idx / max(self.fps, 1.0)) * 1000.0,
                    frame_bgr=frame if load_images else None,
                    tracks=self._parse_frame_tracks(f1),
                )
                idx += 1
                yielded += 1
        finally:
            cap.release()

    def iter_frames_async(
        self,
        start_idx: int = 0,
        max_frames: int | None = None,
        load_images: bool = True,
        prefetch_size: int = 2,
    ) -> Iterator[TrackedClipFrame]:
        """Bounded O(1)-RAM producer-thread prefetcher overlapping 1080p decode with GPU inference."""
        q: queue.Queue[TrackedClipFrame | BaseException | None] = queue.Queue(maxsize=max(1, int(prefetch_size)))
        stop_ev = threading.Event()

        def _producer() -> None:
            try:
                for fr in self.iter_frames(start_idx=start_idx, max_frames=max_frames, load_images=load_images):
                    if stop_ev.is_set():
                        break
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

        th = threading.Thread(target=_producer, daemon=True, name="tracks-json-prefetch")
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
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=1.0)


def export_teams_json(
    video_name: str,
    per_frame_entities: list[list[ClusteredEntity]],
    out_path: str | Path,
    final_side_map: dict[str, SideLabel] | None = None,
    track_pitch_x: dict[int, list[float]] | None = None,
) -> dict[str, Any]:
    """Export INTERFACES.md teams.json (team_A->0, team_B->1, referee/neutral->-1, ball excluded).

    Uses confidence-weighted clip-wide majority vote per track_id and resolves goalkeeper tracks
    cleanly from final_side_map + clip median pitch_x (preventing warmup-frame GK flips).
    """
    team_weights: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    role_counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for ents in per_frame_entities:
        for e in ents:
            if e.role == "ball":
                continue
            tid = int(e.global_track_id)
            role_counts[tid][e.role] += 1
            w = max(0.05, float(e.cluster_confidence))
            if e.role == "referee" or e.team_id not in ("team_A", "team_B"):
                team_weights[tid][-1] += w
            elif e.team_id == "team_A":
                team_weights[tid][0] += w
            else:
                team_weights[tid][1] += w

    side_to_int: dict[str, int] = {}
    if final_side_map:
        for team_str, sl in final_side_map.items():
            if sl in ("left", "right") and team_str in ("team_A", "team_B"):
                side_to_int[sl] = 0 if team_str == "team_A" else 1

    teams_dict: dict[str, dict[str, Any]] = {}
    for tid in sorted(team_weights.keys()):
        maj_role = max(role_counts[tid].items(), key=lambda kv: kv[1])[0]
        if maj_role == "referee":
            teams_dict[str(tid)] = {"team": -1, "conf": 1.0}
            continue

        if maj_role == "goalkeeper" and side_to_int and track_pitch_x and track_pitch_x.get(tid):
            med_x = float(np.median(track_pitch_x[tid]))
            gk_side = "left" if med_x < (PITCH_LENGTH_M * 0.5) else "right"
            if gk_side in side_to_int:
                teams_dict[str(tid)] = {"team": int(side_to_int[gk_side]), "conf": 0.95}
                continue

        weights = team_weights[tid]
        tot_w = sum(weights.values())
        best_team, best_w = max(weights.items(), key=lambda kv: kv[1])
        conf = float(best_w / max(tot_w, 1e-8))
        teams_dict[str(tid)] = {"team": int(best_team), "conf": round(min(max(conf, 0.0), 1.0), 3)}

    payload = {"video": video_name, "teams": teams_dict}
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_jerseys_json(jerseys_json_path: str | Path) -> dict[int, tuple[int, float]]:
    """Parse INTERFACES.md jerseys.json into {track_id: (jersey_int, conf)} for readable tracks."""
    raw = json.loads(Path(jerseys_json_path).read_text(encoding="utf-8"))
    out: dict[int, tuple[int, float]] = {}
    for tid_str, rec in raw.get("jerseys", {}).items():
        if not str(tid_str).isdigit():
            continue
        jn = int(rec.get("jersey", -1))
        if jn >= 0:
            conf = float(min(max(float(rec.get("conf", 0.0)), 0.0), 1.0))
            out[int(tid_str)] = (jn, conf)
    return out


def attach_jerseys_to_tactical(
    tactical: FrameTacticalOutput,
    jerseys_map: dict[int, tuple[int, float]],
) -> FrameTacticalOutput:
    """Attach parsed PARSeq jersey numbers onto every matching MappedActor2D in place."""
    for actor in tactical.actors_2d:
        hit = jerseys_map.get(int(actor.global_track_id))
        if hit is not None:
            actor.jersey_number = hit[0]
            actor.jersey_confidence = hit[1]
    return tactical


def stitch_tracks_by_jersey(
    tracks_payload: dict[str, Any],
    teams_payload: dict[str, Any],
    jerseys_payload: dict[str, Any],
    min_conf: float = 0.85,
    min_reads: int = 3,
) -> tuple[dict[str, Any], dict[int, int]]:
    """Optional offline merger for disjoint same-team, same-jersey tracks (INTERFACES.md L47).

    Returns (stitched_tracks_payload, remap_old_tid_to_new_tid).
    """
    teams = teams_payload.get("teams", {})
    jerseys = jerseys_payload.get("jerseys", {})

    # Collect frame sets per track_id
    frames_by_tid: dict[int, set[int]] = defaultdict(set)
    for fr in tracks_payload.get("frames", []):
        fnum = int(fr["frame"])
        for obj in fr.get("objects", []):
            if int(obj.get("cls", 0)) == 3:
                continue
            frames_by_tid[int(obj["track_id"])].add(fnum)

    # Group eligible tracks by (team_int, jersey_int)
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for tid_str, jrec in jerseys.items():
        if not str(tid_str).isdigit():
            continue
        tid = int(tid_str)
        jn = int(jrec.get("jersey", -1))
        jconf = float(jrec.get("conf", 0.0))
        nreads = int(jrec.get("n_reads", 0))
        team_i = int(teams.get(tid_str, {}).get("team", -1))
        if jn >= 0 and jconf >= min_conf and nreads >= min_reads and team_i in (0, 1) and tid in frames_by_tid:
            groups[(team_i, jn)].append(tid)

    remap: dict[int, int] = {}
    for (_, _), tids in groups.items():
        if len(tids) < 2:
            continue
        # Sort chronologically by earliest frame
        tids_sorted = sorted(tids, key=lambda t: min(frames_by_tid[t]))
        canon = tids_sorted[0]
        occupied = set(frames_by_tid[canon])
        for other in tids_sorted[1:]:
            if occupied.isdisjoint(frames_by_tid[other]):
                remap[other] = canon
                occupied |= frames_by_tid[other]

    if not remap:
        return tracks_payload, {}

    new_frames = []
    for fr in tracks_payload.get("frames", []):
        new_objs = []
        for obj in fr.get("objects", []):
            o = dict(obj)
            if int(o.get("cls", 0)) != 3 and int(o["track_id"]) in remap:
                o["track_id"] = remap[int(o["track_id"])]
            new_objs.append(o)
        new_frames.append({"frame": fr["frame"], "objects": new_objs})

    stitched = dict(tracks_payload)
    stitched["frames"] = new_frames
    return stitched, remap
