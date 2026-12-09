"""Phase 5 + A1-A10 Hardened Unified Single-Container Module 1 Engine.

Supports two execution modes inside ONE Python 3.11 process:
  1) LIVE (default): Real-time streaming (YOLO26s FP16 + OSNet-x1.0 ORT-GPU FP16 IOBinding w/ roi_align +
     Deep-EIoU + Pitch-Masked Shared-480p CMC + Part 3 LIVE w/ Adaptive/k1-cached W32 + Staggered FP16 PARSeq
     w/ Settled-Track Lock & Raw Stage-1 Occlusion Check + Retired-Track Gallery + Async Coach Dashboard Renderer
     + On-Demand PAUSED_REFINED Dual-W48 snapshots).
  2) OFFLINE_BATCH (A10): Sequential load/unload single-process post-match engine (Stage 1 -> unload ->
     Stage 2 + Cross-Chunk GTA -> unload -> Part 3 W32 or Dual-W48 + A6 Zero-Phase -> unload -> FP16 PARSeq
     w/ real teams.json -> CPU finalize), cutting multi-container turnaround ~2x inside <= 1.85 GB VRAM.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import cv2
import numpy as np
import torch

# Ensure clean imports for all 3 integrated codebases
for extra_path in (
    "/workspace/src",
    "/app/tracker_service",
    "/app/tracker_service/REID",
    "/app/tracker_service/GTA",
    "/app/football_m1",
):
    if extra_path not in sys.path and Path(extra_path).exists():
        sys.path.insert(0, extra_path)

from ultralytics import YOLO

from run_tracker import (
    BALL_TRACK_ID,
    OSNetEmbedder,
    _refine_chunk_gta,
    extract_embeddings_high_conf_only,
)
from tracker.Deep_EIoU import Deep_EIoU
from GTA.Tracklet import Tracklet
from GTA.linking import build_box_info, tracklet_role
from balltrack.Kalman_filter import BallTracker

from src.jersey.parseq_baseline import as_number, load_parseq, to_tensor
from src.jersey.torso import BOTTOM, SIDE, TOP
from src.jersey.voting import _covered, candidates, predict as jersey_predict

from ai_match_module1.contracts import (
    ClusteredEntity,
    FrameTacticalOutput,
    PitchCalibrationResult,
    TrackInput,
    to_module3_tactical_payload,
    to_sngamestate_frame_dict,
    to_stage5_contract_c6,
)
from ai_match_module1.homography_smoother import smooth_sequence_zero_phase
from ai_match_module1.io_adapters import attach_jerseys_to_tactical, export_teams_json
from ai_match_module1.pitch_calibrator import PitchCalibrator, PitchCalibratorConfig
from ai_match_module1.pipeline import Module1Part3Pipeline, PipelineConfig
from ai_match_module1.tactical_mapper import TacticalMapper2D, TacticalMapperConfig
from ai_match_module1.visualizer import TacticalVisualizer


CLS_INT_TO_NAME = {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}


def query_nvidia_vram_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def discover_image_ids(source_path: Path, labels_json: str | None = None) -> tuple[str, dict[int, str], float]:
    """Resolve clip name, exact SN-GSR image_id map (if Labels-GameState.json exists), and FPS."""
    clip_name = source_path.parent.name if source_path.name == "img1" else source_path.stem
    id_map: dict[int, str] = {}
    fps = 25.0

    cand = Path(labels_json) if labels_json else (source_path.parent / "Labels-GameState.json")
    if cand.is_file():
        raw = json.loads(cand.read_text(encoding="utf-8"))
        info = raw.get("info", {})
        clip_name = str(info.get("name", clip_name))
        fps = float(info.get("frame_rate", 25.0))
        imgs = sorted(raw.get("images", []), key=lambda im: str(im.get("file_name", "")))
        for i, im in enumerate(imgs, start=1):
            id_map[i] = str(im["image_id"])
    elif source_path.is_file():
        cap = cv2.VideoCapture(str(source_path))
        fps_v = cap.get(cv2.CAP_PROP_FPS)
        if fps_v and fps_v > 1.0:
            fps = float(fps_v)
        cap.release()
    return clip_name, id_map, fps


def iter_frames_prefetched(
    source_path: Path,
    max_frames: int = 0,
    prefetch_size: int = 2,
) -> Iterator[tuple[int, np.ndarray]]:
    """Bounded O(1)-RAM producer-thread frame decoder shared across ALL 5 stages."""
    q: queue.Queue[tuple[int, np.ndarray] | BaseException | None] = queue.Queue(maxsize=max(1, prefetch_size))
    stop_ev = threading.Event()

    def _producer() -> None:
        try:
            if source_path.is_dir():
                exts = {".jpg", ".jpeg", ".png", ".bmp"}
                files = sorted(f for f in source_path.iterdir() if f.suffix.lower() in exts)
                for idx, fp in enumerate(files, start=1):
                    if stop_ev.is_set() or (max_frames > 0 and idx > max_frames):
                        break
                    img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
                    if img is None:
                        raise RuntimeError(f"Failed to read {fp}")
                    while not stop_ev.is_set():
                        try:
                            q.put((idx, img), timeout=0.05)
                            break
                        except queue.Full:
                            continue
            else:
                cap = cv2.VideoCapture(str(source_path))
                if not cap.isOpened():
                    raise RuntimeError(f"Failed to open video {source_path}")
                idx = 0
                try:
                    while not stop_ev.is_set():
                        if max_frames > 0 and idx >= max_frames:
                            break
                        ok, img = cap.read()
                        if not ok:
                            break
                        idx += 1
                        while not stop_ev.is_set():
                            try:
                                q.put((idx, img), timeout=0.05)
                                break
                            except queue.Full:
                                continue
                finally:
                    cap.release()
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

    th = threading.Thread(target=_producer, daemon=True, name="unified-frame-prefetch")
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


class _AsyncDashboardWriter:
    """A4: Offloads Coach Dashboard rendering & MP4 VideoWriter onto a bounded background thread."""

    def __init__(self, out_mp4: str, fps: float, vis: TacticalVisualizer, max_queue: int = 4) -> None:
        self.out_mp4 = out_mp4
        self.fps = float(fps)
        self.vis = vis
        self._q: queue.Queue[tuple[np.ndarray, FrameTacticalOutput, PitchCalibrationResult, float] | None] = (
            queue.Queue(maxsize=max(1, max_queue))
        )
        self._err: BaseException | None = None
        self.rendered = 0
        self._th = threading.Thread(target=self._worker, daemon=True, name="async-dashboard-writer")
        self._th.start()

    def _worker(self) -> None:
        writer: cv2.VideoWriter | None = None
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                frame_bgr, tac, calib, fps_now = item
                ov = self.vis.render_coach_dashboard(frame_bgr, tac, calib=calib, fps=fps_now, out_w=1920, out_h=720)
                if writer is None:
                    Path(self.out_mp4).parent.mkdir(parents=True, exist_ok=True)
                    oh, ow = ov.shape[:2]
                    writer = cv2.VideoWriter(self.out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (ow, oh))
                writer.write(ov)
                self.rendered += 1
        except BaseException as exc:
            self._err = exc
        finally:
            if writer is not None:
                writer.release()

    def enqueue(
        self,
        frame_bgr: np.ndarray,
        tac: FrameTacticalOutput,
        calib: PitchCalibrationResult,
        fps_now: float,
    ) -> None:
        if self._err is not None:
            raise self._err
        self._q.put((frame_bgr.copy(), tac.model_copy(deep=True), calib, fps_now))

    def close(self) -> int:
        self._q.put(None)
        self._th.join(timeout=60.0)
        if self._err is not None:
            raise self._err
        return self.rendered


class _RetiredTrackGallery:
    """A8: Lightweight LIVE retired-track bank (<=15s) to re-link fragmented IDs on re-entry."""

    def __init__(self, ttl_sec: float = 15.0, max_entries: int = 40) -> None:
        self.ttl_sec = float(ttl_sec)
        self.max_entries = int(max_entries)
        self._retired: dict[int, dict[str, Any]] = {}
        self.id_remap: dict[int, int] = {}
        self.relink_count: int = 0

    def canonical_id(self, raw_tid: int) -> int:
        return self.id_remap.get(int(raw_tid), int(raw_tid))

    def retire(
        self,
        raw_tid: int,
        role: int,
        emb: np.ndarray | None,
        team_id: str,
        jersey: int | None,
        pitch_xy: tuple[float, float] | None,
        ts_ms: float,
    ) -> None:
        cid = self.canonical_id(raw_tid)
        if emb is None or float(np.linalg.norm(emb)) < 1e-5:
            return
        self._retired[cid] = {
            "cid": cid,
            "role": int(role),
            "emb": emb / max(float(np.linalg.norm(emb)), 1e-6),
            "team_id": team_id,
            "jersey": jersey,
            "pitch_xy": pitch_xy,
            "ts_ms": float(ts_ms),
        }
        if len(self._retired) > self.max_entries:
            oldest = min(self._retired, key=lambda k: self._retired[k]["ts_ms"])
            self._retired.pop(oldest, None)

    def try_relink(
        self,
        raw_tid: int,
        role: int,
        emb: np.ndarray | None,
        active_cids: set[int],
        ts_ms: float,
        min_cosine: float = 0.78,
    ) -> int:
        cid_cur = self.canonical_id(raw_tid)
        if raw_tid in self.id_remap or emb is None or not self._retired:
            return cid_cur
        en = float(np.linalg.norm(emb))
        if en < 1e-5:
            return cid_cur
        emb_u = emb / en

        # Expire old retired entries
        expired = [k for k, v in self._retired.items() if (ts_ms - v["ts_ms"]) * 0.001 > self.ttl_sec]
        for k in expired:
            self._retired.pop(k, None)

        best_cid: int | None = None
        best_sim = min_cosine
        for k, v in self._retired.items():
            if k in active_cids or v["role"] != int(role):
                continue
            sim = float(np.dot(emb_u, v["emb"]))
            if sim > best_sim:
                best_sim = sim
                best_cid = k

        if best_cid is not None:
            self.id_remap[int(raw_tid)] = best_cid
            self._retired.pop(best_cid, None)
            self.relink_count += 1
            return best_cid
        return cid_cur


class OnlineParseqJerseyReader:
    """In-process FP16 PARSeq reader with A3 settled-track lock, raw Stage-1 occlusion check & hysteresis."""

    C_MIN = 0.9
    S_MIN = 1.0
    OCC_MAX = 0.5
    MIN_H = 24

    def __init__(
        self,
        weights_path: str = "/app/models/jersey_parseq_ft.pt",
        video_name: str = "clip",
        stride: int = 3,
        stride_phase: int = 1,  # A4: Phase-offset from HRNet (frame % 3 == 0) -> zero co-occurring spikes!
        use_fp16: bool = True,
        settle_score: float = 5.0,
        settle_ratio: float = 3.0,
        sanity_stride: int = 30,
        max_frame_history: int = 300,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.video_name = video_name
        self.stride = max(1, int(stride))
        self.stride_phase = int(stride_phase) % self.stride
        self.use_fp16 = bool(use_fp16 and self.device == "cuda")
        self.settle_score = float(settle_score)
        self.settle_ratio = float(settle_ratio)
        self.sanity_stride = max(self.stride, int(sanity_stride))
        self.max_frame_history = int(max_frame_history)

        self.model = load_parseq(self.device, pretrained=False)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device, weights_only=True))
        self.model.eval()

        self._tracks: dict[tuple[str, str], dict[str, Any]] = {}
        self._frame_deques: dict[tuple[str, str], deque[int]] = {}
        self._team_votes: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self._live_map: dict[int, tuple[int, float]] = {}
        self._live_scores: dict[int, float] = {}
        self.crops_evaluated = 0
        self.crops_skipped_settled = 0

    @staticmethod
    def _torso_xyxy(b: tuple[float, float, float, float], w_img: int, h_img: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = b
        bw, bh = x2 - x1, y2 - y1
        return (
            max(0, int(x1 + SIDE * bw)),
            max(0, int(y1 + TOP * bh)),
            min(w_img, int(np.ceil(x2 - SIDE * bw))),
            min(h_img, int(np.ceil(y1 + BOTTOM * bh))),
        )

    def _is_settled(self, d: dict[str, Any]) -> bool:
        """A3: Check if track already has high-margin consensus (top >= 5.0 and top/second >= 3.0)."""
        if self.settle_score <= 0.0:
            return False
        sc = candidates(d["reads"], self.C_MIN, self.OCC_MAX)
        if not sc:
            return False
        vals = sorted(sc.values(), reverse=True)
        top_s = vals[0]
        sec_s = vals[1] if len(vals) > 1 else 0.0
        return (top_s >= self.settle_score) and (sec_s <= 1e-6 or (top_s / sec_s) >= self.settle_ratio)

    @torch.inference_mode()
    def step(
        self,
        frame_1based: int,
        frame_bgr: np.ndarray,
        entities: list[ClusteredEntity],
        raw_nonball_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> dict[int, tuple[int, float]]:
        """Update live team votes; run staggered FP16 PARSeq with A3 settled-track lock & Stage 1 occlusion."""
        h_img, w_img = frame_bgr.shape[:2]
        non_ball = [e for e in entities if e.role != "ball"]
        for e in non_ball:
            tid_s = str(int(e.global_track_id))
            if e.team_id == "team_A":
                self._team_votes[tid_s][0] += 1
            elif e.team_id == "team_B":
                self._team_votes[tid_s][1] += 1

        if (frame_1based - 1) % self.stride != self.stride_phase:
            return self._live_map

        # A3: Check torso occlusion against ALL Stage 1 raw non-ball detections when provided!
        occ_boxes = raw_nonball_boxes if raw_nonball_boxes else [o.bbox_xyxy for o in non_ball]

        pending: list[tuple[tuple[str, str], float, torch.Tensor]] = []
        for e in non_ball:
            if e.role not in ("outfield_player", "goalkeeper"):
                continue
            x1, y1, x2, y2 = e.bbox_xyxy
            if (y2 - y1) < self.MIN_H:
                continue
            tid_i = int(e.global_track_id)
            tid_s = str(tid_i)
            k = (self.video_name, tid_s)

            tv = self._team_votes.get(tid_s)
            team_val: Any = max(tv, key=tv.get) if tv else f"none-{tid_s}"  # type: ignore[arg-type]
            d = self._tracks.setdefault(k, {"gt": -1, "team": team_val, "frames": set(), "reads": []})
            d["team"] = team_val

            # A3: Bounded recent-frame window prevents O(N) set growth on 45-min matches
            fdq = self._frame_deques.setdefault(k, deque(maxlen=self.max_frame_history))
            fdq.append(frame_1based)
            d["frames"] = set(fdq)

            # A3: Confidence-lock already-settled tracks (refresh only every sanity_stride frames!)
            if self._is_settled(d) and ((frame_1based - 1) % self.sanity_stride != self.stride_phase):
                self.crops_skipped_settled += 1
                continue

            tx1, ty1, tx2, ty2 = self._torso_xyxy(e.bbox_xyxy, w_img, h_img)
            if (tx2 - tx1) < 4 or (ty2 - ty1) < 4:
                continue
            t_full = (tx1, ty1, tx2, ty2)
            # Exclude self-box (IoU > 0.90) from occlusion calculation
            occ = 0.0
            for pb in occ_boxes:
                if abs(pb[0] - x1) < 2.0 and abs(pb[1] - y1) < 2.0 and abs(pb[2] - x2) < 2.0 and abs(pb[3] - y2) < 2.0:
                    continue
                cov = _covered(t_full, pb)
                if cov > occ:
                    occ = cov
            # Skip GPU forward completely if already heavily occluded (>= OCC_MAX)
            if occ >= self.OCC_MAX:
                continue
            pending.append((k, occ, to_tensor(frame_bgr[ty1:ty2, tx1:tx2])))

        if pending:
            self.crops_evaluated += len(pending)
            x = torch.stack([t for _, _, t in pending]).to(self.device)
            if self.use_fp16:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = self.model(x)
                probs = logits.float().softmax(-1)
            else:
                probs = self.model(x).softmax(-1)
            texts, confs = self.model.tokenizer.decode(probs)
            for (k, occ, _), txt, cf in zip(pending, texts, confs):
                self._tracks[k]["reads"].append((as_number(txt), float(cf.prod()), occ))

            pred = jersey_predict(self._tracks, self.C_MIN, self.S_MIN, self.OCC_MAX, unique=True)
            new_map: dict[int, tuple[int, float]] = {}
            for k, d in self._tracks.items():
                tid_i = int(k[1])
                j = pred[k]
                if j != -1:
                    sc = candidates(d["reads"], self.C_MIN, self.OCC_MAX)
                    tot_sc = sum(sc.values())
                    new_s = float(sc.get(j, 0.0))
                    # A3: Hysteresis — don't flip an already-displayed jersey unless new winner beats it by >= 1.5
                    prev_entry = self._live_map.get(tid_i)
                    if prev_entry is not None and prev_entry[0] != j:
                        prev_s = float(sc.get(prev_entry[0], 0.0))
                        if new_s < prev_s + 1.5 and prev_s >= self.S_MIN:
                            j = prev_entry[0]
                            new_s = prev_s
                    conf = float(new_s / tot_sc) if tot_sc > 0 else 0.0
                    new_map[tid_i] = (int(j), round(conf, 3))
                    self._live_scores[tid_i] = new_s
            self._live_map = new_map

        return self._live_map

    def export_jerseys_json(self, final_teams: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        """Re-run final voting using finalized clip-wide teams.json for maximum uniqueness accuracy."""
        if final_teams:
            for (_, tid_s), d in self._tracks.items():
                tm = final_teams.get(tid_s, {}).get("team", -1)
                d["team"] = tm if tm in (0, 1) else f"none-{tid_s}"
        pred = jersey_predict(self._tracks, self.C_MIN, self.S_MIN, self.OCC_MAX, unique=True)
        out: dict[str, dict[str, Any]] = {}
        for k, d in self._tracks.items():
            sc = candidates(d["reads"], self.C_MIN, self.OCC_MAX)
            j = pred[k]
            n_reads = (
                sum(1 for r in d["reads"] if r[0] == j and r[1] >= self.C_MIN and r[2] < self.OCC_MAX)
                if j != -1
                else 0
            )
            out[k[1]] = {
                "jersey": int(j),
                "conf": round(float(sc[j] / sum(sc.values())), 3) if j != -1 and sum(sc.values()) > 0 else 0.0,
                "n_reads": int(n_reads),
            }
        return {"video": self.video_name, "jerseys": dict(sorted(out.items(), key=lambda kv: int(kv[0])))}


class UnifiedModule1Engine:
    """Single-process Module 1 LIVE Engine with A1-A9 optimizations + on-demand PAUSED_REFINED."""

    def __init__(
        self,
        video_name: str,
        fps: float = 25.0,
        img_w: int = 1920,
        yolo_weights: str = "/app/models/ft_run3_s3_blur.pt",
        osnet_weights: str = "/app/tracker_service/checkpoints/osnet_soccernet/best_model.pth",
        parseq_weights: str = "/app/models/jersey_parseq_ft.pt",
        part3_weights_dir: str = "/workspace/weights",
        det_imgsz: int = 1536,
        det_conf: float = 0.1,
        k_interval: int = 3,
        adaptive_keyframe: bool = False,
        jersey_stride: int = 3,
        enable_jersey: bool = True,
    ) -> None:
        self.video_name = video_name
        self.fps = float(fps)
        self.det_imgsz = int(det_imgsz)
        self.det_conf = float(det_conf)
        self.part3_weights_dir = Path(part3_weights_dir)
        self.enable_jersey = bool(enable_jersey)

        print("[UNIFIED] Loading Stage 1: YOLO26s (FP16) ...", flush=True)
        logging.getLogger("ultralytics").setLevel(logging.ERROR)
        self.yolo = YOLO(str(yolo_weights))
        self.use_half = torch.cuda.is_available()

        print("[UNIFIED] Loading Stage 2: OSNet-x1.0 (ORT-GPU FP16 IOBind + roi_align) + Deep-EIoU + CMC ...", flush=True)
        self.embedder = OSNetEmbedder(osnet_weights, batch_size=64, use_fp16=True)
        # A9: FPS-normalized track_buffer (2.4s regardless of 25/30/50/60 FPS)
        self.tracker_args = SimpleNamespace(
            track_high_thresh=0.6,
            track_low_thresh=0.1,
            new_track_thresh=0.7,
            track_buffer=max(30, int(round(2.4 * 30.0))),  # Deep_EIoU scales by frame_rate/30 -> exact 2.4s!
            match_thresh=0.8,
            min_box_area=10,
            with_reid=True,
            proximity_thresh=0.5,
            appearance_thresh=0.25,
            use_cmc=True,
        )
        self.tracker = Deep_EIoU(self.tracker_args, frame_rate=int(round(self.fps)))
        self.ball_tracker = BallTracker(
            gate=80, grow=15, max_miss=10, max_speed=150, init_conf=0.35, match_conf=0.15,
            img_w=img_w, fps=self.fps,
        )
        self.retired_gallery = _RetiredTrackGallery(ttl_sec=15.0)
        self._last_team_by_cid: dict[int, str] = {}
        self._last_pitch_by_cid: dict[int, tuple[float, float]] = {}

        print(f"[UNIFIED] Loading Stages 3-5: Part 3 LIVE (PRTReID FP16 + HRNetV2-W32 k={k_interval} + SL3) ...", flush=True)
        self.part3 = Module1Part3Pipeline(
            PipelineConfig(
                mode="LIVE",
                weights_dir=self.part3_weights_dir,
                use_gpu=True,
                fps=self.fps,
                trust_upstream_role=False,
                live_keyframe_interval=k_interval,
                adaptive_keyframe=adaptive_keyframe,
                enable_live_k1_cache=True,
                sequential_w48_vram_saving=False,
            )
        )

        self.jersey_reader: OnlineParseqJerseyReader | None = None
        if self.enable_jersey:
            print(f"[UNIFIED] Loading Stage 3.5: Online PARSeq (FP16, stride={jersey_stride}, phase=1, settled-lock) ...", flush=True)
            self.jersey_reader = OnlineParseqJerseyReader(
                weights_path=parseq_weights,
                video_name=video_name,
                stride=jersey_stride,
                stride_phase=1,
                use_fp16=True,
            )

        self.vis = TacticalVisualizer()

    def process_live_frame(
        self,
        frame_1based: int,
        frame_bgr: np.ndarray,
    ) -> dict[str, Any]:
        """Execute Stages 1 -> 2 -> 4A/4B/3/5 -> 3.5 in-memory on one broadcast frame."""
        t_start = time.perf_counter()
        img_h, img_w = frame_bgr.shape[:2]
        frame_idx = frame_1based - 1
        ts_ms = frame_idx * (1000.0 / max(self.fps, 1.0))

        # A2: Compute ONE shared 480x270 (or w//4 x h//4) grayscale buffer for BOTH Stage 2 CMC and Stage 4A LK!
        w_ds, h_ds = img_w // 4, img_h // 4
        gray_small = cv2.cvtColor(cv2.resize(frame_bgr, (w_ds, h_ds), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

        # --- Stage 1: YOLO26s ---
        t0 = time.perf_counter()
        res = self.yolo.predict(
            frame_bgr, imgsz=self.det_imgsz, conf=self.det_conf, half=self.use_half, verbose=False
        )[0]
        b = res.boxes
        p_boxes, p_roles, b_cands, raw_nonball_boxes = [], [], [], []
        for xyxy, c, k in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()):
            cls_id = int(k)
            x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
            conf = float(c)
            if cls_id == 3:
                b_cands.append((0.5 * (x1 + x2), 0.5 * (y1 + y2), conf, max(1.0, x2 - x1), max(1.0, y2 - y1)))
            elif cls_id in (0, 1, 2):
                p_boxes.append([x1, y1, x2, y2, conf])
                p_roles.append(cls_id)
                raw_nonball_boxes.append((x1, y1, x2, y2))
        dt_det_ms = (time.perf_counter() - t0) * 1000.0

        # --- Stage 2: A1 High-Conf-Only OSNet (ORT-GPU FP16 + roi_align) + Pitch-Masked CMC + Deep-EIoU + Ball ---
        t0 = time.perf_counter()
        dets_arr = np.asarray(p_boxes, dtype=np.float32).reshape(-1, 5)
        roles_arr = np.asarray(p_roles, dtype=np.int32).reshape(-1)
        embs = extract_embeddings_high_conf_only(
            self.embedder, frame_bgr, dets_arr, min_conf=self.tracker_args.track_high_thresh
        )
        # A6: Reuse Stage 4A's prior pitch-polygon mask so Stage 2 ORB-CMC ignores LED boards & crowd
        pitch_mask_small = self.part3.get_last_pitch_mask_small(img_w, img_h, w_ds, h_ds)
        online_targets = self.tracker.update(
            dets_arr,
            embs,
            img_bgr=frame_bgr,
            cls_ids=roles_arr,
            gray_small=gray_small,
            pitch_mask_small=pitch_mask_small,
        )
        ball_val = self.ball_tracker.step(b_cands, cmc_matrix=self.tracker.last_cmc_matrix)

        # A8: Feed removed tracks into Retired-Track Gallery & re-link matching newborn tracks
        for rt in self.tracker.last_removed_stracks:
            cid_r = self.retired_gallery.canonical_id(rt.track_id)
            live_j_r = self.jersey_reader._live_map.get(cid_r, (None, 0.0))[0] if self.jersey_reader else None
            self.retired_gallery.retire(
                raw_tid=rt.track_id,
                role=int(rt.cls_id),
                emb=rt.smooth_feat,
                team_id=self._last_team_by_cid.get(cid_r, "neutral"),
                jersey=live_j_r,
                pitch_xy=self._last_pitch_by_cid.get(cid_r),
                ts_ms=ts_ms,
            )

        active_cids = {self.retired_gallery.canonical_id(t.track_id) for t in online_targets if t.is_activated}
        tracks_in: list[TrackInput] = []
        raw_track_objs: list[dict[str, Any]] = []
        for t in online_targets:
            if not t.is_activated:
                continue
            x, y, wb, hb = t.tlwh
            if wb * hb <= self.tracker_args.min_box_area:
                continue
            x2, y2 = x + wb, y + hb
            cls_id = int(t.cls_id)
            cls_name = CLS_INT_TO_NAME.get(cls_id, "player")
            tid = self.retired_gallery.try_relink(
                raw_tid=int(t.track_id),
                role=cls_id,
                emb=t.smooth_feat,
                active_cids=active_cids,
                ts_ms=ts_ms,
            )
            active_cids.add(tid)
            raw_track_objs.append(
                {
                    "track_id": tid,
                    "bbox": [round(float(x), 1), round(float(y), 1), round(float(x2), 1), round(float(y2), 1)],
                    "conf": round(float(t.score), 3),
                    "cls": cls_id,
                }
            )
            tracks_in.append(
                TrackInput(
                    global_track_id=tid,
                    class_name=cls_name,  # type: ignore[arg-type]
                    bbox_xyxy=(float(x), float(y), float(x2), float(y2)),
                    bottom_center_pixel=(float(x + 0.5 * wb), float(y2)),
                    detection_confidence=float(t.score),
                )
            )

        bx, by, bw, bh, bconf, bstate, _ = ball_val
        if bstate == "detected" and bx is not None:
            bx1, by1, bx2, by2 = bx - 0.5 * bw, by - 0.5 * bh, bx + 0.5 * bw, by + 0.5 * bh
            raw_track_objs.append(
                {
                    "track_id": BALL_TRACK_ID,
                    "bbox": [round(float(bx1), 1), round(float(by1), 1), round(float(bx2), 1), round(float(by2), 1)],
                    "conf": round(float(bconf), 3),
                    "cls": 3,
                    "state": bstate,
                }
            )
            tracks_in.append(
                TrackInput(
                    global_track_id=BALL_TRACK_ID,
                    class_name="ball",
                    bbox_xyxy=(float(bx1), float(by1), float(bx2), float(by2)),
                    bottom_center_pixel=(float(bx), float(by)),
                    detection_confidence=float(bconf),
                )
            )
        dt_trk_ms = (time.perf_counter() - t0) * 1000.0

        # --- Stages 4A -> 4B -> 3 -> 5: Part 3 LIVE (reusing shared 480x270 gray!) ---
        t0 = time.perf_counter()
        art = self.part3.process_frame(
            frame_bgr=frame_bgr,
            tracks=tracks_in,
            match_id=self.video_name,
            frame_id=frame_idx,
            timestamp_ms=ts_ms,
            precomputed_gray_480=gray_small if (w_ds == 480 and h_ds == 270) else None,
        )
        for a in art.tactical.actors_2d:
            if a.visibility == "visible":
                self._last_team_by_cid[a.global_track_id] = a.team_id
                self._last_pitch_by_cid[a.global_track_id] = (a.pitch_x_meters, a.pitch_y_meters)
        dt_p3_ms = (time.perf_counter() - t0) * 1000.0

        # --- Stage 3.5: Staggered FP16 PARSeq (with A3 settled-track lock & raw Stage-1 occlusion!) ---
        t0 = time.perf_counter()
        if self.jersey_reader is not None:
            live_j = self.jersey_reader.step(frame_1based, frame_bgr, art.entities, raw_nonball_boxes=raw_nonball_boxes)
            attach_jerseys_to_tactical(art.tactical, live_j)
        dt_jrs_ms = (time.perf_counter() - t0) * 1000.0

        dt_tot_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "frame_1based": frame_1based,
            "artifacts": art,
            "raw_track_objs": raw_track_objs,
            "timings_ms": {
                "det": dt_det_ms,
                "track": dt_trk_ms,
                "part3": dt_p3_ms,
                "jersey": dt_jrs_ms,
                "total": dt_tot_ms,
            },
        }

    def inspect_paused_frame(
        self,
        frame_1based: int,
        frame_bgr: np.ndarray,
        entities: list[ClusteredEntity],
        jerseys_map: dict[int, tuple[int, float]],
        out_png: Path,
    ) -> dict[str, Any]:
        """On-demand PAUSED_REFINED inspection (Sequential Dual HRNetV2-W48 + 3D PnLCalib LM polish)."""
        t0 = time.perf_counter()
        h_img, w_img = frame_bgr.shape[:2]
        actor_boxes = [e.bbox_xyxy for e in entities if e.role != "ball"]

        refined_cal = PitchCalibrator(
            PitchCalibratorConfig(
                mode="w48_refined",
                w32_onnx_path=self.part3_weights_dir / "hrnet_w32_calib_fp16.onnx",
                w48_kp_onnx_path=self.part3_weights_dir / "hrnetv2_w48_kp_teacher_fp16.onnx",
                w48_lines_onnx_path=self.part3_weights_dir / "hrnetv2_w48_lines_teacher_fp16.onnx",
                use_gpu=True,
                keyframe_interval=1,
                enable_pnlcalib_polish=True,
                sequential_w48_vram_saving=True,
            )
        )
        calib_ref = refined_cal.calibrate_frame(frame_bgr, actor_bboxes=actor_boxes)
        vram_peak_paused = query_nvidia_vram_mb()

        snap_mapper = TacticalMapper2D(TacticalMapperConfig(fps=self.fps))
        h_ref = np.asarray(calib_ref.homography_img_to_pitch, dtype=np.float64)
        tac_ref = snap_mapper.map_frame(
            match_id=self.video_name,
            frame_id=frame_1based - 1,
            timestamp_ms=(frame_1based - 1) * (1000.0 / max(self.fps, 1.0)),
            entities=entities,
            smoothed_h_img_to_pitch=h_ref,
            calib_result=calib_ref,
            image_width=w_img,
            image_height=h_img,
            mode="PAUSED_REFINED",
            cut_detected=False,
        )
        attach_jerseys_to_tactical(tac_ref, jerseys_map)

        overlay = self.vis.render_coach_dashboard(frame_bgr, tac_ref, calib=calib_ref, fps=0.0, out_w=1920, out_h=720)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_png), overlay)

        del refined_cal
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "frame_1based": frame_1based,
            "calib_status": calib_ref.calibration_status,
            "reproj_px": round(float(calib_ref.reprojection_error_pixels), 3),
            "radial_k1": round(float(calib_ref.radial_k1), 5),
            "pnlcalib_status": calib_ref.pnlcalib_status,
            "pnlcalib_ms": round(float(calib_ref.pnlcalib_ms), 1),
            "latency_ms": round(dt_ms, 1),
            "vram_used_mb_during_pause": vram_peak_paused,
            "snapshot_png": str(out_png),
        }


def run_offline_batch_mode(args: argparse.Namespace) -> None:
    """A10: Single-process sequential post-match engine (Stage 1 -> Stage 2+GTA -> Part 3 -> PARSeq -> Finalize).

    Eliminates 4x Docker container startup and intermediate JSON disk serialization while bounding peak VRAM
    strictly via explicit model unload + torch.cuda.empty_cache() between stages.
    """
    src = Path(args.source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_name, img_id_map, fps = discover_image_ids(src, args.labels_json or None)
    logging.getLogger("ultralytics").setLevel(logging.ERROR)

    t_all0 = time.perf_counter()
    timings: dict[str, float] = {}
    vram_peaks: dict[str, float | None] = {}

    # === STAGE 1: YOLO26s (in-memory detections, then unload) ===
    t0 = time.perf_counter()
    yolo = YOLO("/app/models/ft_run3_s3_blur.pt")
    use_half = torch.cuda.is_available()
    det_by_f1: dict[int, list[dict[str, Any]]] = {}
    img_w = img_h = 0
    buf: list[tuple[int, np.ndarray]] = []
    n_frames = 0

    def _flush_yolo() -> None:
        res_list = yolo.predict([im for _, im in buf], imgsz=args.imgsz, conf=0.1, half=use_half, verbose=False)
        for (f1, _), r in zip(buf, res_list):
            b = r.boxes
            det_by_f1[f1] = [
                {"bbox": [round(float(v), 1) for v in xyxy], "conf": round(float(c), 3), "cls": int(k)}
                for xyxy, c, k in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())
            ]
        buf.clear()

    for f1, fr in iter_frames_prefetched(src, max_frames=args.max_frames, prefetch_size=2):
        if img_w == 0:
            img_h, img_w = fr.shape[:2]
        n_frames = f1
        buf.append((f1, fr))
        if len(buf) >= 2:
            _flush_yolo()
    if buf:
        _flush_yolo()
    vram_peaks["stage1_yolo_mb"] = query_nvidia_vram_mb()
    del yolo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    timings["stage1_yolo_s"] = round(time.perf_counter() - t0, 2)
    print(f"[OFFLINE_BATCH] Stage 1 YOLO26s: {n_frames}f in {timings['stage1_yolo_s']}s", flush=True)

    # === STAGE 2: OSNet ORT-GPU FP16 (A1/A2) + Deep-EIoU + CMC + Cross-Chunk GTA (A8) + BallTracker ===
    t0 = time.perf_counter()
    embedder = OSNetEmbedder("/app/tracker_service/checkpoints/osnet_soccernet/best_model.pth", batch_size=64, use_fp16=True)
    trk_args = SimpleNamespace(
        track_high_thresh=0.6, track_low_thresh=0.1, new_track_thresh=0.7,
        track_buffer=max(30, int(round(2.4 * 30.0))), match_thresh=0.8, min_box_area=10,
        with_reid=True, proximity_thresh=0.5, appearance_thresh=0.25, use_cmc=True,
    )
    tracker = Deep_EIoU(trk_args, frame_rate=int(round(fps)))
    ball_trk = BallTracker(gate=80, grow=15, max_miss=10, max_speed=150, init_conf=0.35, match_conf=0.15, img_w=img_w, fps=fps)

    chunk_tracklets: dict[int, Tracklet] = {}
    chunk_dets: list[np.ndarray] = []
    chunk_roles: list[np.ndarray] = []
    next_gid = 1
    prev_exits: list[dict[str, Any]] = []
    final_objs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    ball_raw: dict[int, tuple] = {}

    def _flush_gta() -> None:
        nonlocal chunk_tracklets, chunk_dets, chunk_roles, next_gid, prev_exits
        if not chunk_tracklets:
            chunk_dets, chunk_roles = [], []
            return
        refined = _refine_chunk_gta(chunk_tracklets, chunk_dets, chunk_roles, img_w, img_h, use_id_cap=False, max_merge_dist=0.45)
        info = build_box_info(chunk_dets, chunk_roles, img_w, img_h)
        entries = []
        for ltid in sorted(refined.keys()):
            tk = refined[ltid]
            feats = np.asarray(tk.features, dtype=np.float32)
            mf = feats.mean(axis=0) if len(feats) else np.zeros(512, dtype=np.float32)
            nm = float(np.linalg.norm(mf))
            if nm > 1e-6:
                mf = mf / nm
            entries.append({
                "ltid": ltid, "start": int(tk.times[0]), "end": int(tk.times[-1]),
                "first_bb": tk.bboxes[0], "last_bb": tk.bboxes[-1], "role": int(tracklet_role(tk, info)), "emb": mf,
            })
        remap_l: dict[int, int] = {}
        if prev_exits and entries:
            from scipy.optimize import linear_sum_assignment
            max_gap = max(25, int(round(3.0 * fps)))
            cost = np.full((len(prev_exits), len(entries)), 1e6, dtype=np.float64)
            for i, ex in enumerate(prev_exits):
                for j, en in enumerate(entries):
                    gap = en["start"] - ex["end"]
                    if gap <= 0 or gap > max_gap or ex["role"] != en["role"]:
                        continue
                    cd = float(1.0 - np.dot(ex["emb"], en["emb"]))
                    if cd <= 0.55:
                        cost[i, j] = cd
            ri, ci = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                if cost[r, c] <= 0.55:
                    remap_l[entries[c]["ltid"]] = int(prev_exits[r]["gid"])
        new_exits = []
        for en in entries:
            gid = remap_l.get(en["ltid"], next_gid)
            if en["ltid"] not in remap_l:
                next_gid += 1
            tk = refined[en["ltid"]]
            for fn, sc, bb in zip(tk.times, tk.scores, tk.bboxes):
                x, y, wb, hb = bb
                final_objs[int(fn)].append({
                    "track_id": gid, "bbox": [round(float(x), 1), round(float(y), 1), round(float(x + wb), 1), round(float(y + hb), 1)],
                    "conf": round(float(sc), 3), "cls": en["role"],
                })
            new_exits.append({"gid": gid, "end": en["end"], "last_bb": en["last_bb"], "role": en["role"], "emb": en["emb"]})
        prev_exits = new_exits
        chunk_tracklets, chunk_dets, chunk_roles = {}, [], []

    for f1, fr in iter_frames_prefetched(src, max_frames=args.max_frames, prefetch_size=2):
        p_boxes, p_roles, b_cands = [], [], []
        for det in det_by_f1.get(f1, []):
            k = int(det["cls"])
            x1, y1, x2, y2 = det["bbox"]
            if k == 3:
                b_cands.append((0.5 * (x1 + x2), 0.5 * (y1 + y2), float(det["conf"]), max(1.0, x2 - x1), max(1.0, y2 - y1)))
            elif k in (0, 1, 2):
                p_boxes.append([x1, y1, x2, y2, float(det["conf"])])
                p_roles.append(k)
        dets_arr = np.asarray(p_boxes, dtype=np.float32).reshape(-1, 5)
        roles_arr = np.asarray(p_roles, dtype=np.int32).reshape(-1)
        embs = extract_embeddings_high_conf_only(embedder, fr, dets_arr, min_conf=0.6)
        targets = tracker.update(dets_arr, embs, img_bgr=fr, cls_ids=roles_arr)
        ball_raw[f1] = ball_trk.step(b_cands, cmc_matrix=tracker.last_cmc_matrix)
        chunk_dets.append(dets_arr)
        chunk_roles.append(roles_arr)
        for t in targets:
            if not t.is_activated:
                continue
            tlwh = t.tlwh
            if tlwh[2] * tlwh[3] <= 10:
                continue
            tid = int(t.track_id)
            feat = t.curr_feat if t.curr_feat is not None else t.smooth_feat
            if feat is None:
                feat = np.zeros(512, dtype=np.float32)
            if tid not in chunk_tracklets:
                chunk_tracklets[tid] = Tracklet(tid, [f1], [float(t.score)], [tlwh.tolist()], feats=[feat.astype(np.float32)], roles=[int(t.cls_id)])
            else:
                chunk_tracklets[tid].append_det(f1, float(t.score), tlwh.tolist(), role=int(t.cls_id))
                chunk_tracklets[tid].append_feat(feat.astype(np.float32))
        if f1 % 750 == 0:
            _flush_gta()
    _flush_gta()
    for f1, bval in ball_raw.items():
        bx, by, bw, bh, bconf, bstate, _ = bval
        if bstate == "detected" and bx is not None:
            final_objs[f1].append({
                "track_id": BALL_TRACK_ID,
                "bbox": [round(float(bx - 0.5 * bw), 1), round(float(by - 0.5 * bh), 1), round(float(bx + 0.5 * bw), 1), round(float(by + 0.5 * bh), 1)],
                "conf": round(float(bconf), 3), "cls": 3, "state": bstate,
            })
    vram_peaks["stage2_tracker_mb"] = query_nvidia_vram_mb()
    del embedder, tracker
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    timings["stage2_tracker_gta_s"] = round(time.perf_counter() - t0, 2)
    print(f"[OFFLINE_BATCH] Stage 2 OSNet+Deep-EIoU+GTA: {timings['stage2_tracker_gta_s']}s", flush=True)

    # === STAGE 3-5: Part 3 (W32 LIVE or Dual W48 + A6 Zero-Phase) -> teams.json, then unload ===
    t0 = time.perf_counter()
    p3_mode = "OFFLINE_EVAL" if args.offline_w48 else "LIVE"
    pipe = Module1Part3Pipeline(
        PipelineConfig(
            mode=p3_mode, weights_dir="/workspace/weights", use_gpu=True, fps=fps,
            live_keyframe_interval=1 if args.offline_w48 else args.k_interval,
            offline_use_w48=args.offline_w48, sequential_w48_vram_saving=False,
        )
    )
    per_frame_entities: list[list[ClusteredEntity]] = []
    per_frame_records: list[dict[str, Any]] = []
    track_pitch_x: dict[int, list[float]] = defaultdict(list)
    raw_hs, calib_results, calib_statuses, cut_flags = [], [], [], []
    for f1, fr in iter_frames_prefetched(src, max_frames=args.max_frames, prefetch_size=2):
        tracks_in = []
        for o in final_objs.get(f1, []):
            x1, y1, x2, y2 = o["bbox"]
            k = int(o["cls"])
            bc = (0.5 * (x1 + x2), 0.5 * (y1 + y2)) if k == 3 else (0.5 * (x1 + x2), y2)
            tracks_in.append(TrackInput(
                global_track_id=int(o["track_id"]), class_name=CLS_INT_TO_NAME.get(k, "player"),  # type: ignore[arg-type]
                bbox_xyxy=(x1, y1, x2, y2), bottom_center_pixel=bc, detection_confidence=float(o["conf"]),
            ))
        art = pipe.process_frame(fr, tracks_in, match_id=clip_name, frame_id=f1 - 1, timestamp_ms=(f1 - 1) * (1000.0 / max(fps, 1.0)))
        per_frame_entities.append(art.entities)
        for a in art.tactical.actors_2d:
            if a.visibility == "visible":
                track_pitch_x[a.global_track_id].append(a.pitch_x_meters)
        raw_hs.append(np.asarray(art.calibration.homography_img_to_pitch, dtype=np.float64))
        calib_results.append(art.calibration)
        calib_statuses.append(art.calibration.calibration_status)
        cut_flags.append(art.smoother_info.cut_detected)
        per_frame_records.append({
            "frame_1based": f1, "image_id": img_id_map.get(f1, f"{clip_name}_{f1:06d}"),
            "calib_status": art.calibration.calibration_status, "reproj_px": float(art.calibration.reprojection_error_pixels),
            "coasting_frames": int(art.calibration.coasting_frames), "latency_ms": round(float(art.latency_ms), 2),
            "tactical": art.tactical,
        })
    final_side_map = pipe.team_classifier.finalize_sides_offline(per_frame_entities, image_width=img_w)
    teams_payload = export_teams_json(clip_name, per_frame_entities, out_dir / "teams.json", final_side_map=final_side_map, track_pitch_x=track_pitch_x)

    if args.offline_w48 and len(raw_hs) > 1:
        zp_hs = smooth_sequence_zero_phase(raw_hs, image_width=img_w, image_height=img_h, calib_statuses=calib_statuses, cut_flags=cut_flags)
        zp_mapper = TacticalMapper2D(TacticalMapperConfig(fps=fps))
        for ents, h_zp, c_res, is_cut, rec in zip(per_frame_entities, zp_hs, calib_results, cut_flags, per_frame_records):
            old_t: FrameTacticalOutput = rec["tactical"]
            rec["tactical"] = zp_mapper.map_frame(old_t.match_id, old_t.frame_id, old_t.timestamp_ms, ents, h_zp, c_res, img_w, img_h, "OFFLINE_EVAL", is_cut)
    vram_peaks["stage3_part3_mb"] = query_nvidia_vram_mb()
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    timings["stage3_part3_s"] = round(time.perf_counter() - t0, 2)
    print(f"[OFFLINE_BATCH] Stage 3-5 Part 3 ({p3_mode}): {timings['stage3_part3_s']}s", flush=True)

    # === STAGE 3.5: FP16 PARSeq with finalized teams.json + Stage 1 raw occlusion check ===
    t0 = time.perf_counter()
    jreader = OnlineParseqJerseyReader(video_name=clip_name, stride=args.jersey_stride, stride_phase=0, use_fp16=True)
    for f1, fr in iter_frames_prefetched(src, max_frames=args.max_frames, prefetch_size=2):
        raw_nb = [tuple(d["bbox"]) for d in det_by_f1.get(f1, []) if int(d["cls"]) != 3]
        jreader.step(f1, fr, per_frame_entities[f1 - 1], raw_nonball_boxes=raw_nb)
    jerseys_payload = jreader.export_jerseys_json(teams_payload["teams"])
    (out_dir / "jerseys.json").write_text(json.dumps(jerseys_payload, indent=1), encoding="utf-8")
    vram_peaks["stage4_parseq_mb"] = query_nvidia_vram_mb()
    del jreader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    timings["stage4_parseq_s"] = round(time.perf_counter() - t0, 2)
    print(f"[OFFLINE_BATCH] Stage 3.5 PARSeq FP16: {timings['stage4_parseq_s']}s", flush=True)

    # === STAGE 5: CPU Finalize ===
    t0 = time.perf_counter()
    tracks_payload = {"video": clip_name, "width": img_w, "height": img_h, "fps": fps, "frames": [{"frame": f, "objects": final_objs.get(f, [])} for f in range(1, n_frames + 1)]}
    (out_dir / "tracks.json").write_text(json.dumps(tracks_payload), encoding="utf-8")
    final_j_map = {int(k): (int(v["jersey"]), float(v["conf"])) for k, v in jerseys_payload["jerseys"].items() if int(v["jersey"]) >= 0}
    sngs_preds = []
    with (out_dir / "part3_raw.jsonl").open("w", encoding="utf-8") as f_raw, (out_dir / "c6.jsonl").open("w", encoding="utf-8") as f_c6, (out_dir / "module3.jsonl").open("w", encoding="utf-8") as f_m3:
        for ents, rec in zip(per_frame_entities, per_frame_records):
            ent_by_tid = {e.global_track_id: e for e in ents if e.role != "ball"}
            tac: FrameTacticalOutput = rec["tactical"]
            for a in tac.actors_2d:
                e = ent_by_tid.get(a.global_track_id)
                if e is not None:
                    if e.team_id in ("team_A", "team_B", "neutral"):
                        a.team_id = e.team_id  # type: ignore[assignment]
                    a.side_label = e.side_label
            attach_jerseys_to_tactical(tac, final_j_map)
            f_raw.write(json.dumps({**{k: v for k, v in rec.items() if k != "tactical"}, "tactical": tac.model_dump()}) + "\n")
            f_c6.write(json.dumps(to_stage5_contract_c6(tac)) + "\n")
            f_m3.write(json.dumps(to_module3_tactical_payload(tac)) + "\n")
            sngs_preds.extend(to_sngamestate_frame_dict(tac, image_id=rec["image_id"]))
    (out_dir / "sngamestate.json").write_text(json.dumps({"predictions": sngs_preds}), encoding="utf-8")
    timings["stage5_finalize_s"] = round(time.perf_counter() - t0, 2)
    timings["total_wall_s"] = round(time.perf_counter() - t_all0, 2)

    summary = {
        "mode": f"OFFLINE_BATCH_{p3_mode}", "clip": clip_name, "frames": n_frames,
        "timings_s": timings, "vram_peaks_mb": vram_peaks,
        "jerseys_readable": len(final_j_map), "sngamestate_preds": len(sngs_preds),
    }
    (out_dir / "offline_batch_profile.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OFFLINE_BATCH_DONE] {json.dumps(summary)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Single-Container Module 1 Engine (LIVE + OFFLINE_BATCH + PAUSED_REFINED).")
    ap.add_argument("--source", required=True, help="Video file (.mp4) or image folder (img1/).")
    ap.add_argument("--out-dir", required=True, help="Output directory for unified artifacts.")
    ap.add_argument("--mode", choices=("LIVE", "OFFLINE_BATCH"), default="LIVE")
    ap.add_argument("--offline-w48", action="store_true", default=False, help="Use Dual HRNetV2-W48 + A6 ZP in OFFLINE_BATCH.")
    ap.add_argument("--labels-json", default="", help="Optional Labels-GameState.json for SN-GSR image_id.")
    ap.add_argument("--imgsz", type=int, default=1536)
    ap.add_argument("--k-interval", type=int, default=3)
    ap.add_argument("--adaptive-keyframe", action="store_true", default=False)
    ap.add_argument("--jersey-stride", type=int, default=3)
    ap.add_argument("--no-jersey", action="store_true", default=False)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--pause-frames", default="", help="Comma-separated 1-based frames for PAUSED_REFINED snapshots.")
    ap.add_argument("--render-video", default="", help="Optional MP4 path to render async Coach Dashboard video.")
    ap.add_argument("--render-frames", type=int, default=250)
    args = ap.parse_args()

    if args.mode == "OFFLINE_BATCH":
        run_offline_batch_mode(args)
        return

    src = Path(args.source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pause_set = {int(x.strip()) for x in args.pause_frames.split(",") if x.strip().isdigit()}

    clip_name, img_id_map, fps = discover_image_ids(src, args.labels_json or None)
    # Peek resolution for A7 BallTracker normalization
    peek_w = 1920
    if src.is_dir():
        imgs = sorted(f for f in src.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if imgs:
            im0 = cv2.imread(str(imgs[0]))
            if im0 is not None:
                peek_w = im0.shape[1]
    else:
        cap0 = cv2.VideoCapture(str(src))
        w0 = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
        if w0 > 0:
            peek_w = w0
        cap0.release()

    engine = UnifiedModule1Engine(
        video_name=clip_name,
        fps=fps,
        img_w=peek_w,
        det_imgsz=args.imgsz,
        k_interval=args.k_interval,
        adaptive_keyframe=args.adaptive_keyframe,
        jersey_stride=args.jersey_stride,
        enable_jersey=not args.no_jersey,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    vram_after_load_mb = query_nvidia_vram_mb()

    per_frame_entities: list[list[ClusteredEntity]] = []
    per_frame_records: list[dict[str, Any]] = []
    tracks_frames: list[dict[str, Any]] = []
    track_pitch_x: dict[int, list[float]] = defaultdict(list)
    paused_reports: list[dict[str, Any]] = []
    stage_ms = defaultdict(list)

    async_writer: _AsyncDashboardWriter | None = (
        _AsyncDashboardWriter(args.render_video, fps=fps, vis=engine.vis, max_queue=4)
        if args.render_video and args.render_frames > 0
        else None
    )
    enqueued_render = 0
    img_w = img_h = 0
    peak_nvidia_live_mb = vram_after_load_mb or 0.0

    t_wall0 = time.perf_counter()
    try:
        for f1, frame_bgr in iter_frames_prefetched(src, max_frames=args.max_frames, prefetch_size=2):
            if img_w == 0:
                img_h, img_w = frame_bgr.shape[:2]

            step_out = engine.process_live_frame(f1, frame_bgr)
            art = step_out["artifacts"]
            tms = step_out["timings_ms"]
            if f1 > 2:
                for k, v in tms.items():
                    stage_ms[k].append(v)

            if f1 in (10, 100, 300, 600):
                cur_v = query_nvidia_vram_mb()
                if cur_v is not None:
                    peak_nvidia_live_mb = max(peak_nvidia_live_mb, cur_v)

            per_frame_entities.append(art.entities)
            for a in art.tactical.actors_2d:
                if a.visibility == "visible":
                    track_pitch_x[int(a.global_track_id)].append(float(a.pitch_x_meters))

            tracks_frames.append({"frame": f1, "objects": step_out["raw_track_objs"]})
            per_frame_records.append(
                {
                    "frame_1based": f1,
                    "image_id": img_id_map.get(f1, f"{clip_name}_{f1:06d}"),
                    "calib_status": art.calibration.calibration_status,
                    "reproj_px": float(art.calibration.reprojection_error_pixels),
                    "coasting_frames": int(art.calibration.coasting_frames),
                    "latency_ms": round(float(tms["total"]), 2),
                    "tactical": art.tactical,
                }
            )

            # A4: Async non-blocking Coach Dashboard render & MP4 write!
            if async_writer is not None and enqueued_render < args.render_frames:
                fps_now = 1000.0 / max(tms["total"], 1.0)
                async_writer.enqueue(frame_bgr, art.tactical, art.calibration, fps_now)
                enqueued_render += 1

            if f1 in pause_set:
                live_j = engine.jersey_reader._live_map if engine.jersey_reader is not None else {}
                snap_png = out_dir / f"paused_refined_f{f1:04d}.png"
                p_info = engine.inspect_paused_frame(f1, frame_bgr, art.entities, live_j, snap_png)
                paused_reports.append(p_info)
                print(f"[PAUSED_REFINED] f={f1} -> {p_info}", flush=True)
    finally:
        rendered = async_writer.close() if async_writer is not None else 0

    wall_s = time.perf_counter() - t_wall0
    torch_peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1) if torch.cuda.is_available() else 0.0
    )
    torch_peak_res_mb = (
        round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 1) if torch.cuda.is_available() else 0.0
    )

    final_side_map = engine.part3.team_classifier.finalize_sides_offline(per_frame_entities, image_width=img_w)
    teams_payload = export_teams_json(
        video_name=clip_name,
        per_frame_entities=per_frame_entities,
        out_path=out_dir / "teams.json",
        final_side_map=final_side_map,
        track_pitch_x=track_pitch_x,
    )
    jerseys_payload = (
        engine.jersey_reader.export_jerseys_json(teams_payload["teams"])
        if engine.jersey_reader is not None
        else {"video": clip_name, "jerseys": {}}
    )
    (out_dir / "jerseys.json").write_text(json.dumps(jerseys_payload, indent=1), encoding="utf-8")
    (out_dir / "tracks.json").write_text(
        json.dumps({"video": clip_name, "width": img_w, "height": img_h, "fps": fps, "frames": tracks_frames}),
        encoding="utf-8",
    )

    final_j_map = {
        int(k): (int(v["jersey"]), float(v["conf"]))
        for k, v in jerseys_payload["jerseys"].items()
        if int(v["jersey"]) >= 0
    }
    sngs_preds: list[dict[str, Any]] = []
    with (
        (out_dir / "part3_raw.jsonl").open("w", encoding="utf-8") as f_raw,
        (out_dir / "c6.jsonl").open("w", encoding="utf-8") as f_c6,
        (out_dir / "module3.jsonl").open("w", encoding="utf-8") as f_m3,
    ):
        for ents, rec in zip(per_frame_entities, per_frame_records):
            ent_by_tid = {e.global_track_id: e for e in ents if e.role != "ball"}
            tac: FrameTacticalOutput = rec["tactical"]
            for a in tac.actors_2d:
                e = ent_by_tid.get(a.global_track_id)
                if e is not None:
                    if e.team_id in ("team_A", "team_B", "neutral"):
                        a.team_id = e.team_id  # type: ignore[assignment]
                    a.side_label = e.side_label
            attach_jerseys_to_tactical(tac, final_j_map)
            f_raw.write(
                json.dumps(
                    {
                        "frame_1based": rec["frame_1based"],
                        "image_id": rec["image_id"],
                        "calib_status": rec["calib_status"],
                        "reproj_px": rec["reproj_px"],
                        "coasting_frames": rec["coasting_frames"],
                        "latency_ms": rec["latency_ms"],
                        "tactical": tac.model_dump(),
                    }
                )
                + "\n"
            )
            f_c6.write(json.dumps(to_stage5_contract_c6(tac)) + "\n")
            f_m3.write(json.dumps(to_module3_tactical_payload(tac)) + "\n")
            sngs_preds.extend(to_sngamestate_frame_dict(tac, image_id=rec["image_id"]))

    (out_dir / "sngamestate.json").write_text(json.dumps({"predictions": sngs_preds}), encoding="utf-8")

    avg_tot = float(np.mean(stage_ms["total"])) if stage_ms["total"] else 0.0
    p95_tot = float(np.percentile(stage_ms["total"], 95)) if stage_ms["total"] else 0.0
    profile = {
        "clip": clip_name,
        "frames": len(per_frame_records),
        "wall_sec": round(wall_s, 2),
        "steady_stage_ms": {k: round(float(np.mean(v)), 2) for k, v in stage_ms.items()},
        "steady_p95_total_ms": round(p95_tot, 2),
        "steady_fps": round(1000.0 / max(avg_tot, 1e-3), 2),
        "torch_peak_alloc_mb": torch_peak_alloc_mb,
        "torch_peak_reserved_mb": torch_peak_res_mb,
        "nvidia_vram_after_load_mb": vram_after_load_mb,
        "nvidia_vram_peak_live_mb": peak_nvidia_live_mb,
        "jerseys_readable": len(final_j_map),
        "parseq_crops_evaluated": engine.jersey_reader.crops_evaluated if engine.jersey_reader else 0,
        "parseq_crops_skipped_settled": engine.jersey_reader.crops_skipped_settled if engine.jersey_reader else 0,
        "retired_gallery_relinks": engine.retired_gallery.relink_count,
        "sngamestate_preds": len(sngs_preds),
        "rendered_frames": rendered,
        "paused_refined": paused_reports,
    }
    (out_dir / "unified_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"[UNIFIED_DONE] {json.dumps(profile)}", flush=True)


if __name__ == "__main__":
    main()
