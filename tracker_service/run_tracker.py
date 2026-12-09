"""Production Stage 2 Tracker Service (OSNet-x1.0 + Deep-EIoU + CMC + GTA + BallTracker).

Consumes football-m1's INTERFACES.md `detections.json` + `.mp4` or `img1/` frames and emits
INTERFACES.md-compliant `tracks.json` (1-based frames, xyxy, real conf, cls 0..3, zero
player/ball ID collisions via BALL_TRACK_ID=999999).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

ROOT = Path(__file__).resolve().parent
for sub in ("REID", "GTA", ""):
    p = str(ROOT / sub) if sub else str(ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

from REID.OSnet_code import osnet_x1_0
from tracker.Deep_EIoU import Deep_EIoU
from GTA.Tracklet import Tracklet
from GTA.linking import build_box_info, link, tracklet_role
import GTA.refine_tracklets as gta
from balltrack.Kalman_filter import BallTracker, interpolate_ball_outputs

BALL_TRACK_ID = 999999
ID_CAPS_BY_ROLE = {0: 24, 1: 2, 2: 3}  # 0:player, 1:goalkeeper, 2:referee

_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def iter_source_frames(source: str) -> Iterator[tuple[int, np.ndarray]]:
    """Yield 1-based (frame_num, frame_bgr) streaming O(1) RAM from folder or video."""
    src = Path(source)
    if src.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in exts)
        for idx, fp in enumerate(files, start=1):
            img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read image: {fp}")
            yield idx, img
    else:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {src}")
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                idx += 1
                yield idx, frame
        finally:
            cap.release()


class OSNetEmbedder:
    """Self-contained OSNet-x1.0 ReID extractor with ORT-GPU FP16 Zero-Copy IOBinding & GPU roi_align (A2)."""

    BUCKETS = (4, 8, 16, 24, 32, 64)

    def __init__(
        self,
        ckpt_path: str,
        device: str | None = None,
        batch_size: int = 64,
        use_fp16: bool = True,
        onnx_path: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = int(batch_size)
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self._mean = _MEAN.to(self.device)
        self._std = _STD.to(self.device)
        self._ort_sess = None
        self._ort_out_bufs: dict[int, torch.Tensor] = {}
        self._roi_align = None
        if self.device.type == "cuda":
            try:
                from torchvision.ops import roi_align
                self._roi_align = roi_align
            except Exception:
                self._roi_align = None

        # A2: Prefer pre-exported FP16 ONNX + ORT CUDAExecutionProvider Zero-Copy IOBinding (1.28x faster, 0.999995 parity!)
        cand_onnx = Path(onnx_path) if onnx_path else (Path(ckpt_path).parent / "osnet_x1_0_fp16.onnx")
        if self.use_fp16 and cand_onnx.is_file():
            try:
                import onnxruntime as ort
                if "CUDAExecutionProvider" in ort.get_available_providers():
                    so = ort.SessionOptions()
                    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    self._ort_sess = ort.InferenceSession(
                        str(cand_onnx), sess_options=so, providers=["CUDAExecutionProvider"]
                    )
                    logger.info(f"Loaded OSNet-x1.0 ORT-GPU FP16 IOBinding from {cand_onnx}")
            except Exception as exc:
                logger.warning(f"OSNet ORT-GPU load failed ({exc}), falling back to PyTorch FP16")
                self._ort_sess = None

        self.model = None
        if self._ort_sess is None:
            model = osnet_x1_0(num_classes=1, pretrained=False, loss="softmax")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = ck.get("model_state_dict") or ck.get("state_dict") or ck
            clean_sd = {
                k.replace("module.", ""): v
                for k, v in sd.items()
                if not k.startswith("classifier") and not k.startswith("module.classifier")
            }
            miss, _ = model.load_state_dict(clean_sd, strict=False)
            backbone_miss = [k for k in miss if not k.startswith("classifier")]
            if backbone_miss:
                raise RuntimeError(f"OSNet backbone keys missing from {ckpt_path}: {backbone_miss[:5]}")
            logger.info(
                f"Loaded OSNet-x1.0 PyTorch from {ckpt_path} "
                f"(epoch={ck.get('epoch')}, best_rank1={ck.get('best_rank1')}, fp16={self.use_fp16})"
            )
            self.model = model.eval().to(self.device)

    def _select_bucket(self, n: int) -> int:
        for b in self.BUCKETS:
            if n <= b:
                return b
        return n

    def _crop_gpu_tensor(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: np.ndarray,
        frame_gpu_rgb_01: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return (N, 3, 256, 128) ImageNet-normalized float32 GPU tensor using GPU roi_align when available."""
        n = len(boxes_xyxy)
        h, w = frame_bgr.shape[:2]
        if self._roi_align is not None and self.device.type == "cuda":
            if frame_gpu_rgb_01 is None:
                t_u8 = torch.from_numpy(frame_bgr).to(self.device, non_blocking=False)
                frame_gpu_rgb_01 = torch.flip(t_u8, dims=(2,)).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
            b_arr = np.asarray(boxes_xyxy, dtype=np.float32).copy()
            b_arr[:, 0] = np.clip(b_arr[:, 0], 0.0, max(0.0, w - 1.0))
            b_arr[:, 1] = np.clip(b_arr[:, 1], 0.0, max(0.0, h - 1.0))
            b_arr[:, 2] = np.clip(b_arr[:, 2], b_arr[:, 0] + 1.0, float(w))
            b_arr[:, 3] = np.clip(b_arr[:, 3], b_arr[:, 1] + 1.0, float(h))
            rois = torch.zeros((n, 5), device=self.device, dtype=torch.float32)
            rois[:, 1:] = torch.from_numpy(b_arr).to(self.device)
            x = self._roi_align(frame_gpu_rgb_01, rois, output_size=(256, 128), aligned=True)
            return (x - self._mean) / self._std

        crops_u8 = np.zeros((n, 256, 128, 3), dtype=np.uint8)
        for i in range(n):
            x1, y1, x2, y2 = boxes_xyxy[i]
            ix1 = max(0, min(w - 1, int(np.floor(x1))))
            iy1 = max(0, min(h - 1, int(np.floor(y1))))
            ix2 = max(ix1 + 1, min(w, int(np.ceil(x2))))
            iy2 = max(iy1 + 1, min(h, int(np.ceil(y2))))
            crop = frame_bgr[iy1:iy2, ix1:ix2]
            if crop.size > 0:
                cv2.resize(crop, (128, 256), dst=crops_u8[i], interpolation=cv2.INTER_LINEAR)
        t_u8 = torch.from_numpy(crops_u8).to(self.device, non_blocking=False)
        x = torch.flip(t_u8, dims=(3,)).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        return (x - self._mean) / self._std

    @torch.inference_mode()
    def extract(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: np.ndarray,
        frame_gpu_rgb_01: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Extract (N, 512) L2-normalized float32 embeddings for xyxy boxes on frame_bgr."""
        n = len(boxes_xyxy)
        if n == 0:
            return np.zeros((0, 512), dtype=np.float32)

        x_all = self._crop_gpu_tensor(frame_bgr, boxes_xyxy, frame_gpu_rgb_01=frame_gpu_rgb_01)
        out = np.empty((n, 512), dtype=np.float32)

        for start in range(0, n, self.batch_size):
            end = min(n, start + self.batch_size)
            x = x_all[start:end]
            cur_n = end - start

            if self._ort_sess is not None:
                bkt = self._select_bucket(cur_n)
                if bkt > cur_n:
                    x_pad = torch.zeros((bkt, 3, 256, 128), device=self.device, dtype=torch.float16)
                    x_pad[:cur_n] = x.half()
                else:
                    x_pad = x.half().contiguous()
                out_buf = self._ort_out_bufs.get(bkt)
                if out_buf is None:
                    out_buf = torch.empty((bkt, 512), device=self.device, dtype=torch.float16)
                    self._ort_out_bufs[bkt] = out_buf
                io_bind = self._ort_sess.io_binding()
                io_bind.bind_input("images", "cuda", 0, np.float16, (bkt, 3, 256, 128), x_pad.data_ptr())
                io_bind.bind_output("embeddings", "cuda", 0, np.float16, (bkt, 512), out_buf.data_ptr())
                torch.cuda.current_stream().synchronize()
                self._ort_sess.run_with_iobinding(io_bind)
                io_bind.synchronize_outputs()
                raw_feat = torch.nan_to_num(out_buf[:cur_n].float(), nan=0.0, posinf=0.0, neginf=0.0)
                feat = F.normalize(raw_feat, p=2, dim=1, eps=1e-6)
            else:
                assert self.model is not None
                if self.use_fp16:
                    with torch.autocast("cuda", dtype=torch.float16):
                        feat = self.model(x)
                    feat = feat.float()
                else:
                    feat = self.model(x)
                feat = F.normalize(feat, p=2, dim=1)
            out[start:end] = feat.cpu().numpy()
        return out


def extract_embeddings_high_conf_only(
    embedder: OSNetEmbedder,
    frame_bgr: np.ndarray,
    dets_arr: np.ndarray,
    min_conf: float = 0.6,
    frame_gpu_rgb_01: torch.Tensor | None = None,
) -> np.ndarray:
    """A1: Run OSNet strictly on conf >= min_conf boxes; fill [0.1, min_conf) rows with zero-vectors."""
    n = len(dets_arr)
    if n == 0:
        return np.zeros((0, 512), dtype=np.float32)
    embs = np.zeros((n, 512), dtype=np.float32)
    hi_mask = dets_arr[:, 4] >= float(min_conf)
    if np.any(hi_mask):
        embs[hi_mask] = embedder.extract(frame_bgr, dets_arr[hi_mask, :4], frame_gpu_rgb_01=frame_gpu_rgb_01)
    return embs


def _refine_chunk_gta(
    tracklets: dict[int, Tracklet],
    dets_chunk: list[np.ndarray],
    roles_chunk: list[np.ndarray],
    img_w: int,
    img_h: int,
    use_id_cap: bool,
    max_merge_dist: float,
) -> dict[int, Tracklet]:
    """Run GTA Split + Role-Aware Connect (+ optional ID Cap) on one chunk of tracklets."""
    if not tracklets:
        return {}
    info = build_box_info(dets_chunk, roles_chunk, img_w, img_h)
    max_x, max_y = gta.get_spatial_constraints(tracklets, gta.args.spatial_factor)
    tks = gta.split_tracklets(
        tracklets,
        eps=gta.args.eps,
        max_k=gta.args.max_k,
        min_samples=gta.args.min_samples,
        len_thres=gta.args.min_len,
    )
    if not tks:
        return {}
    tks = link(tks, info, gta.args.merge_dist_thres, max_x=max_x, max_y=max_y)
    if use_id_cap and tks:
        tks = link(tks, info, max_merge_dist, caps=ID_CAPS_BY_ROLE, renorm=True)
    return tks


def render_preview_video(
    source: str,
    tracks_data: dict,
    out_mp4: str,
    max_frames: int = 250,
    stats_text: str = "",
) -> None:
    """Render a crisp 1080p tracking preview showing boxes, GTA IDs, roles, and ball trail."""
    w, h = int(tracks_data["width"]), int(tracks_data["height"])
    fps = float(tracks_data.get("fps", 25.0))
    by_frame = {fr["frame"]: fr["objects"] for fr in tracks_data["frames"]}
    role_colors = {
        0: (60, 220, 60),    # player: green
        1: (0, 215, 255),    # goalkeeper: gold
        2: (220, 80, 240),   # referee: magenta
        3: (0, 120, 255),    # ball: bright orange
    }
    role_tag = {0: "", 1: " GK", 2: " REF", 3: " BALL"}

    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (w, h))
    ball_trail: list[tuple[int, int]] = []

    try:
        for fnum, frame in iter_source_frames(source):
            if fnum > max_frames:
                break
            vis = frame.copy()
            objs = by_frame.get(fnum, [])
            n_pl = n_gk = n_rf = 0
            ball_state = "lost"

            for obj in objs:
                x1, y1, x2, y2 = [int(round(v)) for v in obj["bbox"]]
                cls_id = int(obj["cls"])
                tid = int(obj["track_id"])
                conf = float(obj["conf"])
                col = role_colors.get(cls_id, (200, 200, 200))

                if cls_id == 3:
                    ball_state = obj.get("state", "detected")
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    ball_trail.append((cx, cy))
                    if len(ball_trail) > 25:
                        ball_trail.pop(0)
                    cv2.circle(vis, (cx, cy), max(8, (x2 - x1) // 2 + 4), col, 3)
                    cv2.putText(
                        vis,
                        f"BALL {conf:.2f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        col,
                        2,
                        cv2.LINE_AA,
                    )
                else:
                    if cls_id == 0:
                        n_pl += 1
                    elif cls_id == 1:
                        n_gk += 1
                    elif cls_id == 2:
                        n_rf += 1
                    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                    label = f"ID {tid}{role_tag.get(cls_id, '')}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    cv2.rectangle(vis, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), col, -1)
                    cv2.putText(
                        vis,
                        label,
                        (x1 + 3, max(th, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (15, 15, 15),
                        2,
                        cv2.LINE_AA,
                    )

            for i in range(1, len(ball_trail)):
                alpha_t = i / float(len(ball_trail))
                cv2.line(vis, ball_trail[i - 1], ball_trail[i], (0, int(100 + 155 * alpha_t), 255), max(1, int(4 * alpha_t)))

            # Top HUD banner
            cv2.rectangle(vis, (0, 0), (w, 42), (20, 20, 25), -1)
            hud = (
                f"Module 1 Phase 1 E2E (YOLO26s -> OSNet-FP16 -> Deep-EIoU+CMC+GTA) | "
                f"Frame {fnum}/{max_frames} | Players:{n_pl} GK:{n_gk} Ref:{n_rf} Ball:{ball_state}"
            )
            if stats_text:
                hud += f" | {stats_text}"
            cv2.putText(vis, hud, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2, cv2.LINE_AA)
            writer.write(vis)
    finally:
        writer.release()
    logger.info(f"Saved Phase 1 preview video -> {out_mp4}")


def run_tracking_pipeline(args: argparse.Namespace) -> dict:
    t_total0 = time.perf_counter()
    det_payload = json.loads(Path(args.detections).read_text(encoding="utf-8"))
    video_name = det_payload.get("video", Path(args.source).stem)
    img_w = int(det_payload["width"])
    img_h = int(det_payload["height"])
    fps = float(det_payload.get("fps", 25.0))
    det_by_frame = {int(fr["frame"]): fr["detections"] for fr in det_payload["frames"]}
    n_frames_det = len(det_payload["frames"])

    embedder = OSNetEmbedder(args.ckpt, batch_size=args.reid_batch, use_fp16=not args.fp32)
    tracker_args = SimpleNamespace(
        track_high_thresh=0.6,
        track_low_thresh=0.1,
        new_track_thresh=0.7,
        track_buffer=60,
        match_thresh=0.8,
        min_box_area=10,
        with_reid=True,
        proximity_thresh=0.5,
        appearance_thresh=0.25,
        use_cmc=not args.no_cmc,
    )
    tracker = Deep_EIoU(tracker_args, frame_rate=int(round(fps)))
    ball_tracker = BallTracker(
        gate=80,
        grow=15,
        max_miss=10,
        max_speed=150,
        init_conf=args.ball_init_conf,
        match_conf=args.ball_match_conf,
        img_w=img_w,
        fps=fps,
    )

    frame_objs_online: dict[int, list[dict]] = defaultdict(list)
    ball_raw: dict[int, tuple] = {}

    # Chunked GTA accumulators + A8 Cross-Chunk Boundary Stitching summaries
    chunk_tracklets: dict[int, Tracklet] = {}
    chunk_dets: list[np.ndarray] = []
    chunk_roles: list[np.ndarray] = []
    next_global_id = 1
    prev_chunk_exits: list[dict] = []  # [{tid, end_frame, last_tlwh, role, emb}]
    final_frame_objs: dict[int, list[dict]] = defaultdict(list)

    def _flush_chunk() -> None:
        nonlocal chunk_tracklets, chunk_dets, chunk_roles, next_global_id, prev_chunk_exits
        if not chunk_tracklets:
            chunk_dets, chunk_roles = [], []
            return
        refined = _refine_chunk_gta(
            chunk_tracklets,
            chunk_dets,
            chunk_roles,
            img_w=img_w,
            img_h=img_h,
            use_id_cap=(args.id_cap == "on"),
            max_merge_dist=args.max_merge_dist,
        )
        info = build_box_info(chunk_dets, chunk_roles, img_w, img_h)

        # Build chunk-entry descriptors for A8 cross-chunk Hungarian ID stitching
        tids_sorted = sorted(refined.keys())
        cur_entries: list[dict] = []
        for tid in tids_sorted:
            tk = refined[tid]
            role_c = int(tracklet_role(tk, info))
            feats = np.asarray(tk.features, dtype=np.float32)
            mean_f = feats.mean(axis=0) if len(feats) > 0 else np.zeros(512, dtype=np.float32)
            norm = float(np.linalg.norm(mean_f))
            if norm > 1e-6:
                mean_f = mean_f / norm
            cur_entries.append(
                {
                    "local_tid": tid,
                    "start_frame": int(tk.times[0]),
                    "end_frame": int(tk.times[-1]),
                    "first_tlwh": tk.bboxes[0],
                    "last_tlwh": tk.bboxes[-1],
                    "role": role_c,
                    "emb": mean_f,
                }
            )

        local_to_global: dict[int, int] = {}
        if prev_chunk_exits and cur_entries:
            from scipy.optimize import linear_sum_assignment
            max_gap = max(25, int(round(3.0 * fps)))
            max_dx = 0.25 * img_w
            cost = np.full((len(prev_chunk_exits), len(cur_entries)), 1e6, dtype=np.float64)
            for i, ex in enumerate(prev_chunk_exits):
                for j, en in enumerate(cur_entries):
                    gap = en["start_frame"] - ex["end_frame"]
                    if gap <= 0 or gap > max_gap or ex["role"] != en["role"]:
                        continue
                    ex_cx = ex["last_tlwh"][0] + 0.5 * ex["last_tlwh"][2]
                    en_cx = en["first_tlwh"][0] + 0.5 * en["first_tlwh"][2]
                    if abs(en_cx - ex_cx) > max_dx * (1.0 + gap / float(max_gap)):
                        continue
                    cos_dist = float(1.0 - np.dot(ex["emb"], en["emb"]))
                    if cos_dist <= 0.55:
                        cost[i, j] = cos_dist
            r_ind, c_ind = linear_sum_assignment(cost)
            stitched_n = 0
            for r, c in zip(r_ind, c_ind):
                if cost[r, c] <= 0.55:
                    local_to_global[cur_entries[c]["local_tid"]] = int(prev_chunk_exits[r]["tid"])
                    stitched_n += 1
            if stitched_n > 0:
                logger.info(f"A8 Cross-chunk GTA stitched {stitched_n} tracks cleanly across chunk boundary")

        new_exits: list[dict] = []
        for entry in cur_entries:
            ltid = entry["local_tid"]
            if ltid in local_to_global:
                out_tid = local_to_global[ltid]
            else:
                out_tid = next_global_id
                next_global_id += 1
            tk = refined[ltid]
            cls_code = entry["role"]
            for fnum, sc, bb in zip(tk.times, tk.scores, tk.bboxes):
                x, y, w_b, h_b = bb
                final_frame_objs[int(fnum)].append(
                    {
                        "track_id": int(out_tid),
                        "bbox": [round(float(x), 1), round(float(y), 1), round(float(x + w_b), 1), round(float(y + h_b), 1)],
                        "conf": round(float(sc), 3),
                        "cls": int(cls_code),
                    }
                )
            new_exits.append(
                {
                    "tid": out_tid,
                    "end_frame": entry["end_frame"],
                    "last_tlwh": entry["last_tlwh"],
                    "role": cls_code,
                    "emb": entry["emb"],
                }
            )
        prev_chunk_exits = new_exits
        chunk_tracklets = {}
        chunk_dets = []
        chunk_roles = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    frames_seen = 0
    for fnum, frame_bgr in iter_source_frames(args.source):
        if args.max_frames and fnum > args.max_frames:
            break
        frames_seen += 1
        raw_dets = det_by_frame.get(fnum, [])

        p_boxes, p_roles, b_cands = [], [], []
        for det in raw_dets:
            cls_id = int(det["cls"])
            x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
            conf = float(det["conf"])
            if cls_id == 3:
                w_b, h_b = max(1.0, x2 - x1), max(1.0, y2 - y1)
                b_cands.append((0.5 * (x1 + x2), 0.5 * (y1 + y2), conf, w_b, h_b))
            elif cls_id in (0, 1, 2):
                p_boxes.append([x1, y1, x2, y2, conf])
                p_roles.append(cls_id)

        dets_arr = np.asarray(p_boxes, dtype=np.float32).reshape(-1, 5)
        roles_arr = np.asarray(p_roles, dtype=np.int32).reshape(-1)
        # A1: Extract OSNet embeddings strictly on conf >= 0.6 boxes (zero wasted compute on Pass 2 low-conf boxes!)
        embs = extract_embeddings_high_conf_only(
            embedder, frame_bgr, dets_arr, min_conf=tracker_args.track_high_thresh
        )

        online_targets = tracker.update(dets_arr, embs, img_bgr=frame_bgr, cls_ids=roles_arr)
        cmc_m = tracker.last_cmc_matrix if args.ball_use_cmc else None
        ball_raw[fnum] = ball_tracker.step(b_cands, cmc_matrix=cmc_m)

        if args.mode == "offline":
            chunk_dets.append(dets_arr)
            chunk_roles.append(roles_arr)

        for t in online_targets:
            if args.only_activated and not t.is_activated:
                continue
            tlwh = t.tlwh
            if tlwh[2] * tlwh[3] <= tracker_args.min_box_area:
                continue
            if args.mode == "online":
                x, y, w_b, h_b = tlwh
                frame_objs_online[fnum].append(
                    {
                        "track_id": int(t.track_id),
                        "bbox": [round(float(x), 1), round(float(y), 1), round(float(x + w_b), 1), round(float(y + h_b), 1)],
                        "conf": round(float(t.score), 3),
                        "cls": int(t.cls_id),
                    }
                )
            else:
                tid = int(t.track_id)
                feat = t.curr_feat if t.curr_feat is not None else t.smooth_feat
                if feat is None:
                    feat = np.zeros(512, dtype=np.float32)
                if tid not in chunk_tracklets:
                    chunk_tracklets[tid] = Tracklet(
                        tid, [fnum], [float(t.score)], [tlwh.tolist()], feats=[feat.astype(np.float32)], roles=[int(t.cls_id)]
                    )
                else:
                    chunk_tracklets[tid].append_det(fnum, float(t.score), tlwh.tolist(), role=int(t.cls_id))
                    chunk_tracklets[tid].append_feat(feat.astype(np.float32))

        if args.mode == "offline" and args.chunk_frames > 0 and (frames_seen % args.chunk_frames == 0):
            _flush_chunk()

    if args.mode == "offline":
        _flush_chunk()
        out_by_frame = final_frame_objs
    else:
        out_by_frame = frame_objs_online

    # Attach ball track strictly as BALL_TRACK_ID = 999999 (ZERO collision with players!)
    ball_src = interpolate_ball_outputs(ball_raw, max_gap=args.ball_max_gap) if args.ball_interp == "on" else ball_raw
    ball_det_frames = 0
    ball_interp_frames = 0
    for fnum, bval in ball_src.items():
        bx, by, bw, bh, bconf, bstate, _ = bval
        if bstate == "detected":
            ball_det_frames += 1
        elif bstate == "interpolated":
            ball_interp_frames += 1
        elif bstate == "predicted" and not args.include_predicted_ball:
            continue
        elif bstate == "lost" or bx is None:
            continue
        out_by_frame[int(fnum)].append(
            {
                "track_id": BALL_TRACK_ID,
                "bbox": [
                    round(float(bx - bw * 0.5), 1),
                    round(float(by - bh * 0.5), 1),
                    round(float(bx + bw * 0.5), 1),
                    round(float(by + bh * 0.5), 1),
                ],
                "conf": round(float(bconf), 3),
                "cls": 3,
                "state": bstate,
            }
        )

    # Assemble INTERFACES.md-compliant tracks.json (preserving 1..frames_seen ordering)
    frames_list = []
    collision_count = 0
    unique_tids_by_cls: dict[int, set[int]] = defaultdict(set)
    for fnum in range(1, frames_seen + 1):
        objs = out_by_frame.get(fnum, [])
        seen_tids = set()
        for o in objs:
            tid = o["track_id"]
            if tid in seen_tids:
                collision_count += 1
            seen_tids.add(tid)
            unique_tids_by_cls[o["cls"]].add(tid)
        frames_list.append({"frame": fnum, "objects": objs})

    tracks_data = {
        "video": video_name,
        "width": img_w,
        "height": img_h,
        "fps": fps,
        "frames": frames_list,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(tracks_data), encoding="utf-8")

    dt = time.perf_counter() - t_total0
    peak_alloc = torch.cuda.max_memory_allocated() / 1048576 if torch.cuda.is_available() else 0.0
    peak_res = torch.cuda.max_memory_reserved() / 1048576 if torch.cuda.is_available() else 0.0

    summary = {
        "mode": args.mode,
        "only_activated": args.only_activated,
        "id_cap": args.id_cap,
        "frames": frames_seen,
        "wall_sec": round(dt, 2),
        "fps": round(frames_seen / max(dt, 1e-6), 2),
        "peak_vram_alloc_mb": round(peak_alloc, 1),
        "peak_vram_reserved_mb": round(peak_res, 1),
        "unique_tracks_player": len(unique_tids_by_cls[0]),
        "unique_tracks_gk": len(unique_tids_by_cls[1]),
        "unique_tracks_ref": len(unique_tids_by_cls[2]),
        "ball_detected_frames": ball_det_frames,
        "ball_interp_frames": ball_interp_frames,
        "track_id_collisions": collision_count,
    }
    print(f"[TRACKER_SUMMARY] {json.dumps(summary)}", flush=True)

    if args.preview_video:
        render_preview_video(
            args.source,
            tracks_data,
            args.preview_video,
            max_frames=args.preview_frames,
            stats_text=f"{summary['fps']:.1f} FPS | IDs:{summary['unique_tracks_player']}P/{summary['unique_tracks_gk']}G/{summary['unique_tracks_ref']}R",
        )
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Production Stage 2 Tracker (OSNet + Deep-EIoU + CMC + GTA + BallTracker).")
    p.add_argument("--source", required=True, help="Input .mp4 video or image folder (img1/).")
    p.add_argument("--detections", required=True, help="Path to football-m1 detections.json.")
    p.add_argument("--out", required=True, help="Output path for INTERFACES.md tracks.json.")
    p.add_argument("--ckpt", default=os.environ.get("CKPT_PATH", "/app/checkpoints/osnet_soccernet/best_model.pth"))
    p.add_argument("--mode", choices=("offline", "online"), default="offline")
    p.add_argument("--chunk-frames", type=int, default=750, help="GTA chunk window (0 = full clip).")
    p.add_argument("--only-activated", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--id-cap", choices=("off", "on"), default="off")
    p.add_argument("--max-merge-dist", type=float, default=0.45)
    p.add_argument("--reid-batch", type=int, default=64)
    p.add_argument("--fp32", action="store_true", help="Disable FP16 autocast for OSNet.")
    p.add_argument("--no-cmc", action="store_true", help="Disable ORB-RANSAC CMC.")
    p.add_argument("--ball-init-conf", type=float, default=0.35)
    p.add_argument("--ball-match-conf", type=float, default=0.15)
    p.add_argument("--ball-use-cmc", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ball-interp", choices=("off", "on"), default="off")
    p.add_argument("--ball-max-gap", type=int, default=15)
    p.add_argument("--include-predicted-ball", action="store_true", default=False)
    p.add_argument("--max-frames", type=int, default=0, help="Optional cap for quick tests (0 = all).")
    p.add_argument("--preview-video", default="", help="Optional path to render a tracking preview MP4.")
    p.add_argument("--preview-frames", type=int, default=250)
    return p


if __name__ == "__main__":
    run_tracking_pipeline(build_argparser().parse_args())
