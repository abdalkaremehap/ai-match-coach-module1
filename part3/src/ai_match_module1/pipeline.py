"""End-to-End Module 1 — Part 3 Streaming Pipeline (Stages 3, 4A, 4B & 5).

Wires:
  Stage 3  (TeamAndRoleClassifier)  -> SCHEMA_C4 ClusteredEntity
  Stage 4A (PitchCalibrator)        -> SCHEMA_C5 PitchCalibrationResult (W32 Live / W48 Refined)
  Stage 4B (SL3HomographySmoother)  -> Stabilized H_img_to_pitch + Cut Reset
  Stage 5  (TacticalMapper2D)       -> SCHEMA_C6 + Module 3 + sn-gamestate GS-HOTA

Guarantees:
- Accepts BOTH SCHEMA_C3 ('tracks') and SCHEMA_C4 ('entities') upstream payloads.
- Strict bounded streaming memory (deque(maxlen=10)) — zero full-clip image buffering.
- Explicit LIVE / PAUSED_REFINED / OFFLINE_EVAL execution modes.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ai_match_module1.contracts import (
    ClusteredEntity,
    FrameTacticalOutput,
    PipelineMode,
    PitchCalibrationResult,
    TrackInput,
    parse_tracks_from_contract,
    project_point_homography,
)
from ai_match_module1.homography_smoother import (
    HomographySmootherConfig,
    SL3HomographySmoother,
    SmootherStepInfo,
)
from ai_match_module1.pitch_calibrator import (
    PitchCalibrator,
    PitchCalibratorConfig,
    build_pitch_polygon_mask,
    compute_hsv_hist_fast,
)
from ai_match_module1.tactical_mapper import TacticalMapper2D, TacticalMapperConfig
from ai_match_module1.team_classifier import TeamAndRoleClassifier, TeamClassifierConfig


@dataclass
class PipelineConfig:
    """Unified configuration for Module1Part3Pipeline across all 3 defense modes."""

    mode: PipelineMode = "LIVE"
    weights_dir: str | Path = "weights"
    use_gpu: bool = True
    fps: float = 25.0

    # Stage 3 options
    trust_upstream_role: bool = False
    use_prtreid_onnx: bool = True

    # Stage 4A options
    live_keyframe_interval: int = 3
    adaptive_keyframe: bool = False  # A6: Dynamic k in [1..5] triggered by pan/LK error
    enable_live_k1_cache: bool = True  # A6: One-shot static (K, k1) caching per shot in LIVE
    offline_use_w48: bool = True
    sequential_w48_vram_saving: bool = False  # A10: Load/unload W48-KP & W48-Lines sequentially on tight 4 GB GPUs

    # Stage 4B & Stage 5 sub-configs (optional overrides)
    smoother_cfg: HomographySmootherConfig = field(default_factory=HomographySmootherConfig)
    mapper_cfg: TacticalMapperConfig | None = None


@dataclass
class PipelineFrameArtifacts:
    """Complete per-frame intermediate and final outputs from Module1Part3Pipeline."""

    entities: list[ClusteredEntity]
    calibration: PitchCalibrationResult
    smoother_info: SmootherStepInfo
    tactical: FrameTacticalOutput
    latency_ms: float


class Module1Part3Pipeline:
    """Streaming orchestrator for Module 1 — Part 3 (Stages 3, 4 & 5)."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.cfg = config or PipelineConfig()
        wdir = Path(self.cfg.weights_dir)

        # Stage 3: Team & Role Clustering
        prtreid_onnx = wdir / "prtreid_fp16.onnx"
        prtreid_cfg = wdir / "prtreid_config.json"
        # A9: FPS-normalized refresh interval (0.20s -> 5f @ 25fps, 10f @ 50fps)
        refresh_frames = max(1, int(round(0.20 * max(self.cfg.fps, 1.0)))) if self.cfg.mode == "LIVE" else 1
        self.team_classifier = TeamAndRoleClassifier(
            TeamClassifierConfig(
                onnx_path=prtreid_onnx if (self.cfg.use_prtreid_onnx and prtreid_onnx.is_file()) else None,
                config_json_path=prtreid_cfg if prtreid_cfg.is_file() else None,
                use_gpu=self.cfg.use_gpu,
                trust_upstream_role=self.cfg.trust_upstream_role,
                embed_refresh_interval=refresh_frames,
            )
        )

        # Stage 4A: Pitch Calibration (Zero-Copy ORT IOBinding + GPU Peak Decode on CUDA!)
        w32_path = wdir / "hrnet_w32_calib_fp16.onnx"
        w48_kp_path = wdir / "hrnetv2_w48_kp_teacher_fp16.onnx"
        w48_ln_path = wdir / "hrnetv2_w48_lines_teacher_fp16.onnx"

        if self.cfg.mode == "LIVE":
            # A9: Scale keyframe cadence gracefully on high-FPS (>=45fps) streams
            k_eff = (
                max(1, int(round(self.cfg.live_keyframe_interval * (self.cfg.fps / 25.0))))
                if self.cfg.fps >= 40.0
                else self.cfg.live_keyframe_interval
            )
            cal_cfg = PitchCalibratorConfig(
                mode="w32_live" if w32_path.is_file() else "offline_geometry_only",
                w32_onnx_path=w32_path if w32_path.is_file() else None,
                use_gpu=self.cfg.use_gpu,
                keyframe_interval=k_eff,
                enable_pnlcalib_polish=False,
                enable_live_k1_cache=self.cfg.enable_live_k1_cache,
                adaptive_keyframe=self.cfg.adaptive_keyframe,
            )
        elif self.cfg.mode == "PAUSED_REFINED":
            cal_cfg = PitchCalibratorConfig(
                mode="w48_refined" if w48_kp_path.is_file() else "w32_live",
                w32_onnx_path=w32_path if w32_path.is_file() else None,
                w48_kp_onnx_path=w48_kp_path if w48_kp_path.is_file() else None,
                w48_lines_onnx_path=w48_ln_path if w48_ln_path.is_file() else None,
                use_gpu=self.cfg.use_gpu,
                keyframe_interval=1,
                enable_pnlcalib_polish=True,
                sequential_w48_vram_saving=self.cfg.sequential_w48_vram_saving,
            )
        else:  # OFFLINE_EVAL
            use_w48 = self.cfg.offline_use_w48 and w48_kp_path.is_file()
            cal_cfg = PitchCalibratorConfig(
                mode="w48_refined" if use_w48 else ("w32_live" if w32_path.is_file() else "offline_geometry_only"),
                w32_onnx_path=w32_path if w32_path.is_file() else None,
                w48_kp_onnx_path=w48_kp_path if w48_kp_path.is_file() else None,
                w48_lines_onnx_path=w48_ln_path if w48_ln_path.is_file() else None,
                use_gpu=self.cfg.use_gpu,
                keyframe_interval=1,
                enable_pnlcalib_polish=False,
                sequential_w48_vram_saving=self.cfg.sequential_w48_vram_saving,
            )
        self.calibrator = PitchCalibrator(cal_cfg)

        # Stage 4B: 2nd-Order SL(3) Lie-Algebra Homography Smoother
        self.smoother = SL3HomographySmoother(self.cfg.smoother_cfg)

        # Stage 5: Guarded 2D Tactical Mapper & Formations
        m_cfg = self.cfg.mapper_cfg or TacticalMapperConfig(fps=self.cfg.fps)
        self.mapper = TacticalMapper2D(m_cfg)

        # Strict bounded streaming window (NEVER buffers full video!)
        self.recent_outputs: deque[FrameTacticalOutput] = deque(maxlen=10)
        self._last_h_i2p: np.ndarray | None = None
        self._prev_hist: np.ndarray | None = None

    def reset(self) -> None:
        """Reset all stateful stages for a new clip/match."""
        self.team_classifier.reset()
        self.calibrator.reset()
        self.smoother.reset()
        self.mapper.reset()
        self.recent_outputs.clear()
        self._last_h_i2p = None
        self._prev_hist = None

    def get_last_pitch_mask_small(self, img_w: int, img_h: int, w_ds: int, h_ds: int) -> np.ndarray | None:
        """A6: Build downscaled pitch-polygon mask from last valid H_{t-1} for Stage 2 ORB-CMC reuse."""
        if self._last_h_i2p is None:
            return None
        sx, sy = w_ds / float(max(img_w, 1)), h_ds / float(max(img_h, 1))
        s_inv = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        mask = build_pitch_polygon_mask(self._last_h_i2p @ s_inv, w_ds, h_ds, exclude_bboxes=None, margin_m=2.0)
        if mask is None or int(np.count_nonzero(mask)) < int(0.12 * w_ds * h_ds):
            return None
        return mask

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        tracks: list[TrackInput],
        match_id: str,
        frame_id: int,
        timestamp_ms: float,
        precomputed_gray_480: np.ndarray | None = None,
    ) -> PipelineFrameArtifacts:
        """Run Stages 4A -> 4B -> 3 -> 5 on a single broadcast frame."""
        t0 = time.perf_counter()
        img_h, img_w = frame_bgr.shape[:2]

        # Single shared downscale pyramid (A2): reuses Stage 2's 480x270 grayscale buffer when provided!
        import cv2
        need_lk_gray = (self.cfg.mode == "LIVE" and self.cfg.live_keyframe_interval > 1)
        will_run_neural = self.calibrator.next_frame_is_neural()
        frame_540: np.ndarray | None = None
        frame_lk_gray: np.ndarray | None = precomputed_gray_480 if need_lk_gray else None
        if will_run_neural:
            frame_540 = cv2.resize(frame_bgr, (960, 540), interpolation=cv2.INTER_LINEAR)
            if need_lk_gray and frame_lk_gray is None:
                small_480 = cv2.resize(frame_540, (480, 270), interpolation=cv2.INTER_LINEAR)
                frame_lk_gray = cv2.cvtColor(small_480, cv2.COLOR_BGR2GRAY)
                curr_hist = compute_hsv_hist_fast(small_480)
            else:
                curr_hist = compute_hsv_hist_fast(frame_540)
        elif need_lk_gray:
            if frame_lk_gray is None:
                small_480 = cv2.resize(frame_bgr, (480, 270), interpolation=cv2.INTER_LINEAR)
                frame_lk_gray = cv2.cvtColor(small_480, cv2.COLOR_BGR2GRAY)
                curr_hist = compute_hsv_hist_fast(small_480)
            else:
                curr_hist = compute_hsv_hist_fast(frame_bgr)
        else:
            curr_hist = compute_hsv_hist_fast(frame_bgr)
        bhatt_dist = (
            float(cv2.compareHist(self._prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA))
            if self._prev_hist is not None
            else 0.0
        )
        self._prev_hist = curr_hist

        # 1) Stage 4A: Pitch Calibration (run BEFORE Stage 3 so causal pitch_x is available on frame 0!)
        actor_boxes = [t.bbox_xyxy for t in tracks if t.class_name != "ball"]
        calib_res = self.calibrator.calibrate_frame(
            frame_bgr,
            actor_bboxes=actor_boxes,
            precomputed_bhatt=bhatt_dist,
            frame_540_bgr=frame_540,
            frame_lk_gray=frame_lk_gray,
        )

        # 2) Stage 4B: 2nd-Order SL(3) Homography Stabilization
        # A1 Fix: In PAUSED_REFINED mode (single-frame tactical snapshot), bypass SL(3)
        # temporal blending so polished (H, K, k1) is NEVER overwritten by stale prior frames!
        h_raw = np.asarray(calib_res.homography_img_to_pitch, dtype=np.float64)
        if self.cfg.mode == "PAUSED_REFINED":
            smooth_info = SmootherStepInfo(
                homography_img_to_pitch=h_raw,
                cut_detected=False,
                measurement_accepted=(calib_res.calibration_status != "failed"),
                geodesic_delta_norm=0.0,
                velocity_norm=0.0,
            )
        else:
            smooth_info = self.smoother.update(
                h_raw,
                image_width=img_w,
                image_height=img_h,
                calib_status=calib_res.calibration_status,
                precomputed_bhatt=bhatt_dist,
                coasting_frames=calib_res.coasting_frames,
                num_inliers=len(calib_res.detected_keypoints) if calib_res.coasting_frames == 0 else None,
                reproj_error_px=calib_res.reprojection_error_pixels if calib_res.coasting_frames == 0 else None,
            )
        h_smooth = smooth_info.homography_img_to_pitch
        self._last_h_i2p = h_smooth

        # Quick pre-projection of full 2D (pitch_x, pitch_y) for causal GK side, sideline linesman & center-ref guards (Option 1.1)
        track_pitch_x: dict[int, float] = {}
        track_pitch_xy: dict[int, tuple[float, float]] = {}
        if calib_res.calibration_status != "failed":
            for tr in tracks:
                if tr.class_name == "ball":
                    continue
                bc_x, bc_y = tr.bottom_center_pixel
                pt = project_point_homography(h_smooth, bc_x, bc_y)
                if pt is not None and -10.0 <= pt[0] <= 115.0 and -10.0 <= pt[1] <= 78.0:
                    track_pitch_xy[tr.global_track_id] = (float(pt[0]), float(pt[1]))
                    if -5.0 <= pt[0] <= 110.0:
                        track_pitch_x[tr.global_track_id] = float(pt[0])

        # 3) Stage 3: Team & Role Clustering
        entities = self.team_classifier.classify_frame(
            frame_bgr, tracks, frame_id=frame_id, track_pitch_x=track_pitch_x, track_pitch_xy=track_pitch_xy
        )

        # 4) Stage 5: Guarded 2D Tactical Mapping, Kalman, Ball Coasting & Formations
        tactical = self.mapper.map_frame(
            match_id=match_id,
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            entities=entities,
            smoothed_h_img_to_pitch=h_smooth,
            calib_result=calib_res,
            image_width=img_w,
            image_height=img_h,
            mode=self.cfg.mode,
            cut_detected=smooth_info.cut_detected,
        )
        self.recent_outputs.append(tactical)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineFrameArtifacts(
            entities=entities,
            calibration=calib_res,
            smoother_info=smooth_info,
            tactical=tactical,
            latency_ms=latency_ms,
        )

    def process_contract_payload(
        self,
        frame_bgr: np.ndarray,
        payload: dict[str, Any],
    ) -> PipelineFrameArtifacts:
        """Accept either SCHEMA_C3 ('tracks') or SCHEMA_C4 ('entities') JSON dict directly."""
        video_id, frame_id, timestamp_ms, tracks = parse_tracks_from_contract(payload)
        return self.process_frame(
            frame_bgr=frame_bgr,
            tracks=tracks,
            match_id=video_id,
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
        )
