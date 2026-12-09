"""Stage 4A: Pitch Calibration (Unified HRNetV2-W32 Live + Dual HRNetV2-W48 Refined).

Implements:
- Canonical right-handed FIFA 57-keypoint (Z=0 & Z=-2.44m) and 23-line geometry.
- Dual ONNX FP16 inference modes:
    * 'w32_live'    : Unified HRNetV2-W32 (56.7 MB, ~77 ms on RTX 3050 Ti, single pass).
    * 'w48_refined' : Dual HRNetV2-W48 Teachers (1150 MB ORT arena cap each, 1.76 px med).
- Fast morphological NMS + 3x3 sub-pixel peak decoders & 24-line virtual keypoint bridge.
- Direction-corrected USAC_MAGSAC (H_pitch_to_img @ 3.5 px threshold -> safe invert)
  with NDC condition-number (< 1e4) & convex-hull collinearity guards (Audit B4).
- Pitch-polygon-masked forward-backward Lucas-Kanade optical-flow coasting (Audit U2)
  supporting k-frame live keyframe cadence (k=3 -> ~39 FPS) and dropout recovery.
- PAUSED_REFINED 3D PnLCalib Levenberg-Marquardt polish over Z=0 & Z=-2.44m landmarks
  exposing shared (K, k1) for Stage 5 tactical mapping.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from scipy.optimize import least_squares

from ai_match_module1 import GOAL_HEIGHT_M, PITCH_LENGTH_M, PITCH_WIDTH_M
from ai_match_module1.contracts import (
    CalibrationKeypoint,
    CalibStatus,
    PitchCalibrationResult,
    homography_to_ndc,
    invert_homography_safely,
    project_point_homography,
)

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn.functional as _F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _F = None  # type: ignore[assignment]


# =============================================================================
# Canonical Right-Handed FIFA Geometry (100% synced verbatim with Tasks 2.3 & 2.4)
# +X right [0..105], +Y down [0..68], +Z down (crossbar at Z = -2.44m)
# =============================================================================

# Exact 57 keypoints (0-indexed 0..56; 1-based 1..57 in NBJW / W48 / W32) in FIFA (X, Y, Z)
KP_WORLD_3D: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],       # 0  (1)  TL corner
        [52.5, 0.0, 0.0],      # 1  (2)  Top halfway
        [105.0, 0.0, 0.0],     # 2  (3)  TR corner
        [0.0, 13.84, 0.0],     # 3  (4)  L big-box top on goal line
        [16.5, 13.84, 0.0],    # 4  (5)  L big-box top-right
        [88.5, 13.84, 0.0],    # 5  (6)  R big-box top-left
        [105.0, 13.84, 0.0],   # 6  (7)  R big-box top on goal line
        [0.0, 24.84, 0.0],     # 7  (8)  L small-box top on goal line
        [5.5, 24.84, 0.0],     # 8  (9)  L small-box top-right
        [99.5, 24.84, 0.0],    # 9  (10) R small-box top-left
        [105.0, 24.84, 0.0],   # 10 (11) R small-box top on goal line
        [0.0, 30.34, -2.44],   # 11 (12) L goal far post crossbar (Z=-2.44)
        [0.0, 30.34, 0.0],     # 12 (13) L goal far post base
        [105.0, 30.34, 0.0],   # 13 (14) R goal far post base
        [105.0, 30.34, -2.44], # 14 (15) R goal far post crossbar (Z=-2.44)
        [0.0, 37.66, -2.44],   # 15 (16) L goal near post crossbar (Z=-2.44)
        [0.0, 37.66, 0.0],     # 16 (17) L goal near post base
        [105.0, 37.66, 0.0],   # 17 (18) R goal near post base
        [105.0, 37.66, -2.44], # 18 (19) R goal near post crossbar (Z=-2.44)
        [0.0, 43.16, 0.0],     # 19 (20) L small-box bot on goal line
        [5.5, 43.16, 0.0],     # 20 (21) L small-box bot-right
        [99.5, 43.16, 0.0],    # 21 (22) R small-box bot-left
        [105.0, 43.16, 0.0],   # 22 (23) R small-box bot on goal line
        [0.0, 54.16, 0.0],     # 23 (24) L big-box bot on goal line
        [16.5, 54.16, 0.0],    # 24 (25) L big-box bot-right
        [88.5, 54.16, 0.0],    # 25 (26) R big-box bot-left
        [105.0, 54.16, 0.0],   # 26 (27) R big-box bot on goal line
        [0.0, 68.0, 0.0],      # 27 (28) BL corner
        [52.5, 68.0, 0.0],     # 28 (29) Bot halfway
        [105.0, 68.0, 0.0],    # 29 (30) BR corner
        # Group 1 (30..35): Circle-line intersections
        [16.5, 26.68, 0.0],    # 30 (31) Circle left top ∩ Big rect left main
        [52.5, 24.85, 0.0],    # 31 (32) Circle central top ∩ Middle line
        [88.5, 26.68, 0.0],    # 32 (33) Circle right top ∩ Big rect right main
        [16.5, 41.31, 0.0],    # 33 (34) Circle left bot ∩ Big rect left main
        [52.5, 43.15, 0.0],    # 34 (35) Circle central bot ∩ Middle line
        [88.5, 41.31, 0.0],    # 35 (36) Circle right bot ∩ Big rect right main
        # Group 2 (36..43): Ellipse tangents
        [19.99, 32.29, 0.0],   # 36 (37)
        [43.68, 31.53, 0.0],   # 37 (38)
        [61.31, 31.53, 0.0],   # 38 (39)
        [85.00, 32.29, 0.0],   # 39 (40)
        [19.99, 35.70, 0.0],   # 40 (41)
        [43.68, 36.46, 0.0],   # 41 (42)
        [61.31, 36.46, 0.0],   # 42 (43)
        [85.00, 35.70, 0.0],   # 43 (44)
        # Group 3 (44..56): Penalty spots & circle cardinal/diagonal points
        [11.0, 34.0, 0.0],     # 44 (45) Left penalty spot
        [16.5, 34.0, 0.0],     # 45 (46) Left big-box midpoint
        [20.15, 34.0, 0.0],    # 46 (47) Left arc apex
        [46.03, 27.53, 0.0],   # 47 (48) Center circle NW
        [58.97, 27.53, 0.0],   # 48 (49) Center circle NE
        [43.35, 34.0, 0.0],    # 49 (50) Center circle W
        [52.5, 34.0, 0.0],     # 50 (51) Center spot
        [61.65, 34.0, 0.0],    # 51 (52) Center circle E
        [46.03, 40.47, 0.0],   # 52 (53) Center circle SW
        [58.97, 40.47, 0.0],   # 53 (54) Center circle SE
        [84.85, 34.0, 0.0],    # 54 (55) Right arc apex
        [88.5, 34.0, 0.0],     # 55 (56) Right big-box midpoint
        [94.0, 34.0, 0.0],     # 56 (57) Right penalty spot
    ],
    dtype=np.float64,
)
KP_WORLD_2D: np.ndarray = KP_WORLD_3D[:, :2].copy()
KP_Z0_MASK: np.ndarray = np.abs(KP_WORLD_3D[:, 2]) < 1e-6  # Excludes 1-based 12, 15, 16, 19

LINES_LIST: list[str] = [
    "Big rect. left bottom",
    "Big rect. left main",
    "Big rect. left top",
    "Big rect. right bottom",
    "Big rect. right main",
    "Big rect. right top",
    "Goal left crossbar",
    "Goal left post left",
    "Goal left post right",
    "Goal right crossbar",
    "Goal right post left",
    "Goal right post right",
    "Middle line",
    "Side line bottom",
    "Side line left",
    "Side line right",
    "Side line top",
    "Small rect. left bottom",
    "Small rect. left main",
    "Small rect. left top",
    "Small rect. right bottom",
    "Small rect. right main",
    "Small rect. right top",
]
LINE_NAME_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(LINES_LIST)}

# Exact 30 Group-0 keypoint line-intersection pairs (1-based 1..30)
KP_MAIN_LINE_PAIRS: list[tuple[str, str]] = [
    ("Side line top", "Side line left"),
    ("Side line top", "Middle line"),
    ("Side line right", "Side line top"),
    ("Side line left", "Big rect. left top"),
    ("Big rect. left top", "Big rect. left main"),
    ("Big rect. right top", "Big rect. right main"),
    ("Side line right", "Big rect. right top"),
    ("Side line left", "Small rect. left top"),
    ("Small rect. left top", "Small rect. left main"),
    ("Small rect. right top", "Small rect. right main"),
    ("Side line right", "Small rect. right top"),
    ("Goal left crossbar", "Goal left post right"),
    ("Side line left", "Goal left post right"),
    ("Side line right", "Goal right post left"),
    ("Goal right crossbar", "Goal right post left"),
    ("Goal left crossbar", "Goal left post left"),
    ("Side line left", "Goal left post left"),
    ("Side line right", "Goal right post right"),
    ("Goal right crossbar", "Goal right post right"),
    ("Side line left", "Small rect. left bottom"),
    ("Small rect. left bottom", "Small rect. left main"),
    ("Small rect. right bottom", "Small rect. right main"),
    ("Side line right", "Small rect. right bottom"),
    ("Side line left", "Big rect. left bottom"),
    ("Big rect. left bottom", "Big rect. left main"),
    ("Big rect. right main", "Big rect. right bottom"),
    ("Side line right", "Big rect. right bottom"),
    ("Side line left", "Side line bottom"),
    ("Side line bottom", "Middle line"),
    ("Side line bottom", "Side line right"),
]

# Exact 16 auxiliary virtual intersections (1-based 58..73)
KP_AUX_LINE_PAIRS: list[tuple[str, str]] = [
    ("Small rect. left main", "Side line top"),
    ("Big rect. left main", "Side line top"),
    ("Big rect. right main", "Side line top"),
    ("Small rect. right main", "Side line top"),
    ("Small rect. left main", "Big rect. left top"),
    ("Big rect. right top", "Small rect. right main"),
    ("Small rect. left top", "Big rect. left main"),
    ("Small rect. right top", "Big rect. right main"),
    ("Small rect. left bottom", "Big rect. left main"),
    ("Small rect. right bottom", "Big rect. right main"),
    ("Small rect. left main", "Big rect. left bottom"),
    ("Small rect. right main", "Big rect. right bottom"),
    ("Small rect. left main", "Side line bottom"),
    ("Big rect. left main", "Side line bottom"),
    ("Big rect. right main", "Side line bottom"),
    ("Small rect. right main", "Side line bottom"),
]
KP_AUX_WORLD_2D: np.ndarray = np.array(
    [
        [5.5, 0.0], [16.5, 0.0], [88.5, 0.0], [99.5, 0.0],
        [5.5, 13.84], [99.5, 13.84], [16.5, 24.84], [88.5, 24.84],
        [16.5, 43.16], [88.5, 43.16], [5.5, 54.16], [99.5, 54.16],
        [5.5, 68.0], [16.5, 68.0], [88.5, 68.0], [99.5, 68.0],
    ],
    dtype=np.float64,
)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class PitchCalibratorConfig:
    """Runtime configuration for Stage 4A Pitch Calibration & LK Coasting."""

    mode: Literal["w32_live", "w48_refined", "offline_geometry_only"] = "w32_live"
    w32_onnx_path: str | Path | None = None
    w48_kp_onnx_path: str | Path | None = None
    w48_lines_onnx_path: str | Path | None = None

    use_gpu: bool = True
    w32_gpu_mem_limit_mb: int = 1024
    w48_gpu_mem_limit_mb: int = 1150

    model_w: int = 960
    model_h: int = 540
    kp_threshold: float | None = None      # Auto-resolved by mode (0.1486 for W32 & W48)
    line_threshold: float | None = None    # Auto-resolved by mode (0.22 for W32, 0.388 for W48 — A4)

    # USAC_MAGSAC & NDC degeneracy guards (Audit B4 / A5)
    magsac_reproj_px_at_540p: float = 3.5
    min_inliers_strict: int = 6
    min_inliers_fallback: int = 4
    max_ndc_cond: float = 1e4
    min_hull_area_frac: float = 0.020
    virtual_kp_oob_margin_frac: float = 0.20  # Tightened from 0.50 -> 0.20 (A5)
    virtual_kp_min_sin_theta: float = 0.25    # Reject near-parallel line intersections (<14.5 deg)

    # A10: Optional sequential W48 execution for strict 4 GB VRAM coexistence with Stages 1 & 2
    sequential_w48_vram_saving: bool = False
    use_tensorrt: bool = False

    # Live cadence & pitch-polygon LK coasting (Audit U2)
    keyframe_interval: int = 1  # Set 3 in LIVE_DEFENSE for ~39 FPS
    max_coast_frames: int = 25
    low_conf_coast_threshold: int = 10
    lk_fb_max_err_px: float = 1.5
    lk_min_matches: int = 12
    cut_hist_bhatt_threshold: float = 0.45

    # PAUSED_REFINED 3D PnLCalib Levenberg-Marquardt polish & A6 LIVE static k1 caching / adaptive keyframes
    enable_pnlcalib_polish: bool = False
    enable_live_k1_cache: bool = False
    adaptive_keyframe: bool = False
    adaptive_max_k: int = 4
    adaptive_lk_err_trigger_px: float = 1.2
    adaptive_pan_trigger_m: float = 1.0


# =============================================================================
# Fast Sub-Pixel Decoders & Virtual Keypoint Bridge
# =============================================================================


def decode_keypoints_np(
    hm_kp_57: np.ndarray,
    threshold: float = 0.1486,
    scale_x: float = 2.0,
    scale_y: float = 2.0,
    min_dist: int = 15,
) -> dict[int, dict[str, float]]:
    """Fast exact single-peak decoder for (57, H, W) keypoint heatmaps (~1 ms on CPU).

    Note: The global maximum of each channel is always a strict local maximum of any
    neighborhood, eliminating the expensive 31x31 cv2.dilate sweep (60x faster, bit-exact).
    """
    _ = min_dist  # Kept in signature for backward compatibility
    c_num, h, w = hm_kp_57.shape
    flat = hm_kp_57.reshape(c_num, -1)
    idx_all = np.argmax(flat, axis=1)
    sc_all = flat[np.arange(c_num), idx_all]
    out: dict[int, dict[str, float]] = {}

    for c in np.flatnonzero(sc_all >= threshold):
        sc = float(sc_all[c])
        py, px = divmod(int(idx_all[c]), w)
        dx, dy = 0.0, 0.0
        if 1 <= py < h - 1 and 1 <= px < w - 1:
            patch = hm_kp_57[c, py - 1 : py + 2, px - 1 : px + 2]
            w_sum = float(patch.sum())
            if w_sum > 1e-8:
                dy = float(patch[2, :].sum() - patch[0, :].sum()) / w_sum
                dx = float(patch[:, 2].sum() - patch[:, 0].sum()) / w_sum
        out[int(c) + 1] = {"x": (px + dx) * scale_x, "y": (py + dy) * scale_y, "p": sc}
    return out


def decode_lines_np(
    hm_l_23: np.ndarray,
    threshold: float = 0.28,
    scale_x: float = 2.0,
    scale_y: float = 2.0,
    min_dist: int = 10,
) -> dict[int, dict[str, float]]:
    """Fast exact top-2 peak decoder for (23, H, W) line extremity heatmaps (< 1 ms on CPU)."""
    c_num, h, w = hm_l_23.shape
    flat = hm_l_23.reshape(c_num, -1)
    idx1_all = np.argmax(flat, axis=1)
    sc1_all = flat[np.arange(c_num), idx1_all]
    out: dict[int, dict[str, float]] = {}

    for c in np.flatnonzero(sc1_all >= threshold):
        plane = hm_l_23[c]
        s1 = float(sc1_all[c])
        py1, px1 = divmod(int(idx1_all[c]), w)

        # Suppress neighborhood around peak 1 to find the exact 2nd extremity peak
        masked = plane.copy()
        y0, y1 = max(0, py1 - min_dist), min(h, py1 + min_dist + 1)
        x0, x1 = max(0, px1 - min_dist), min(w, px1 + min_dist + 1)
        masked[y0:y1, x0:x1] = 0.0
        idx2 = int(np.argmax(masked))
        s2 = float(masked.flat[idx2])
        if s2 < threshold:
            continue
        py2, px2 = divmod(idx2, w)

        coords: list[tuple[float, float]] = []
        for py, px in ((py1, px1), (py2, px2)):
            dx, dy = 0.0, 0.0
            if 1 <= py < h - 1 and 1 <= px < w - 1:
                patch = plane[py - 1 : py + 2, px - 1 : px + 2]
                w_sum = float(patch.sum())
                if w_sum > 1e-8:
                    dy = float(patch[2, :].sum() - patch[0, :].sum()) / w_sum
                    dx = float(patch[:, 2].sum() - patch[:, 0].sum()) / w_sum
            coords.append(((px + dx) * scale_x, (py + dy) * scale_y))
        out[int(c) + 1] = {
            "x_1": coords[0][0], "y_1": coords[0][1],
            "x_2": coords[1][0], "y_2": coords[1][1],
            "p_1": s1, "p_2": s2,
        }
    return out


def _seg_intersect_2d(
    x1: float, y1: float, x2: float, y2: float,
    x3: float, y3: float, x4: float, y4: float,
    min_seg_len_px: float = 0.0,
    min_sin_theta: float = 0.25,
) -> tuple[float, float] | None:
    """Analytical 2D line intersection with segment-length & intersection-angle (sin theta) guards (A5)."""
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x4 - x3, y4 - y3
    len1 = math.hypot(dx1, dy1)
    len2 = math.hypot(dx2, dy2)
    if len1 < max(1e-5, min_seg_len_px) or len2 < max(1e-5, min_seg_len_px):
        return None
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    sin_theta = abs(denom) / (len1 * len2)
    if abs(denom) < 1e-7 or sin_theta < min_sin_theta:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return (px, py)


def complete_keypoints_from_lines(
    kp_dict: dict[int, dict[str, float]],
    lines_dict: dict[int, dict[str, float]] | None,
    img_w: int,
    img_h: int,
    oob_margin_frac: float = 0.20,
    min_sin_theta: float = 0.25,
) -> dict[int, dict[str, float]]:
    """Augment detected keypoints with guarded analytical 23-line intersections (virtual KP bridge, A5)."""
    comp = {k: dict(v) for k, v in kp_dict.items()}
    if not lines_dict:
        return comp
    w_ex, h_ex = oob_margin_frac * img_w, oob_margin_frac * img_h
    min_seg_len = 0.025 * float(img_w)

    for idx, pair in enumerate(KP_MAIN_LINE_PAIRS):
        k1b = idx + 1
        if pair is None or k1b in comp:
            continue
        l1_id = LINE_NAME_TO_IDX[pair[0]] + 1
        l2_id = LINE_NAME_TO_IDX[pair[1]] + 1
        if l1_id in lines_dict and l2_id in lines_dict:
            a, b = lines_dict[l1_id], lines_dict[l2_id]
            pt = _seg_intersect_2d(
                a["x_1"], a["y_1"], a["x_2"], a["y_2"],
                b["x_1"], b["y_1"], b["x_2"], b["y_2"],
                min_seg_len_px=min_seg_len,
                min_sin_theta=min_sin_theta,
            )
            if pt is not None and -w_ex < pt[0] < img_w + w_ex and -h_ex < pt[1] < img_h + h_ex:
                comp[k1b] = {"x": pt[0], "y": pt[1], "p": min(a["p_1"], a["p_2"], b["p_1"], b["p_2"])}

    for idx, (n1, n2) in enumerate(KP_AUX_LINE_PAIRS):
        l1_id = LINE_NAME_TO_IDX[n1] + 1
        l2_id = LINE_NAME_TO_IDX[n2] + 1
        if l1_id in lines_dict and l2_id in lines_dict:
            a, b = lines_dict[l1_id], lines_dict[l2_id]
            pt = _seg_intersect_2d(
                a["x_1"], a["y_1"], a["x_2"], a["y_2"],
                b["x_1"], b["y_1"], b["x_2"], b["y_2"],
                min_seg_len_px=min_seg_len,
                min_sin_theta=min_sin_theta,
            )
            if pt is not None and -w_ex < pt[0] < img_w + w_ex and -h_ex < pt[1] < img_h + h_ex:
                comp[58 + idx] = {"x": pt[0], "y": pt[1], "p": min(a["p_1"], a["p_2"], b["p_1"], b["p_2"])}

    return comp


# =============================================================================
# Direction-Corrected USAC_MAGSAC + NDC Conditioning Guard (Audit B4 / A5)
# =============================================================================


def _fit_magsac_from_kp_map(
    comp: dict[int, dict[str, float]],
    img_w: int,
    img_h: int,
    reproj_thresh_px: float,
    max_ndc_cond: float,
    min_hull_area_frac: float,
    min_inliers_strict: int,
    min_inliers_fallback: int,
) -> tuple[np.ndarray | None, np.ndarray | None, int, float, list[CalibrationKeypoint]]:
    """Run reverse USAC_MAGSAC on a candidate keypoint map with strict in-frame hull guard (A5)."""
    pts_pitch: list[np.ndarray] = []
    pts_img: list[list[float]] = []
    cal_kps: list[CalibrationKeypoint] = []

    for k1b, v in comp.items():
        if 1 <= k1b <= 57:
            wp3 = KP_WORLD_3D[k1b - 1]
            cal_kps.append(
                CalibrationKeypoint(
                    keypoint_id=k1b,
                    keypoint_name=f"kp_{k1b:02d}",
                    pixel_coords=(float(v["x"]), float(v["y"])),
                    pitch_coords_meters=(float(wp3[0]), float(wp3[1])),
                    pitch_z_meters=float(wp3[2]),
                    confidence=float(min(max(v["p"], 0.0), 1.0)),
                )
            )
            if not KP_Z0_MASK[k1b - 1]:
                continue  # NEVER feed Z=-2.44m goalposts into planar Z=0 homography!
            pts_pitch.append(KP_WORLD_2D[k1b - 1])
            pts_img.append([float(v["x"]), float(v["y"])])
        else:
            aux_i = k1b - 58
            if 0 <= aux_i < len(KP_AUX_WORLD_2D):
                wp2 = KP_AUX_WORLD_2D[aux_i]
                pts_pitch.append(wp2)
                pts_img.append([float(v["x"]), float(v["y"])])
                cal_kps.append(
                    CalibrationKeypoint(
                        keypoint_id=k1b,
                        keypoint_name=f"aux_kp_{aux_i:02d}",
                        pixel_coords=(float(v["x"]), float(v["y"])),
                        pitch_coords_meters=(float(wp2[0]), float(wp2[1])),
                        pitch_z_meters=0.0,
                        confidence=float(min(max(v["p"], 0.0), 1.0)),
                    )
                )

    if len(pts_pitch) < min_inliers_fallback:
        return None, None, 0, 999.0, cal_kps

    arr_p = np.asarray(pts_pitch, dtype=np.float64)
    arr_i = np.asarray(pts_img, dtype=np.float64)

    # Reject strictly collinear pitch configurations
    if len(np.unique(np.round(arr_p[:, 0], 1))) < 2 or len(np.unique(np.round(arr_p[:, 1], 1))) < 2:
        return None, None, 0, 999.0, cal_kps

    try:
        # Audit B4: solve H_pitch_to_img so ransacReprojThreshold is strictly in PIXELS!
        h_p2i, mask = cv2.findHomography(
            arr_p, arr_i, cv2.USAC_MAGSAC, ransacReprojThreshold=float(reproj_thresh_px), confidence=0.995
        )
    except cv2.error:
        return None, None, 0, 999.0, cal_kps

    if h_p2i is None:
        return None, None, 0, 999.0, cal_kps

    h_i2p = invert_homography_safely(h_p2i)
    if h_i2p is None:
        return None, None, 0, 999.0, cal_kps

    # NDC conditioning guard (Audit B4: valid penalty zooms have cond(H_ndc) ~ 8.2 < 1e4!)
    cond_ndc = float(np.linalg.cond(homography_to_ndc(h_i2p, img_w, img_h)))
    if not math.isfinite(cond_ndc) or cond_ndc >= max_ndc_cond:
        return None, None, 0, 999.0, cal_kps

    inlier_mask = (mask.ravel() > 0) if mask is not None else np.ones(len(arr_p), dtype=bool)
    n_inliers = int(inlier_mask.sum())
    if n_inliers < min_inliers_fallback:
        return None, None, n_inliers, 999.0, cal_kps

    # A5: Compute convex-hull area STRICTLY on in-frame inliers (never inflated by OOB extrapolations!)
    inl_all_i = arr_i[inlier_mask]
    in_frame_mask = (
        (inl_all_i[:, 0] >= 0.0) & (inl_all_i[:, 0] <= float(img_w))
        & (inl_all_i[:, 1] >= 0.0) & (inl_all_i[:, 1] <= float(img_h))
    )
    inl_in_frame = inl_all_i[in_frame_mask].astype(np.float32)
    hull_pts = inl_in_frame if len(inl_in_frame) >= 3 else np.clip(inl_all_i, [0.0, 0.0], [float(img_w), float(img_h)]).astype(np.float32)
    hull_area = float(cv2.contourArea(cv2.convexHull(hull_pts))) if len(hull_pts) >= 3 else 0.0
    if hull_area < min_hull_area_frac * float(img_w * img_h):
        return None, None, n_inliers, 999.0, cal_kps

    # Compute finite inlier pixel reprojection error
    inl_p = arr_p[inlier_mask]
    inl_i = arr_i[inlier_mask]
    hom = np.concatenate([inl_p, np.ones((len(inl_p), 1), dtype=np.float64)], axis=1)
    proj = (h_p2i @ hom.T).T
    w_proj = proj[:, 2:3]
    if np.any(np.abs(w_proj) < 1e-9):
        return None, None, n_inliers, 999.0, cal_kps
    pred_i = proj[:, :2] / w_proj
    reproj_err = float(np.mean(np.linalg.norm(pred_i - inl_i, axis=1)))
    if not math.isfinite(reproj_err) or reproj_err < 0.0:
        return None, None, n_inliers, 999.0, cal_kps

    # Require tighter error when using fallback (4..5 inliers)
    if n_inliers < min_inliers_strict and reproj_err > reproj_thresh_px * 1.5:
        return None, None, n_inliers, reproj_err, cal_kps

    # Filter returned Z=0 keypoints strictly to USAC_MAGSAC inliers (preserving Z=-2.44m crossbars)
    z0_kps = [kp for kp in cal_kps if abs(kp.pitch_z_meters) < 1e-6]
    elev_kps = [kp for kp in cal_kps if abs(kp.pitch_z_meters) >= 1e-6]
    filtered_kps = [kp for kp, ok in zip(z0_kps, inlier_mask) if ok] + elev_kps
    return h_i2p, h_p2i, n_inliers, reproj_err, filtered_kps


def solve_homography_magsac(
    kp_dict: dict[int, dict[str, float]],
    lines_dict: dict[int, dict[str, float]] | None,
    img_w: int,
    img_h: int,
    reproj_thresh_px: float | None = None,
    max_ndc_cond: float = 1e4,
    min_hull_area_frac: float = 0.020,
    min_inliers_strict: int = 6,
    min_inliers_fallback: int = 4,
    oob_margin_frac: float = 0.20,
    min_sin_theta: float = 0.25,
) -> tuple[np.ndarray | None, np.ndarray | None, int, float, list[CalibrationKeypoint]]:
    """Estimate H_img_to_pitch via direct-keypoints-first USAC_MAGSAC with guarded virtual-KP fallback (A5)."""
    if reproj_thresh_px is None:
        reproj_thresh_px = 3.5 * (float(img_w) / 960.0)

    # Pass 1: Direct keypoints only (highest geometric precision, zero lever-arm extrapolation!)
    direct_res = _fit_magsac_from_kp_map(
        kp_dict,
        img_w=img_w,
        img_h=img_h,
        reproj_thresh_px=reproj_thresh_px,
        max_ndc_cond=max_ndc_cond,
        min_hull_area_frac=min_hull_area_frac,
        min_inliers_strict=min_inliers_strict,
        min_inliers_fallback=min_inliers_fallback,
    )
    if direct_res[0] is not None and direct_res[2] >= min_inliers_strict:
        return direct_res

    # Pass 2: Guarded virtual line-intersection bridge fallback when direct keypoints are sparse/narrow
    if lines_dict:
        comp = complete_keypoints_from_lines(
            kp_dict,
            lines_dict,
            img_w=img_w,
            img_h=img_h,
            oob_margin_frac=oob_margin_frac,
            min_sin_theta=min_sin_theta,
        )
        virt_res = _fit_magsac_from_kp_map(
            comp,
            img_w=img_w,
            img_h=img_h,
            reproj_thresh_px=reproj_thresh_px,
            max_ndc_cond=max_ndc_cond,
            min_hull_area_frac=min_hull_area_frac,
            min_inliers_strict=min_inliers_strict,
            min_inliers_fallback=min_inliers_fallback,
        )
        if virt_res[0] is not None:
            if direct_res[0] is not None and virt_res[2] <= direct_res[2] and virt_res[3] > direct_res[3]:
                return direct_res
            return virt_res

    return direct_res


# =============================================================================
# PAUSED_REFINED 3D PnLCalib Levenberg-Marquardt Polish (Z=0 + Z=-2.44m)
# =============================================================================


def _decompose_homography_for_f(
    h_p2i: np.ndarray, f_est: float, cx: float, cy: float
) -> tuple[np.ndarray, np.ndarray] | None:
    k_mat = np.array([[f_est, 0.0, cx], [0.0, f_est, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    k_inv = np.linalg.inv(k_mat)
    r1_raw = k_inv @ h_p2i[:, 0]
    r2_raw = k_inv @ h_p2i[:, 1]
    t_raw = k_inv @ h_p2i[:, 2]
    scale = 0.5 * (float(np.linalg.norm(r1_raw)) + float(np.linalg.norm(r2_raw)))
    if scale < 1e-9 or not math.isfinite(scale):
        return None
    if t_raw[2] / scale < 0.0:
        scale = -scale
    r1 = r1_raw / scale
    r2 = r2_raw / scale
    r3 = np.cross(r1, r2)
    r_mat = np.column_stack([r1, r2, r3])
    u, _, vt = np.linalg.svd(r_mat)
    r_so3 = u @ vt
    if np.linalg.det(r_so3) < 0:
        u[:, -1] *= -1.0
        r_so3 = u @ vt
    rvec, _ = cv2.Rodrigues(r_so3)
    tvec = (t_raw / scale).reshape(3)
    return rvec.reshape(3), tvec


def _init_camera_from_homography(
    h_p2i: np.ndarray,
    img_w: int,
    img_h: int,
    obj_pts: np.ndarray | None = None,
    img_pts: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Analytically initialize pinhole (f, rvec, tvec) from planar H_pitch_to_img.

    Supports both wide-angle and broadcast telephoto lenses (f up to 6.5 * img_w).
    """
    cx, cy = img_w * 0.5, img_h * 0.5
    t_center = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    hc = t_center @ h_p2i
    h1, h2 = hc[:, 0], hc[:, 1]
    denom = float(h1[2] * h2[2])

    f_cands: list[float] = []
    if abs(denom) > 1e-12:
        f2 = -float(h1[0] * h2[0] + h1[1] * h2[1]) / denom
        if (0.4 * img_w) ** 2 <= f2 <= (6.5 * img_w) ** 2:
            f_cands.append(math.sqrt(f2))
    f_cands.extend([1.15 * img_w, 2.0 * img_w, 3.0 * img_w])

    best_init: tuple[float, np.ndarray, np.ndarray] | None = None
    best_err = float("inf")
    for f_est in f_cands:
        dec = _decompose_homography_for_f(h_p2i, f_est, cx, cy)
        if dec is None:
            continue
        rv, tv = dec
        if obj_pts is None or img_pts is None:
            return f_est, rv, tv
        k_m = np.array([[f_est, 0.0, cx], [0.0, f_est, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        proj, _ = cv2.projectPoints(obj_pts, rv, tv, k_m, np.zeros(4, dtype=np.float64))
        err = float(np.median(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
        if math.isfinite(err) and err < best_err:
            best_err = err
            best_init = (f_est, rv, tv)
            if err < 3.0:
                break
    return best_init


def refine_camera_pnlcalib(
    h_p2i_init: np.ndarray,
    cal_kps: list[CalibrationKeypoint],
    img_w: int,
    img_h: int,
    max_nfev: int = 25,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Jointly polish (f, rvec, tvec, k1) over Z=0 inliers + valid Z=-2.44m crossbars via TRF.

    A1 Hardening:
    - Uses multi-focal telephoto initialization (up to 6.5*W).
    - Gates Z=-2.44m crossbars by initial projection consistency (< 25 px).
    - Regularizes radial distortion k1 gently on planar scenes to prevent +/-0.15 pegging.
    - Caps max_nfev=25 (< 15 ms worst-case) and evaluates apples-to-apples Z=0 inlier error.
    """
    z0_kps = [kp for kp in cal_kps if abs(kp.pitch_z_meters) < 1e-6]
    elev_kps = [kp for kp in cal_kps if abs(kp.pitch_z_meters) >= 1e-6]
    if len(z0_kps) < 6:
        return None

    cx, cy = img_w * 0.5, img_h * 0.5
    z0_obj = np.array([[kp.pitch_coords_meters[0], kp.pitch_coords_meters[1], 0.0] for kp in z0_kps], dtype=np.float64)
    z0_img = np.array([[kp.pixel_coords[0], kp.pixel_coords[1]] for kp in z0_kps], dtype=np.float64)

    init = _init_camera_from_homography(h_p2i_init, img_w, img_h, obj_pts=z0_obj, img_pts=z0_img)
    if init is None:
        return None
    f0, rvec0, tvec0 = init

    # Validate elevated Z=-2.44m crossbars against initial camera before including them
    valid_elev: list[CalibrationKeypoint] = []
    if elev_kps:
        k0 = np.array([[f0, 0.0, cx], [0.0, f0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        e_obj = np.array(
            [[kp.pitch_coords_meters[0], kp.pitch_coords_meters[1], kp.pitch_z_meters] for kp in elev_kps],
            dtype=np.float64,
        )
        e_proj, _ = cv2.projectPoints(e_obj, rvec0, tvec0, k0, np.zeros(4, dtype=np.float64))
        for kp, ep in zip(elev_kps, e_proj.reshape(-1, 2)):
            if math.hypot(float(ep[0]) - kp.pixel_coords[0], float(ep[1]) - kp.pixel_coords[1]) < 25.0:
                valid_elev.append(kp)

    used_kps = z0_kps + valid_elev
    n_z0 = len(z0_kps)
    obj_pts = np.array(
        [[kp.pitch_coords_meters[0], kp.pitch_coords_meters[1], kp.pitch_z_meters] for kp in used_kps],
        dtype=np.float64,
    )
    img_pts = np.array([[kp.pixel_coords[0], kp.pixel_coords[1]] for kp in used_kps], dtype=np.float64)
    weights = np.array([max(0.2, kp.confidence) for kp in used_kps], dtype=np.float64)
    # Mild Tikhonov regularization prevents planar telephoto k1 pegging while preserving true distortion
    k1_reg_w = 2.0 if valid_elev else 6.0

    def _residuals(params: np.ndarray) -> np.ndarray:
        f = float(params[0])
        rv = params[1:4]
        tv = params[4:7]
        k1 = float(params[7])
        k_m = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)
        proj, _ = cv2.projectPoints(obj_pts, rv, tv, k_m, dist)
        diff = ((proj.reshape(-1, 2) - img_pts) * weights[:, None]).ravel()
        return np.append(diff, k1_reg_w * k1)

    x0 = np.concatenate([[f0], rvec0, tvec0, [0.0]])
    lb = np.array([0.45 * img_w, -2 * math.pi, -2 * math.pi, -2 * math.pi, -350.0, -350.0, 1.0, -0.15])
    ub = np.array([6.50 * img_w, 2 * math.pi, 2 * math.pi, 2 * math.pi, 350.0, 350.0, 500.0, 0.15])
    x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)

    try:
        # x_scale='jac' normalizes 4-orders-of-magnitude scale span (f~3000, t~100, r~1, k1~0.05)
        res = least_squares(
            _residuals, x0, bounds=(lb, ub), method="trf", loss="soft_l1",
            f_scale=4.0, x_scale="jac", max_nfev=max_nfev,
        )
    except Exception:
        return None
    if not np.all(np.isfinite(res.x)):
        return None

    f_opt = float(res.x[0])
    rv_opt = res.x[1:4]
    tv_opt = res.x[4:7]
    k1_opt = float(res.x[7])
    k_opt = np.array([[f_opt, 0.0, cx], [0.0, f_opt, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_opt, _ = cv2.Rodrigues(rv_opt)
    # Ground-plane (Z=0) homography from refined pinhole camera: H_p2i = K [r1 r2 t]
    h_p2i_ref = k_opt @ np.column_stack([r_opt[:, 0], r_opt[:, 1], tv_opt])
    h_i2p_ref = invert_homography_safely(h_p2i_ref)
    if h_i2p_ref is None or float(np.linalg.cond(homography_to_ndc(h_i2p_ref, img_w, img_h))) >= 1e4:
        return None

    # Evaluate apples-to-apples reprojection error strictly on the Z=0 inlier set
    proj_opt, _ = cv2.projectPoints(obj_pts[:n_z0], rv_opt, tv_opt, k_opt, np.array([k1_opt, 0.0, 0.0, 0.0]))
    err_px = float(np.mean(np.linalg.norm(proj_opt.reshape(-1, 2) - img_pts[:n_z0], axis=1)))
    if not math.isfinite(err_px):
        return None
    return h_i2p_ref, k_opt, k1_opt, err_px


# =============================================================================
# Pitch-Polygon-Masked Lucas-Kanade Coasting (Audit U2)
# =============================================================================


def compute_hsv_hist_fast(frame_bgr: np.ndarray) -> np.ndarray:
    """Fast 160x90 (INTER_NEAREST, ~0.2 ms) normalized HSV histogram for cut detection."""
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0.0, 1.0, cv2.NORM_MINMAX)
    return hist


def compute_hsv_bhattacharyya(frame_a_bgr: np.ndarray, frame_b_bgr: np.ndarray) -> float:
    """Fast HSV color histogram Bhattacharyya distance in [0, 1] for camera-cut detection."""
    hist_a = compute_hsv_hist_fast(frame_a_bgr)
    hist_b = compute_hsv_hist_fast(frame_b_bgr)
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))


def build_pitch_polygon_mask(
    h_img_to_pitch: np.ndarray,
    img_w: int,
    img_h: int,
    exclude_bboxes: list[tuple[float, float, float, float]] | None = None,
    margin_m: float = 1.5,
) -> np.ndarray:
    """Build uint8 mask strictly inside projected FIFA pitch polygon minus player boxes (Audit U2).

    Prevents LED perimeter ad-boards, stadium stands, and moving players from biasing LK flow.
    """
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    h_p2i = invert_homography_safely(h_img_to_pitch)
    if h_p2i is not None:
        # Sample pitch perimeter with 1.5m inward margin to exclude perimeter ad-boards
        x0, x1 = margin_m, PITCH_LENGTH_M - margin_m
        y0, y1 = margin_m, PITCH_WIDTH_M - margin_m
        border_pts = (
            [(x, y0) for x in np.linspace(x0, x1, 20)]
            + [(x1, y) for y in np.linspace(y0, y1, 14)]
            + [(x, y1) for x in np.linspace(x1, x0, 20)]
            + [(x0, y) for y in np.linspace(y1, y0, 14)]
        )
        poly_img: list[list[int]] = []
        for px, py in border_pts:
            pt = project_point_homography(h_p2i, float(px), float(py))
            if pt is not None and -img_w <= pt[0] <= 2 * img_w and -img_h <= pt[1] <= 2 * img_h:
                poly_img.append([int(round(pt[0])), int(round(pt[1]))])
        if len(poly_img) >= 4:
            pts_arr = np.array(poly_img, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts_arr], 255)

    # Fallback if polygon failed to cover enough area
    if int(mask.sum()) < 255 * 500:
        mask[int(0.18 * img_h) : int(0.95 * img_h), int(0.05 * img_w) : int(0.95 * img_w)] = 255

    # Erase dilated player/actor bounding boxes so moving actors never enter LK flow
    if exclude_bboxes:
        pad = max(6, int(0.006 * img_w))
        for x1, y1, x2, y2 in exclude_bboxes:
            ix1 = max(0, int(math.floor(x1)) - pad)
            iy1 = max(0, int(math.floor(y1)) - pad)
            ix2 = min(img_w, int(math.ceil(x2)) + pad)
            iy2 = min(img_h, int(math.ceil(y2)) + pad)
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0

    return mask


def propagate_homography_lk(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_h_i2p: np.ndarray,
    exclude_bboxes: list[tuple[float, float, float, float]] | None = None,
    fb_max_err_px: float = 1.5,
    min_matches: int = 12,
    max_ndc_cond: float = 1e4,
    lk_max_width: int = 640,
) -> tuple[np.ndarray | None, float]:
    """Propagate H_img_to_pitch from t-1 -> t via downscaled pitch-polygon-masked FB-LK flow.

    Downscaling 1080p -> 640x360 cuts LK cost ~8x (~8 ms) while preserving exact full-res
    homography via similarity conjugation S_inv @ M_small @ S.
    Algebraic contract: p_t = M_{t-1->t} p_{t-1} => H_t = H_{t-1} @ inv(M_{t-1->t}).
    """
    img_h, img_w = prev_gray.shape[:2]
    scale = min(1.0, float(lk_max_width) / float(img_w))
    if scale < 0.99:
        sw = max(64, int(round(img_w * scale)))
        sh = max(36, int(round(img_h * scale)))
        g0 = cv2.resize(prev_gray, (sw, sh), interpolation=cv2.INTER_AREA)
        g1 = cv2.resize(curr_gray, (sw, sh), interpolation=cv2.INTER_AREA)
        s_mat = np.array([[sw / img_w, 0.0, 0.0], [0.0, sh / img_h, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        s_inv = np.array([[img_w / sw, 0.0, 0.0], [0.0, img_h / sh, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        h_small = prev_h_i2p @ s_inv
        boxes_s = (
            [(x1 * sw / img_w, y1 * sh / img_h, x2 * sw / img_w, y2 * sh / img_h) for x1, y1, x2, y2 in exclude_bboxes]
            if exclude_bboxes else None
        )
    else:
        sw, sh = img_w, img_h
        g0, g1 = prev_gray, curr_gray
        s_mat = np.eye(3, dtype=np.float64)
        s_inv = np.eye(3, dtype=np.float64)
        h_small = prev_h_i2p
        boxes_s = exclude_bboxes

    mask = build_pitch_polygon_mask(h_small, sw, sh, exclude_bboxes=boxes_s)

    pts0 = cv2.goodFeaturesToTrack(
        g0, maxCorners=100, qualityLevel=0.01, minDistance=max(6, int(10 * scale)), mask=mask, blockSize=5
    )
    if pts0 is None or len(pts0) < min_matches:
        return None, 999.0

    lk_params = dict(
        winSize=(15, 15),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
    )
    pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None, **lk_params)
    if pts1 is None or st_fwd is None:
        return None, 999.0

    # Forward-backward consistency check (< 1.5 px at full scale)
    pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(g1, g0, pts1, None, **lk_params)
    if pts0_back is None or st_bwd is None:
        return None, 999.0

    fb_err_full = np.linalg.norm((pts0 - pts0_back).reshape(-1, 2), axis=1) / max(scale, 1e-6)
    good = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err_full <= fb_max_err_px)
    if int(good.sum()) < min_matches:
        return None, 999.0

    src = pts0[good].reshape(-1, 2).astype(np.float64)
    dst = pts1[good].reshape(-1, 2).astype(np.float64)
    try:
        m_small, inl_mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, max(1.5, 2.5 * scale), confidence=0.995)
    except cv2.error:
        return None, 999.0

    if m_small is None:
        return None, 999.0
    m_prev_to_curr = s_inv @ m_small @ s_mat
    m_inv = invert_homography_safely(m_prev_to_curr)
    if m_inv is None:
        return None, 999.0

    h_new = prev_h_i2p @ m_inv
    if abs(h_new[2, 2]) > 1e-12:
        h_new = h_new / h_new[2, 2]

    cond_ndc = float(np.linalg.cond(homography_to_ndc(h_new, img_w, img_h)))
    if not math.isfinite(cond_ndc) or cond_ndc >= max_ndc_cond:
        return None, 999.0

    inl = (inl_mask.ravel() > 0) if inl_mask is not None else np.ones(len(src), dtype=bool)
    mean_fb = float(np.mean(fb_err_full[good][inl])) if np.any(inl) else float(np.mean(fb_err_full[good]))
    return h_new, max(0.0, mean_fb)


# =============================================================================
# Main Stage 4A Class: PitchCalibrator
# =============================================================================


class PitchCalibrator:
    """Stage 4A Pitch Calibrator supporting Unified W32 (Live), Dual W48 (Refined), and LK Coasting."""

    def __init__(self, config: PitchCalibratorConfig | None = None) -> None:
        self.cfg = config or PitchCalibratorConfig()
        self._sess_w32: Any = None
        self._sess_w48_kp: Any = None
        self._sess_w48_ln: Any = None
        self.active_providers: list[str] = []

        # Zero-copy CUDA ORT IOBinding + PyTorch GPU peak decoding state (A2)
        self._use_cuda_iobind: bool = False
        self._u8_gpu: Any = None
        self._x_gpu: Any = None
        self._kp_gpu: Any = None
        self._ln_gpu: Any = None
        self._grid_y: Any = None
        self._grid_x: Any = None
        self._iob_w32: Any = None
        self._iob_w48_kp: Any = None
        self._iob_w48_ln: Any = None

        # A4: Mode-specific keypoint & line thresholds (W32: 0.22 from config JSON; W48: 0.388 validated)
        kp_thr = self.cfg.kp_threshold
        ln_thr = self.cfg.line_threshold
        if self.cfg.mode == "w32_live":
            if self.cfg.w32_onnx_path is not None:
                cfg_json = Path(self.cfg.w32_onnx_path).with_name("hrnet_w32_calib_config.json")
                if cfg_json.is_file():
                    try:
                        rec = json.loads(cfg_json.read_text(encoding="utf-8")).get("recommended_thresholds", {})
                        if kp_thr is None and "kp_threshold" in rec:
                            kp_thr = float(rec["kp_threshold"])
                        if ln_thr is None and "line_threshold" in rec:
                            ln_thr = float(rec["line_threshold"])
                    except Exception:
                        pass
            self.kp_threshold: float = float(kp_thr if kp_thr is not None else 0.1486)
            self.line_threshold: float = float(ln_thr if ln_thr is not None else 0.22)
        elif self.cfg.mode == "w48_refined":
            self.kp_threshold = float(kp_thr if kp_thr is not None else 0.1486)
            self.line_threshold = float(ln_thr if ln_thr is not None else 0.388)
        else:
            self.kp_threshold = float(kp_thr if kp_thr is not None else 0.1486)
            self.line_threshold = float(ln_thr if ln_thr is not None else 0.28)

        if self.cfg.mode == "w32_live" and self.cfg.w32_onnx_path is not None:
            self._sess_w32 = self._create_session(Path(self.cfg.w32_onnx_path), self.cfg.w32_gpu_mem_limit_mb)
            self.active_providers = list(self._sess_w32.get_providers())
        elif self.cfg.mode == "w48_refined":
            if not self.cfg.sequential_w48_vram_saving:
                if self.cfg.w48_kp_onnx_path is not None:
                    self._sess_w48_kp = self._create_session(Path(self.cfg.w48_kp_onnx_path), self.cfg.w48_gpu_mem_limit_mb)
                    self.active_providers = list(self._sess_w48_kp.get_providers())
                if self.cfg.w48_lines_onnx_path is not None:
                    self._sess_w48_ln = self._create_session(Path(self.cfg.w48_lines_onnx_path), self.cfg.w48_gpu_mem_limit_mb)

        self._init_cuda_iobinding()
        self.reset()

    def _init_cuda_iobinding(self) -> None:
        """Pre-allocate persistent GPU buffers & ORT IOBinding to eliminate 42.5 MB D2H copies (A2)."""
        if not (
            self.cfg.use_gpu
            and "CUDAExecutionProvider" in self.active_providers
            and torch is not None
            and torch.cuda.is_available()
        ):
            return

        mh, mw = int(self.cfg.model_h), int(self.cfg.model_w)
        hm_h, hm_w = mh // 2, mw // 2
        expected_kp = (1, 58, hm_h, hm_w)
        expected_ln = (1, 24, hm_h, hm_w)

        def _shape_ok(sess: Any, idx: int, expected: tuple[int, ...]) -> bool:
            shp = tuple(sess.get_outputs()[idx].shape)
            return len(shp) == len(expected) and all((a == b or not isinstance(a, int)) for a, b in zip(shp, expected))

        if self._sess_w32 is not None:
            if not (len(self._sess_w32.get_outputs()) >= 2 and _shape_ok(self._sess_w32, 0, expected_kp) and _shape_ok(self._sess_w32, 1, expected_ln)):
                return
        elif self._sess_w48_kp is not None:
            if not _shape_ok(self._sess_w48_kp, 0, expected_kp):
                return
            if self._sess_w48_ln is not None and not _shape_ok(self._sess_w48_ln, 0, expected_ln):
                return
        else:
            return

        self._u8_gpu = torch.empty((mh, mw, 3), dtype=torch.uint8, device="cuda")
        self._x_gpu = torch.empty((1, 3, mh, mw), dtype=torch.float32, device="cuda")
        self._kp_gpu = torch.empty(expected_kp, dtype=torch.float32, device="cuda")
        need_ln = (self._sess_w32 is not None) or (self._sess_w48_ln is not None)
        self._ln_gpu = torch.empty(expected_ln, dtype=torch.float32, device="cuda") if need_ln else None
        self._grid_y = torch.arange(hm_h, dtype=torch.float32, device="cuda").view(1, 1, hm_h, 1)
        self._grid_x = torch.arange(hm_w, dtype=torch.float32, device="cuda").view(1, 1, 1, hm_w)

        def _make_iob(sess: Any, out_tensors: list[Any]) -> Any:
            iob = sess.io_binding()
            inp_name = sess.get_inputs()[0].name
            iob.bind_input(
                name=inp_name,
                device_type="cuda",
                device_id=0,
                element_type=np.float32,
                shape=tuple(self._x_gpu.shape),
                buffer_ptr=self._x_gpu.data_ptr(),
            )
            for out_meta, t_out in zip(sess.get_outputs(), out_tensors):
                iob.bind_output(
                    name=out_meta.name,
                    device_type="cuda",
                    device_id=0,
                    element_type=np.float32,
                    shape=tuple(t_out.shape),
                    buffer_ptr=t_out.data_ptr(),
                )
            return iob

        if self._sess_w32 is not None:
            self._iob_w32 = _make_iob(self._sess_w32, [self._kp_gpu, self._ln_gpu])
        else:
            if self._sess_w48_kp is not None:
                self._iob_w48_kp = _make_iob(self._sess_w48_kp, [self._kp_gpu])
            if self._sess_w48_ln is not None:
                self._iob_w48_ln = _make_iob(self._sess_w48_ln, [self._ln_gpu])
        self._use_cuda_iobind = True

    def next_frame_is_neural(self) -> bool:
        """Predict whether the upcoming frame will run neural calibration (for single-pyramid sizing)."""
        has_neural = (
            self._sess_w32 is not None
            or self._sess_w48_kp is not None
            or (self.cfg.mode == "w48_refined" and self.cfg.sequential_w48_vram_saving and self.cfg.w48_kp_onnx_path is not None)
        )
        if not has_neural:
            return False
        k_int = max(1, int(self.cfg.keyframe_interval))
        if self.cfg.adaptive_keyframe and k_int > 1:
            return (
                self._last_h_i2p is None
                or self._force_next_neural
                or (self._coasting_frames >= max(k_int, self.cfg.adaptive_max_k))
                or (self._coasting_frames >= self.cfg.max_coast_frames)
            )
        return (
            self._last_h_i2p is None
            or (self._frame_idx % k_int == 0)
            or (self._coasting_frames >= self.cfg.max_coast_frames)
        )

    def _create_session(self, onnx_path: Path, mem_limit_mb: int) -> Any:
        if ort is None:
            raise ImportError("onnxruntime is required for neural PitchCalibrator.")
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Calibration ONNX model not found: {onnx_path}")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers: list[Any] = []
        avail = ort.get_available_providers()
        if self.cfg.use_gpu and self.cfg.use_tensorrt and "TensorrtExecutionProvider" in avail:
            import ctypes
            has_trt = False
            for lib in ("libnvinfer.so.10", "libnvinfer.so.8", "libnvinfer.so"):
                try:
                    ctypes.CDLL(lib)
                    has_trt = True
                    break
                except OSError:
                    continue
            if has_trt:
                cache_dir = onnx_path.parent / ".trt_cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                providers.append(
                    (
                        "TensorrtExecutionProvider",
                        {
                            "device_id": 0,
                            "trt_fp16_enable": True,
                            "trt_engine_cache_enable": True,
                            "trt_engine_cache_path": str(cache_dir),
                            "trt_max_workspace_size": int(mem_limit_mb) * 1024 * 1024,
                        },
                    )
                )
        if self.cfg.use_gpu and "CUDAExecutionProvider" in avail:
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "gpu_mem_limit": int(mem_limit_mb) * 1024 * 1024,
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                )
            )
        providers.append("CPUExecutionProvider")
        return ort.InferenceSession(str(onnx_path), opts, providers=providers)

    def sync_smoothed_homography(self, h_smooth: np.ndarray) -> None:
        """Feed stabilized SL(3) homography back into LK coasting anchor to break k=3 sawtooth ringing."""
        arr = np.asarray(h_smooth, dtype=np.float64)
        if arr.shape == (3, 3) and np.all(np.isfinite(arr)):
            self._last_h_i2p = arr.copy()

    def reset(self) -> None:
        """Reset optical-flow coasting memory (call on clip start or camera cut)."""
        self._last_h_i2p: np.ndarray | None = None
        self._last_reproj_err: float = 0.0
        self._last_k: np.ndarray | None = None
        self._last_k1: float = 0.0
        self._prev_gray_small: np.ndarray | None = None
        self._prev_hist: np.ndarray | None = None
        self._coasting_frames: int = 0
        self._consec_hrnet_rejects: int = 0
        self._frame_idx: int = 0
        self._force_next_neural: bool = False
        self._last_lk_fb_err: float = 0.0
        self._last_center_x: float | None = None
        self._k1_cached_for_shot: bool = False

    def _preprocess_frame(self, frame_bgr: np.ndarray, frame_540_bgr: np.ndarray | None = None) -> np.ndarray:
        """Exact shared raw [0, 1] RGB (1, 3, 540, 960) float32 tensor for W32 & W48."""
        resized = (
            frame_540_bgr
            if (frame_540_bgr is not None and frame_540_bgr.shape[:2] == (self.cfg.model_h, self.cfg.model_w))
            else cv2.resize(frame_bgr, (self.cfg.model_w, self.cfg.model_h), interpolation=cv2.INTER_LINEAR)
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)[None] * (1.0 / 255.0)

    @staticmethod
    def _to_small_gray(frame_bgr: np.ndarray, max_w: int = 480) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        if w > max_w:
            sh = max(36, int(round(h * (max_w / float(w)))))
            small = cv2.resize(frame_bgr, (max_w, sh), interpolation=cv2.INTER_LINEAR)
        else:
            small = frame_bgr
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _peaks_arrays_to_dicts(
        kp_peaks: np.ndarray,
        ln_peaks: np.ndarray,
        kp_threshold: float,
        line_threshold: float,
        scale_x: float,
        scale_y: float,
    ) -> tuple[dict[int, dict[str, float]], dict[int, dict[str, float]]]:
        """Convert compact GPU-decoded (57, 3) & (23, 6) arrays (< 1.2 KB) to decoder dicts."""
        kp_dict: dict[int, dict[str, float]] = {}
        for c in np.flatnonzero(kp_peaks[:, 2] >= kp_threshold):
            kp_dict[int(c) + 1] = {
                "x": float(kp_peaks[c, 0]) * scale_x,
                "y": float(kp_peaks[c, 1]) * scale_y,
                "p": float(kp_peaks[c, 2]),
            }
        ln_dict: dict[int, dict[str, float]] = {}
        for c in np.flatnonzero((ln_peaks[:, 4] >= line_threshold) & (ln_peaks[:, 5] >= line_threshold)):
            ln_dict[int(c) + 1] = {
                "x_1": float(ln_peaks[c, 0]) * scale_x,
                "y_1": float(ln_peaks[c, 1]) * scale_y,
                "x_2": float(ln_peaks[c, 2]) * scale_x,
                "y_2": float(ln_peaks[c, 3]) * scale_y,
                "p_1": float(ln_peaks[c, 4]),
                "p_2": float(ln_peaks[c, 5]),
            }
        return kp_dict, ln_dict

    @staticmethod
    def _gpu_subpixel_3x3(hm: Any, flat_idx: Any) -> tuple[Any, Any]:
        """Zero-pad exact GPU 3x3 center-of-mass sub-pixel refinement (zero 30 MB padding copy!)."""
        _, c_num, h, w = hm.shape
        py = torch.div(flat_idx, w, rounding_mode="floor")
        px = flat_idx - py * w
        in_bounds = (py >= 1) & (py < h - 1) & (px >= 1) & (px < w - 1)

        hm_flat = hm.reshape(1, c_num, -1)
        cy = py.clamp(1, h - 2)
        cx = px.clamp(1, w - 2)

        def _g(oy: int, ox: int) -> Any:
            return torch.gather(hm_flat, dim=2, index=(cy + oy) * w + (cx + ox))

        p00, p01, p02 = _g(-1, -1), _g(-1, 0), _g(-1, 1)
        p10, p11, p12 = _g(0, -1), _g(0, 0), _g(0, 1)
        p20, p21, p22 = _g(1, -1), _g(1, 0), _g(1, 1)

        row0 = p00 + p01 + p02
        row1 = p10 + p11 + p12
        row2 = p20 + p21 + p22
        col0 = p00 + p10 + p20
        col2 = p02 + p12 + p22
        w_sum = row0 + row1 + row2
        valid = in_bounds & (w_sum > 1e-8)
        safe_w = torch.clamp(w_sum, min=1e-8)
        dx = torch.where(valid, (col2 - col0) / safe_w, torch.zeros_like(w_sum))
        dy = torch.where(valid, (row2 - row0) / safe_w, torch.zeros_like(w_sum))
        return px.float() + dx, py.float() + dy

    def _run_neural_iobind_peaks(
        self, frame_bgr: np.ndarray, frame_540_bgr: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Zero-copy ORT IOBinding + PyTorch GPU peak decoding (transfers < 1.2 KB instead of 42.5 MB!)."""
        resized = (
            frame_540_bgr
            if (frame_540_bgr is not None and frame_540_bgr.shape[:2] == (self.cfg.model_h, self.cfg.model_w))
            else cv2.resize(frame_bgr, (self.cfg.model_w, self.cfg.model_h), interpolation=cv2.INTER_LINEAR)
        )
        with torch.no_grad():
            # Upload compact 1.55 MB uint8 BGR -> convert RGB, CHW, float32/255 directly on GPU
            self._u8_gpu.copy_(torch.from_numpy(np.ascontiguousarray(resized)), non_blocking=False)
            self._x_gpu[0].copy_(torch.flip(self._u8_gpu, dims=(2,)).permute(2, 0, 1))
            self._x_gpu.mul_(1.0 / 255.0)
            torch.cuda.current_stream().synchronize()

            has_ln = False
            if self._iob_w32 is not None:
                self._sess_w32.run_with_iobinding(self._iob_w32)
                self._iob_w32.synchronize_outputs()
                has_ln = True
            else:
                if self._iob_w48_kp is not None:
                    self._sess_w48_kp.run_with_iobinding(self._iob_w48_kp)
                    self._iob_w48_kp.synchronize_outputs()
                if self._iob_w48_ln is not None:
                    self._sess_w48_ln.run_with_iobinding(self._iob_w48_ln)
                    self._iob_w48_ln.synchronize_outputs()
                    has_ln = True

            # GPU exact global-argmax + 3x3 sub-pixel peak decode for 57 keypoints
            kp_hm = self._kp_gpu[:, :57]
            kp_scores, kp_idx = torch.max(kp_hm.reshape(1, 57, -1), dim=2)
            kp_x, kp_y = self._gpu_subpixel_3x3(kp_hm, kp_idx.unsqueeze(-1))
            kp_peaks_t = torch.cat([kp_x, kp_y, kp_scores.unsqueeze(-1)], dim=2)[0]  # (57, 3)

            ln_peaks_np: np.ndarray | None = None
            if has_ln and self._ln_gpu is not None:
                ln_hm = self._ln_gpu[:, :23]
                hm_w = int(ln_hm.shape[3])
                ln_s1, ln_i1 = torch.max(ln_hm.reshape(1, 23, -1), dim=2)
                py1 = torch.div(ln_i1, hm_w, rounding_mode="floor")
                px1 = ln_i1 - py1 * hm_w
                keep = (
                    ((self._grid_y - py1.float().view(1, 23, 1, 1)).abs() > 10.0)
                    | ((self._grid_x - px1.float().view(1, 23, 1, 1)).abs() > 10.0)
                )
                ln_masked = torch.where(keep, ln_hm, torch.zeros_like(ln_hm))
                ln_s2, ln_i2 = torch.max(ln_masked.reshape(1, 23, -1), dim=2)
                ln_x, ln_y = self._gpu_subpixel_3x3(ln_hm, torch.stack([ln_i1, ln_i2], dim=2))
                ln_peaks_t = torch.cat(
                    [
                        ln_x[:, :, 0:1], ln_y[:, :, 0:1],
                        ln_x[:, :, 1:2], ln_y[:, :, 1:2],
                        ln_s1.unsqueeze(-1), ln_s2.unsqueeze(-1),
                    ],
                    dim=2,
                )[0]  # (23, 6)
                ln_peaks_np = ln_peaks_t.cpu().numpy()

            kp_peaks_np = kp_peaks_t.cpu().numpy()
        return kp_peaks_np, ln_peaks_np

    def _run_neural(
        self, frame_bgr: np.ndarray, frame_540_bgr: np.ndarray | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        x = self._preprocess_frame(frame_bgr, frame_540_bgr=frame_540_bgr)
        if self._sess_w32 is not None:
            inp_name = self._sess_w32.get_inputs()[0].name
            kp_out, ln_out = self._sess_w32.run(None, {inp_name: x})
            return np.asarray(kp_out[0, :57], dtype=np.float32), np.asarray(ln_out[0, :23], dtype=np.float32)

        kp_hm: np.ndarray | None = None
        ln_hm: np.ndarray | None = None
        if self.cfg.mode == "w48_refined" and self.cfg.sequential_w48_vram_saving:
            # A10: Strict 4 GB VRAM sequential execution — never hold both W48 sessions resident simultaneously!
            import gc
            if self.cfg.w48_kp_onnx_path is not None:
                s_kp = self._create_session(Path(self.cfg.w48_kp_onnx_path), self.cfg.w48_gpu_mem_limit_mb)
                self.active_providers = list(s_kp.get_providers())
                inp_name = s_kp.get_inputs()[0].name
                kp_hm = np.asarray(s_kp.run(None, {inp_name: x})[0][0, :57], dtype=np.float32)
                del s_kp
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if self.cfg.w48_lines_onnx_path is not None:
                s_ln = self._create_session(Path(self.cfg.w48_lines_onnx_path), self.cfg.w48_gpu_mem_limit_mb)
                inp_name = s_ln.get_inputs()[0].name
                ln_hm = np.asarray(s_ln.run(None, {inp_name: x})[0][0, :23], dtype=np.float32)
                del s_ln
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return kp_hm, ln_hm

        if self._sess_w48_kp is not None:
            inp_name = self._sess_w48_kp.get_inputs()[0].name
            kp_hm = np.asarray(self._sess_w48_kp.run(None, {inp_name: x})[0][0, :57], dtype=np.float32)
        if self._sess_w48_ln is not None:
            inp_name = self._sess_w48_ln.get_inputs()[0].name
            ln_hm = np.asarray(self._sess_w48_ln.run(None, {inp_name: x})[0][0, :23], dtype=np.float32)
        return kp_hm, ln_hm

    def calibrate_frame(
        self,
        frame_bgr: np.ndarray,
        actor_bboxes: list[tuple[float, float, float, float]] | None = None,
        force_neural: bool = False,
        run_pnlcalib_polish: bool | None = None,
        precomputed_bhatt: float | None = None,
        frame_540_bgr: np.ndarray | None = None,
        frame_lk_gray: np.ndarray | None = None,
    ) -> PitchCalibrationResult:
        """Calibrate one broadcast frame, returning a SCHEMA_C5-compliant PitchCalibrationResult."""
        img_h, img_w = frame_bgr.shape[:2]

        # Camera cut check before LK propagation (uses cached hist or precomputed_bhatt -> ~0.2 ms)
        is_cut = False
        if precomputed_bhatt is not None:
            if precomputed_bhatt >= self.cfg.cut_hist_bhatt_threshold:
                is_cut = True
                self._last_h_i2p = None
                self._coasting_frames = 0
        else:
            curr_hist = compute_hsv_hist_fast(frame_bgr)
            if self._prev_hist is not None:
                bhatt = float(cv2.compareHist(self._prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA))
                if bhatt >= self.cfg.cut_hist_bhatt_threshold:
                    is_cut = True
                    self._last_h_i2p = None
                    self._coasting_frames = 0
            self._prev_hist = curr_hist

        k_int = max(1, int(self.cfg.keyframe_interval))
        if is_cut:
            self._k1_cached_for_shot = False
            self._last_k = None
            self._last_k1 = 0.0
            self._last_center_x = None
            self._force_next_neural = False
            self._consec_hrnet_rejects = 0
        if self.cfg.adaptive_keyframe and k_int > 1:
            # A6: Adaptive keyframe cadence [1..adaptive_max_k]: trigger early on fast pan/LK drift, stretch on calm shots
            should_run_neural = (
                force_neural
                or is_cut
                or self._last_h_i2p is None
                or self._force_next_neural
                or (self._coasting_frames >= max(k_int, self.cfg.adaptive_max_k))
                or (self._coasting_frames >= self.cfg.max_coast_frames)
            )
        else:
            should_run_neural = (
                force_neural
                or is_cut
                or self._last_h_i2p is None
                or (self._frame_idx % k_int == 0)
                or (self._coasting_frames >= self.cfg.max_coast_frames)
            )
        self._force_next_neural = False
        self._frame_idx += 1

        # Reuse pre-downscaled 480x270 grayscale from shared pyramid when available
        curr_gray_small: np.ndarray | None = frame_lk_gray
        if curr_gray_small is None and (k_int > 1 or not should_run_neural):
            src_for_gray = frame_540_bgr if frame_540_bgr is not None else frame_bgr
            curr_gray_small = self._to_small_gray(src_for_gray, max_w=480)

        # 1) Neural Keyframe Calibration Path
        has_neural = (
            self._sess_w32 is not None
            or self._sess_w48_kp is not None
            or (self.cfg.mode == "w48_refined" and self.cfg.sequential_w48_vram_saving and self.cfg.w48_kp_onnx_path is not None)
        )
        if should_run_neural and has_neural:
            kp_dict: dict[int, dict[str, float]] | None = None
            ln_dict: dict[int, dict[str, float]] | None = None
            if self._use_cuda_iobind:
                kp_pk, ln_pk = self._run_neural_iobind_peaks(frame_bgr, frame_540_bgr=frame_540_bgr)
                sx = float(img_w) / float(self.cfg.model_w // 2)
                sy = float(img_h) / float(self.cfg.model_h // 2)
                if ln_pk is not None:
                    kp_dict, ln_dict = self._peaks_arrays_to_dicts(
                        kp_pk, ln_pk, self.kp_threshold, self.line_threshold, sx, sy
                    )
                else:
                    kp_dict, _ = self._peaks_arrays_to_dicts(
                        kp_pk, np.zeros((23, 6), dtype=np.float32), self.kp_threshold, self.line_threshold, sx, sy
                    )
                    ln_dict = None
            else:
                kp_raw, ln_raw = self._run_neural(frame_bgr, frame_540_bgr=frame_540_bgr)
                if kp_raw is not None:
                    hm_h, hm_w = kp_raw.shape[1], kp_raw.shape[2]
                    sx, sy = float(img_w) / float(hm_w), float(img_h) / float(hm_h)
                    kp_dict = decode_keypoints_np(kp_raw, threshold=self.kp_threshold, scale_x=sx, scale_y=sy)
                    ln_dict = (
                        decode_lines_np(ln_raw, threshold=self.line_threshold, scale_x=sx, scale_y=sy)
                        if ln_raw is not None
                        else None
                    )
            if kp_dict is not None:
                # A6: When a static shot (K, k1) is already cached, undistort keypoints & lines BEFORE solving H_i2p
                # so H_i2p lives in exact undistorted coordinates matching tactical_mapper.undistort_pixel_if_needed!
                use_cached_k1 = (
                    self.cfg.enable_live_k1_cache
                    and self._k1_cached_for_shot
                    and self._last_k is not None
                    and abs(self._last_k1) >= 1e-6
                    and not (self.cfg.enable_pnlcalib_polish if run_pnlcalib_polish is None else run_pnlcalib_polish)
                )
                kp_for_h = kp_dict
                ln_for_h = ln_dict
                if use_cached_k1:
                    dist_c = np.array([float(self._last_k1), 0.0, 0.0, 0.0], dtype=np.float64)
                    k_c = self._last_k
                    if kp_dict:
                        k_keys = list(kp_dict.keys())
                        pts_k = np.array([[[kp_dict[k]["x"], kp_dict[k]["y"]]] for k in k_keys], dtype=np.float64)
                        u_k = cv2.undistortPoints(pts_k, k_c, dist_c, P=k_c)
                        kp_for_h = {
                            k: {"x": float(u_k[i, 0, 0]), "y": float(u_k[i, 0, 1]), "p": kp_dict[k]["p"]}
                            for i, k in enumerate(k_keys)
                        }
                    if ln_dict:
                        l_keys = list(ln_dict.keys())
                        pts_l = np.array(
                            [[[ln_dict[k]["x_1"], ln_dict[k]["y_1"]], [ln_dict[k]["x_2"], ln_dict[k]["y_2"]]] for k in l_keys],
                            dtype=np.float64,
                        ).reshape(-1, 1, 2)
                        u_l = cv2.undistortPoints(pts_l, k_c, dist_c, P=k_c).reshape(len(l_keys), 2, 2)
                        ln_for_h = {
                            k: {
                                "x_1": float(u_l[i, 0, 0]), "y_1": float(u_l[i, 0, 1]),
                                "x_2": float(u_l[i, 1, 0]), "y_2": float(u_l[i, 1, 1]),
                                "p_1": ln_dict[k]["p_1"], "p_2": ln_dict[k]["p_2"],
                            }
                            for i, k in enumerate(l_keys)
                        }

                h_i2p, h_p2i, n_inl, reproj_err, cal_kps = solve_homography_magsac(
                    kp_for_h,
                    ln_for_h,
                    img_w=img_w,
                    img_h=img_h,
                    reproj_thresh_px=self.cfg.magsac_reproj_px_at_540p * (float(img_w) / 960.0),
                    max_ndc_cond=self.cfg.max_ndc_cond,
                    min_hull_area_frac=self.cfg.min_hull_area_frac,
                    min_inliers_strict=self.cfg.min_inliers_strict,
                    min_inliers_fallback=self.cfg.min_inliers_fallback,
                    oob_margin_frac=self.cfg.virtual_kp_oob_margin_frac,
                    min_sin_theta=self.cfg.virtual_kp_min_sin_theta,
                )
                if h_i2p is not None and h_p2i is not None:
                    k_mat: np.ndarray | None = None
                    k1_val = 0.0
                    pnl_status: Literal["skipped", "accepted", "rejected", "failed"] = "skipped"
                    pnl_ms = 0.0
                    do_polish = self.cfg.enable_pnlcalib_polish if run_pnlcalib_polish is None else run_pnlcalib_polish
                    # A6: One-shot static (K, radial_k1) caching per shot in LIVE mode
                    one_shot_k1 = (
                        not do_polish
                        and self.cfg.enable_live_k1_cache
                        and not self._k1_cached_for_shot
                        and n_inl >= 10
                    )
                    if do_polish or one_shot_k1:
                        n_elev = sum(1 for kp in cal_kps if abs(kp.pitch_z_meters) >= 1e-6)
                        n_z0 = len(cal_kps) - n_elev
                        # Smart A1 gating: only run PnLCalib when 3D crossbars exist OR enough
                        # well-conditioned Z=0 inliers have non-trivial residual (> 1.8 px)
                        worth_polishing = (n_elev >= 1 and n_z0 >= 6) or (n_z0 >= 10 and reproj_err > 1.8)
                        if worth_polishing:
                            t_p0 = time.perf_counter()
                            pol = refine_camera_pnlcalib(h_p2i, cal_kps, img_w, img_h, max_nfev=20 if one_shot_k1 else 25)
                            pnl_ms = (time.perf_counter() - t_p0) * 1000.0
                            if pol is None:
                                pnl_status = "failed"
                            else:
                                h_ref, k_opt, k1_opt, err_ref = pol
                                if err_ref <= reproj_err * 1.02:
                                    h_i2p, k_mat, k1_val, reproj_err = h_ref, k_opt, k1_opt, err_ref
                                    pnl_status = "accepted"
                                else:
                                    pnl_status = "rejected"
                            if one_shot_k1:
                                self._k1_cached_for_shot = True
                    elif self.cfg.enable_live_k1_cache and self._last_k is not None:
                        k_mat = self._last_k
                        k1_val = self._last_k1

                    # LK-Consistency Keyframe Guard (LIVE k>1 only): rejects single-frame HRNet perspective
                    # glitches (>55px or >3.5m vs live LK optical flow) using ACTIVE LK tracking (never freezes!),
                    # and softly blends weak (<10 inlier) midfield keyframes to eliminate k=3 sawtooth wobble.
                    if (
                        k_int > 1
                        and not is_cut
                        and not do_polish
                        and self._last_h_i2p is not None
                        and self._prev_gray_small is not None
                        and curr_gray_small is not None
                        and self._coasting_frames < self.cfg.max_coast_frames
                    ):
                        sh_g, sw_g = curr_gray_small.shape[:2]
                        sx_g, sy_g = sw_g / float(img_w), sh_g / float(img_h)
                        s_mat_g = np.array([[sx_g, 0.0, 0.0], [0.0, sy_g, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                        s_inv_g = np.array([[1.0 / sx_g, 0.0, 0.0], [0.0, 1.0 / sy_g, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                        boxes_g = (
                            [(x1 * sx_g, y1 * sy_g, x2 * sx_g, y2 * sy_g) for x1, y1, x2, y2 in actor_bboxes]
                            if actor_bboxes else None
                        )
                        h_sm_lk, fb_lk = propagate_homography_lk(
                            self._prev_gray_small,
                            curr_gray_small,
                            self._last_h_i2p @ s_inv_g,
                            exclude_bboxes=boxes_g,
                            fb_max_err_px=self.cfg.lk_fb_max_err_px * sx_g,
                            min_matches=self.cfg.lk_min_matches,
                            max_ndc_cond=self.cfg.max_ndc_cond,
                            lk_max_width=640,
                        )
                        if h_sm_lk is not None:
                            h_lk_prior = h_sm_lk @ s_mat_g
                            if abs(h_lk_prior[2, 2]) > 1e-12:
                                h_lk_prior = h_lk_prior / h_lk_prior[2, 2]
                            # Compare in-frame ground projections (meters) & landmark pixel shifts (px)
                            m_diffs: list[float] = []
                            for fx, fy in ((0.25, 0.45), (0.75, 0.45), (0.50, 0.55), (0.25, 0.78), (0.75, 0.78)):
                                p_hr = project_point_homography(h_i2p, fx * img_w, fy * img_h)
                                p_lk = project_point_homography(h_lk_prior, fx * img_w, fy * img_h)
                                if p_hr is not None and p_lk is not None:
                                    m_diffs.append(math.hypot(p_hr[0] - p_lk[0], p_hr[1] - p_lk[1]))
                            px_diffs: list[float] = []
                            h_hr_p2i = invert_homography_safely(h_i2p)
                            h_lk_p2i = invert_homography_safely(h_lk_prior)
                            if h_hr_p2i is not None and h_lk_p2i is not None:
                                for wx, wy in ((52.5, 0.0), (52.5, 68.0), (16.5, 34.0), (88.5, 34.0)):
                                    q_hr = project_point_homography(h_hr_p2i, wx, wy)
                                    q_lk = project_point_homography(h_lk_p2i, wx, wy)
                                    if q_hr is not None and q_lk is not None:
                                        px_diffs.append(math.hypot(q_hr[0] - q_lk[0], q_hr[1] - q_lk[1]))
                            med_m = float(np.median(m_diffs)) if m_diffs else 0.0
                            med_px = float(np.median(px_diffs)) if px_diffs else 0.0
                            is_glitch = (med_px > 55.0) or (med_m > 3.5)
                            if is_glitch and self._consec_hrnet_rejects < 3:
                                # Reject wild single-frame HRNet glitch -> track live pan smoothly via LK!
                                self._consec_hrnet_rejects += 1
                                self._coasting_frames += 1
                                self._last_h_i2p = h_lk_prior
                                fb_full_g = fb_lk / max(sx_g, 1e-6)
                                self._last_reproj_err = float(max(0.0, self._last_reproj_err + fb_full_g * 0.4))
                                self._prev_gray_small = curr_gray_small
                                c_pt = project_point_homography(h_lk_prior, img_w * 0.5, img_h * 0.5)
                                if c_pt is not None:
                                    self._last_center_x = c_pt[0]
                                c_st: CalibStatus = (
                                    "success" if self._coasting_frames <= self.cfg.low_conf_coast_threshold else "low_confidence"
                                )
                                return PitchCalibrationResult(
                                    calibration_status=c_st,
                                    reprojection_error_pixels=self._last_reproj_err,
                                    homography_img_to_pitch=h_lk_prior.tolist(),
                                    detected_keypoints=[],
                                    coasting_frames=self._coasting_frames,
                                    radial_k1=self._last_k1,
                                    camera_matrix_k=self._last_k.tolist() if self._last_k is not None else None,
                                )
                            elif n_inl < 10 and med_px > 18.0:
                                # Softly anchor weak midfield keyframes onto live LK (zero lag, cuts sawtooth jitter!)
                                w_hr = 0.45
                                h_ndc_hr = homography_to_ndc(h_i2p, img_w, img_h)
                                h_ndc_lk = homography_to_ndc(h_lk_prior, img_w, img_h)
                                h_blend_ndc = (1.0 - w_hr) * (h_ndc_lk / max(abs(h_ndc_lk[2, 2]), 1e-12)) + w_hr * (h_ndc_hr / max(abs(h_ndc_hr[2, 2]), 1e-12))
                                if np.all(np.isfinite(h_blend_ndc)) and float(np.linalg.cond(h_blend_ndc)) < self.cfg.max_ndc_cond:
                                    from ai_match_module1.contracts import ndc_to_homography
                                    h_i2p = ndc_to_homography(h_blend_ndc, img_w, img_h)
                            self._consec_hrnet_rejects = 0

                    self._last_h_i2p = h_i2p
                    self._last_reproj_err = float(max(0.0, reproj_err))
                    self._last_k = k_mat
                    self._last_k1 = k1_val
                    self._coasting_frames = 0
                    self._prev_gray_small = curr_gray_small
                    c_pt = project_point_homography(h_i2p, img_w * 0.5, img_h * 0.5)
                    if c_pt is not None:
                        self._last_center_x = c_pt[0]
                    status: CalibStatus = "success" if n_inl >= self.cfg.min_inliers_strict else "low_confidence"
                    return PitchCalibrationResult(
                        calibration_status=status,
                        reprojection_error_pixels=self._last_reproj_err,
                        homography_img_to_pitch=h_i2p.tolist(),
                        detected_keypoints=cal_kps,
                        coasting_frames=0,
                        radial_k1=k1_val,
                        camera_matrix_k=k_mat.tolist() if k_mat is not None else None,
                        pnlcalib_status=pnl_status,
                        pnlcalib_ms=pnl_ms,
                    )

        # 2) Pitch-Polygon-Masked LK Optical-Flow Coasting Path (Audit U2, pre-downscaled 480x270)
        if curr_gray_small is None:
            curr_gray_small = self._to_small_gray(frame_bgr, max_w=480)
        if (
            not is_cut
            and self._last_h_i2p is not None
            and self._prev_gray_small is not None
            and self._coasting_frames < self.cfg.max_coast_frames
        ):
            sh, sw = curr_gray_small.shape[:2]
            sx_l, sy_l = sw / float(img_w), sh / float(img_h)
            s_mat = np.array([[sx_l, 0.0, 0.0], [0.0, sy_l, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            s_inv = np.array([[1.0 / sx_l, 0.0, 0.0], [0.0, 1.0 / sy_l, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            boxes_s = (
                [(x1 * sx_l, y1 * sy_l, x2 * sx_l, y2 * sy_l) for x1, y1, x2, y2 in actor_bboxes]
                if actor_bboxes else None
            )
            h_small_new, fb_err = propagate_homography_lk(
                self._prev_gray_small,
                curr_gray_small,
                self._last_h_i2p @ s_inv,
                exclude_bboxes=boxes_s,
                fb_max_err_px=self.cfg.lk_fb_max_err_px * sx_l,
                min_matches=self.cfg.lk_min_matches,
                max_ndc_cond=self.cfg.max_ndc_cond,
                lk_max_width=640,
            )
            if h_small_new is not None:
                h_lk = h_small_new @ s_mat
                if abs(h_lk[2, 2]) > 1e-12:
                    h_lk = h_lk / h_lk[2, 2]
                self._coasting_frames += 1
                self._last_h_i2p = h_lk
                fb_full_px = fb_err / max(sx_l, 1e-6)
                self._last_lk_fb_err = fb_full_px
                self._last_reproj_err = float(max(0.0, self._last_reproj_err + fb_full_px * 0.5))
                self._prev_gray_small = curr_gray_small
                if self.cfg.adaptive_keyframe:
                    c_pt = project_point_homography(h_lk, img_w * 0.5, img_h * 0.5)
                    pan_m = (
                        abs(c_pt[0] - self._last_center_x)
                        if (c_pt is not None and self._last_center_x is not None)
                        else 0.0
                    )
                    if c_pt is not None:
                        self._last_center_x = c_pt[0]
                    if (
                        fb_full_px >= self.cfg.adaptive_lk_err_trigger_px
                        or pan_m >= self.cfg.adaptive_pan_trigger_m
                    ):
                        self._force_next_neural = True
                c_status: CalibStatus = (
                    "success" if self._coasting_frames <= self.cfg.low_conf_coast_threshold else "low_confidence"
                )
                return PitchCalibrationResult(
                    calibration_status=c_status,
                    reprojection_error_pixels=self._last_reproj_err,
                    homography_img_to_pitch=h_lk.tolist(),
                    detected_keypoints=[],
                    coasting_frames=self._coasting_frames,
                    radial_k1=self._last_k1,
                    camera_matrix_k=self._last_k.tolist() if self._last_k is not None else None,
                )

        # 3) Immediate Neural Recovery when LK failed on a coasting frame (A6: prevents LK dropout dips!)
        if not should_run_neural and has_neural:
            self._frame_idx = max(0, self._frame_idx - 1)
            return self.calibrate_frame(
                frame_bgr,
                actor_bboxes=actor_bboxes,
                force_neural=True,
                run_pnlcalib_polish=run_pnlcalib_polish,
                precomputed_bhatt=0.0,
                frame_540_bgr=frame_540_bgr,
                frame_lk_gray=curr_gray_small,
            )

        # 4) Clean Failure Fallback (finite SCHEMA_C5 contract)
        self._prev_gray_small = curr_gray_small
        fallback_h = self._last_h_i2p if self._last_h_i2p is not None else np.eye(3, dtype=np.float64)
        return PitchCalibrationResult(
            calibration_status="failed",
            reprojection_error_pixels=999.0,
            homography_img_to_pitch=fallback_h.tolist(),
            detected_keypoints=[],
            coasting_frames=self._coasting_frames,
            radial_k1=0.0,
            camera_matrix_k=None,
        )
