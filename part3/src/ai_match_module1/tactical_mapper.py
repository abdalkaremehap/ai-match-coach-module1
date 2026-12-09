"""Stage 5: Guarded 2D Tactical Mapping, Ballistic Ball Coasting & FOV-Masked Formations.

Implements:
- Shared (K, k1) radial undistortion synced with Stage 4A before homography projection.
- Bottom-border slide-clamping guard & apron-preserving projection ([-3..108] x [-3..71]).
- Per-track causal 2D constant-velocity Kalman filter (speed <= 12 m/s, heading [0..360)).
- Ball airborne-suspect guard & <=5-frame quadratic ballistic coasting (speed <= 45 m/s).
- Centroid-relative FOV-masked 2D Hungarian formation matcher (4-3-3, 4-4-2, 4-2-3-1,
  3-5-2, 3-4-3, 5-3-2, 4-1-4-1) + defensive line, compactness, stretch & Voronoi control.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ai_match_module1 import PITCH_LENGTH_M, PITCH_WIDTH_M
from ai_match_module1.contracts import (
    APRON_MARGIN_M,
    MAX_BALL_SPEED_MPS,
    MAX_PLAYER_SPEED_MPS,
    BallState2D,
    CalibStatus,
    ClusteredEntity,
    FrameTacticalOutput,
    MappedActor2D,
    PipelineMode,
    PitchCalibrationResult,
    TeamTacticalStats,
    clamp_to_fifa_pitch,
    invert_homography_safely,
    is_within_pitch_apron,
    project_point_homography,
)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class TacticalMapperConfig:
    """Runtime configuration for Stage 5 2D Tactical Mapping & Formations."""

    fps: float = 25.0
    apron_margin_m: float = APRON_MARGIN_M

    # Causal 2D Kalman filter noise
    process_noise_pos: float = 0.08
    process_noise_vel: float = 1.8
    meas_noise_base: float = 0.35
    meas_noise_low_conf_mult: float = 3.0
    max_plausible_jump_mps: float = 18.0

    # Ballistic ball coasting & airborne guard
    max_ball_coast_frames: int = 5
    ball_airborne_speed_mps: float = 32.0
    ball_history_len: int = 6

    # FOV-masked 2D Hungarian formation matching
    min_outfield_for_formation: int = 6
    formation_hysteresis_frames: int = 15

    # Stale track cleanup (bounded memory)
    stale_track_max_age_frames: int = 1500

    # Dynamic Off-Screen Player Memory Bank & Broadcast Close-Up Hold Guard (A9 FPS-normalized)
    enable_offscreen_memory: bool = True
    memory_ttl_outfield_sec: float = 15.0
    memory_ttl_gk_sec: float = 35.0
    memory_ttl_ref_sec: float = 8.0
    memory_formation_max_age_sec: float = 12.0
    memory_in_fov_evict_frames: int = 12
    memory_absorb_radius_m: float = 3.0  # A9: Tightened 6.5m -> 3.0m to prevent absorbing teammates in crowded boxes
    hold_state_on_calib_failed: bool = True
    closeup_hold_min_fail_frames: int = 8
    max_hold_sec: float = 5.0            # A9: Cap frozen close-up hold so long replays don't stream stale coords forever
    kalman_jump_floor_m: float = 2.2     # A9: Tightened 3.5m -> 2.2m (with 5-frame latch-up recovery intact)


# =============================================================================
# Canonical Formation Templates (10 Outfield Slots, Attacking +X Left -> Right)
# Normalized to x in [0, 1] (back -> front), y in [0, 1] (top -> bottom)
# =============================================================================

FORMATION_TEMPLATES: dict[str, np.ndarray] = {
    "4-3-3": np.array(
        [
            [0.20, 0.14], [0.18, 0.38], [0.18, 0.62], [0.20, 0.86],  # Back 4
            [0.48, 0.25], [0.44, 0.50], [0.48, 0.75],                # Mid 3
            [0.78, 0.18], [0.84, 0.50], [0.78, 0.82],                # Front 3
        ],
        dtype=np.float64,
    ),
    "4-4-2": np.array(
        [
            [0.20, 0.14], [0.18, 0.38], [0.18, 0.62], [0.20, 0.86],  # Back 4
            [0.52, 0.14], [0.48, 0.38], [0.48, 0.62], [0.52, 0.86],  # Mid 4
            [0.82, 0.36], [0.82, 0.64],                              # Front 2
        ],
        dtype=np.float64,
    ),
    "4-2-3-1": np.array(
        [
            [0.18, 0.14], [0.16, 0.38], [0.16, 0.62], [0.18, 0.86],  # Back 4
            [0.40, 0.35], [0.40, 0.65],                              # Double pivot 2
            [0.64, 0.18], [0.64, 0.50], [0.64, 0.82],                # AM 3
            [0.86, 0.50],                                            # Striker 1
        ],
        dtype=np.float64,
    ),
    "3-5-2": np.array(
        [
            [0.18, 0.24], [0.16, 0.50], [0.18, 0.76],                # Back 3
            [0.50, 0.10], [0.44, 0.32], [0.42, 0.50], [0.44, 0.68], [0.50, 0.90],  # Mid 5
            [0.82, 0.36], [0.82, 0.64],                              # Front 2
        ],
        dtype=np.float64,
    ),
    "3-4-3": np.array(
        [
            [0.18, 0.24], [0.16, 0.50], [0.18, 0.76],                # Back 3
            [0.50, 0.12], [0.46, 0.38], [0.46, 0.62], [0.50, 0.88],  # Mid 4
            [0.80, 0.18], [0.84, 0.50], [0.80, 0.82],                # Front 3
        ],
        dtype=np.float64,
    ),
    "5-3-2": np.array(
        [
            [0.24, 0.10], [0.16, 0.30], [0.15, 0.50], [0.16, 0.70], [0.24, 0.90],  # Back 5
            [0.50, 0.26], [0.48, 0.50], [0.50, 0.74],                # Mid 3
            [0.82, 0.36], [0.82, 0.64],                              # Front 2
        ],
        dtype=np.float64,
    ),
    "4-1-4-1": np.array(
        [
            [0.18, 0.14], [0.16, 0.38], [0.16, 0.62], [0.18, 0.86],  # Back 4
            [0.36, 0.50],                                            # DM 1
            [0.60, 0.14], [0.58, 0.38], [0.58, 0.62], [0.60, 0.86],  # Mid 4
            [0.86, 0.50],                                            # Striker 1
        ],
        dtype=np.float64,
    ),
}


# =============================================================================
# Causal 2D Constant-Velocity Kalman Filter (Players / Referees)
# =============================================================================


class _TrackKalman2D:
    """Lightweight causal 2D constant-velocity Kalman filter [x, y, vx, vy] using true timestamp_ms dt (A7)."""

    def __init__(self, x: float, y: float, frame_id: int, timestamp_ms: float | None = None) -> None:
        self.state = np.array([float(x), float(y), 0.0, 0.0], dtype=np.float64)
        self.cov = np.diag([1.0, 1.0, 9.0, 9.0]).astype(np.float64)
        self.last_frame_id = frame_id
        self.last_timestamp_ms: float | None = float(timestamp_ms) if timestamp_ms is not None else None
        self.last_heading_deg = 0.0
        self._consec_rejects: int = 0

    def update(
        self,
        meas_x: float | None,
        meas_y: float | None,
        frame_id: int,
        cfg: TacticalMapperConfig,
        low_conf: bool = False,
        timestamp_ms: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Predict + update using true timestamp_ms dt & continuous velocity decay; returns (x, y, speed_mps, heading_deg)."""
        df = max(1, frame_id - self.last_frame_id)
        if timestamp_ms is not None and self.last_timestamp_ms is not None:
            dt_raw = (float(timestamp_ms) - self.last_timestamp_ms) * 0.001
            dt = min(max(dt_raw, 1e-3), 1.0) if dt_raw > 1e-4 else min(float(df) / max(cfg.fps, 1.0), 1.0)
        else:
            dt = min(float(df) / max(cfg.fps, 1.0), 1.0)

        # Continuous FPS-invariant velocity decay (exact 0.92 at 25 FPS, invariant across 25/30 FPS & drops)
        vel_decay = 0.92 ** (dt * 25.0)
        f_mat = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, vel_decay, 0.0],
                [0.0, 0.0, 0.0, vel_decay],
            ],
            dtype=np.float64,
        )
        q_mat = np.diag(
            [
                cfg.process_noise_pos * dt,
                cfg.process_noise_pos * dt,
                cfg.process_noise_vel * dt,
                cfg.process_noise_vel * dt,
            ]
        )
        pred_s = f_mat @ self.state
        pred_p = f_mat @ self.cov @ f_mat.T + q_mat

        accept = meas_x is not None and meas_y is not None and math.isfinite(meas_x) and math.isfinite(meas_y)
        reinit = False
        if accept:
            assert meas_x is not None and meas_y is not None
            jump_dist = math.hypot(meas_x - pred_s[0], meas_y - pred_s[1])
            # Reject brief 1-4 frame homography teleport spikes (> max(kalman_jump_floor_m, max_plausible_jump_mps*dt)),
            # but recover cleanly if >= 5 consecutive valid observations confirm the true position
            # (prevents permanent Kalman latch-up after an initial bad homography frame).
            if dt <= 0.15 and jump_dist > max(cfg.kalman_jump_floor_m, cfg.max_plausible_jump_mps * dt):
                self._consec_rejects += 1
                if self._consec_rejects >= 5:
                    reinit = True
                    self._consec_rejects = 0
                else:
                    accept = False
            else:
                self._consec_rejects = 0

        if reinit:
            assert meas_x is not None and meas_y is not None
            self.state = np.array([float(meas_x), float(meas_y), 0.0, 0.0], dtype=np.float64)
            self.cov = np.diag([1.0, 1.0, 9.0, 9.0]).astype(np.float64)
        elif accept:
            assert meas_x is not None and meas_y is not None
            z = np.array([meas_x, meas_y], dtype=np.float64)
            h_obs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
            r_scale = cfg.meas_noise_base * (cfg.meas_noise_low_conf_mult if low_conf else 1.0)
            r_mat = np.diag([r_scale, r_scale])
            y_res = z - h_obs @ pred_s
            s_mat = h_obs @ pred_p @ h_obs.T + r_mat
            k_gain = pred_p @ h_obs.T @ np.linalg.inv(s_mat)
            self.state = pred_s + k_gain @ y_res
            self.cov = (np.eye(4) - k_gain @ h_obs) @ pred_p
        else:
            self.state = pred_s
            self.cov = pred_p

        self.last_frame_id = frame_id
        if timestamp_ms is not None:
            self.last_timestamp_ms = float(timestamp_ms)

        vx, vy = float(self.state[2]), float(self.state[3])
        speed = math.hypot(vx, vy)
        if speed > MAX_PLAYER_SPEED_MPS:
            scale = MAX_PLAYER_SPEED_MPS / speed
            vx *= scale
            vy *= scale
            self.state[2], self.state[3] = vx, vy
            speed = MAX_PLAYER_SPEED_MPS
        if speed >= 0.4:
            self.last_heading_deg = float(math.degrees(math.atan2(vy, vx)) % 360.0)
        return float(self.state[0]), float(self.state[1]), float(speed), self.last_heading_deg


# =============================================================================
# Ballistic Ball Tracker (<= 5-frame Quadratic Coasting + Airborne Suspect Guard)
# =============================================================================


class _BallTracker2D:
    """Tracks the ball in 2D pitch coordinates with timestamp-driven ballistic coasting & v(t) airborne cue (A7/A8)."""

    def __init__(self, cfg: TacticalMapperConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        # Each entry: (frame_id, timestamp_s, pitch_x, pitch_y, img_v_px_or_None)
        self._history: deque[tuple[int, float, float, float, float | None]] = deque(maxlen=self.cfg.ball_history_len)
        self._last_x: float = PITCH_LENGTH_M * 0.5
        self._last_y: float = PITCH_WIDTH_M * 0.5
        self._last_speed: float = 0.0
        self._coast_frames: int = 0
        self._has_ever_detected: bool = False

    def _detect_vertical_arc_airborne(self, img_h: int) -> bool:
        """Detect lofted airborne ball from downward-opening image-plane parabola v(t) = a*t^2 + b*t + c (A8)."""
        pts = [(t_s, v_px) for _, t_s, _, _, v_px in self._history if v_px is not None]
        if len(pts) < 4:
            return False
        ts = np.array([p[0] - pts[0][0] for p in pts], dtype=np.float64)
        vs = np.array([p[1] for p in pts], dtype=np.float64)
        span_t = float(ts[-1] - ts[0])
        if span_t < 0.08 or span_t > 0.75 or len(np.unique(np.round(ts, 4))) < 4:
            return False
        try:
            a_coef, _, _ = np.polyfit(ts, vs, 2)
        except Exception:
            return False
        # Downward +y in image coords -> gravity acceleration produces positive 2*a_coef
        accel_px_s2 = 2.0 * float(a_coef)
        # Require strong gravity curvature AND clear upward arc rise above chord midpoint
        chord_mid = 0.5 * (vs[0] + vs[-1])
        arc_rise = float(chord_mid - np.min(vs))
        return (accel_px_s2 > 0.32 * float(img_h)) and (arc_rise > 0.006 * float(img_h))

    def update(
        self,
        meas_xy: tuple[float, float] | None,
        frame_id: int,
        timestamp_ms: float | None = None,
        ball_pixel_xy: tuple[float, float] | None = None,
        image_height: int = 1080,
    ) -> BallState2D:
        fps = max(self.cfg.fps, 1.0)
        t_sec = float(timestamp_ms) * 0.001 if timestamp_ms is not None else float(frame_id) / fps

        if meas_xy is not None and is_within_pitch_apron(meas_xy[0], meas_xy[1], margin_m=self.cfg.apron_margin_m + 2.0):
            bx, by = float(meas_xy[0]), float(meas_xy[1])
            img_v = float(ball_pixel_xy[1]) if ball_pixel_xy is not None else None
            speed = 0.0
            airborne = False
            if self._history:
                prev_f, prev_t, prev_x, prev_y, _ = self._history[-1]
                dt_raw = t_sec - prev_t
                dt = min(max(dt_raw, 1e-3), 1.0) if dt_raw > 1e-4 else max(1, frame_id - prev_f) / fps
                raw_speed = math.hypot(bx - prev_x, by - prev_y) / dt
                if raw_speed > self.cfg.ball_airborne_speed_mps:
                    airborne = True
                speed = min(raw_speed, MAX_BALL_SPEED_MPS)

            self._history.append((frame_id, t_sec, bx, by, img_v))
            if not airborne and self._detect_vertical_arc_airborne(image_height):
                airborne = True

            # A7: When ball is airborne (Z > 0), Z=0 homography displaces ground (x, y) along the camera ray;
            # propagate ground (x, y) via velocity-damped linear extrapolation from prior ground state instead!
            out_x, out_y = bx, by
            if airborne and len(self._history) >= 2:
                pred_x, pred_y, pred_spd = self._predict_ballistic(frame_id, t_sec)
                out_x, out_y = clamp_to_fifa_pitch(pred_x, pred_y)
                speed = min(max(speed, pred_spd), MAX_BALL_SPEED_MPS)

            self._last_x, self._last_y, self._last_speed = out_x, out_y, speed
            self._coast_frames = 0
            self._has_ever_detected = True
            return BallState2D(
                is_detected=True,
                pitch_x_meters=out_x,
                pitch_y_meters=out_y,
                speed_meters_per_sec=speed,
                coasting_frames=0,
                is_airborne_suspected=airborne,
            )

        # Ball missed: FPS-normalized quadratic ballistic coasting (default 5f @ 25fps = 0.20s)
        max_coast_eff = max(1, int(round(self.cfg.max_ball_coast_frames * (fps / 25.0))))
        if self._has_ever_detected and self._coast_frames < max_coast_eff:
            self._coast_frames += 1
            pred_x, pred_y, pred_spd = self._predict_ballistic(frame_id, t_sec)
            cx, cy = clamp_to_fifa_pitch(pred_x, pred_y)
            self._last_x, self._last_y, self._last_speed = cx, cy, min(pred_spd, MAX_BALL_SPEED_MPS)
            return BallState2D(
                is_detected=False,
                pitch_x_meters=cx,
                pitch_y_meters=cy,
                speed_meters_per_sec=self._last_speed,
                coasting_frames=self._coast_frames,
                is_airborne_suspected=False,
            )

        # Past coasting cap or never detected: hold last finite position with speed=0
        return BallState2D(
            is_detected=False,
            pitch_x_meters=self._last_x,
            pitch_y_meters=self._last_y,
            speed_meters_per_sec=0.0,
            coasting_frames=self._coast_frames,
            is_airborne_suspected=False,
        )

    def _predict_ballistic(self, frame_id: int, t_sec: float) -> tuple[float, float, float]:
        n = len(self._history)
        if n == 0:
            return self._last_x, self._last_y, 0.0
        if n == 1:
            return self._history[-1][2], self._history[-1][3], 0.0

        fps = max(self.cfg.fps, 1.0)
        t0 = self._history[0][1]
        ts = np.array([t_h - t0 for _, t_h, _, _, _ in self._history], dtype=np.float64)
        if float(ts[-1] - ts[0]) < 1e-4:
            f0 = self._history[0][0]
            ts = np.array([(f - f0) / fps for f, _, _, _, _ in self._history], dtype=np.float64)
            t_q = float(frame_id - f0) / fps
        else:
            t_q = max(float(ts[-1]) + 1e-3, t_sec - t0)
        xs = np.array([x for _, _, x, _, _ in self._history], dtype=np.float64)
        ys = np.array([y for _, _, _, y, _ in self._history], dtype=np.float64)

        # Quadratic fit when >= 3 distinct time samples exist, else linear
        deg = 2 if (n >= 3 and len(np.unique(np.round(ts, 4))) >= 3) else 1
        try:
            px_coef = np.polyfit(ts, xs, deg)
            py_coef = np.polyfit(ts, ys, deg)
            pred_x = float(np.polyval(px_coef, t_q))
            pred_y = float(np.polyval(py_coef, t_q))
            vx = float(np.polyval(np.polyder(px_coef), t_q))
            vy = float(np.polyval(np.polyder(py_coef), t_q))
            spd = math.hypot(vx, vy)
            if math.isfinite(pred_x) and math.isfinite(pred_y) and math.isfinite(spd):
                return pred_x, pred_y, spd
        except Exception:
            pass
        return self._last_x, self._last_y, 0.0


# =============================================================================
# Geometry Helpers (Undistortion, FOV Polygon, Formation Matcher, Voronoi)
# =============================================================================


def undistort_pixel_if_needed(
    px: float,
    py: float,
    camera_matrix_k: np.ndarray | list[list[float]] | None,
    radial_k1: float,
) -> tuple[float, float]:
    """Apply exact shared (K, k1) undistortion matching Stage 4A before projecting via H."""
    if camera_matrix_k is None or abs(radial_k1) < 1e-6:
        return (px, py)
    k_mat = np.asarray(camera_matrix_k, dtype=np.float64)
    if k_mat.shape != (3, 3) or not np.all(np.isfinite(k_mat)):
        return (px, py)
    dist = np.array([float(radial_k1), 0.0, 0.0, 0.0], dtype=np.float64)
    pts = np.array([[[float(px), float(py)]]], dtype=np.float64)
    undist = cv2.undistortPoints(pts, k_mat, dist, P=k_mat)
    ux, uy = float(undist[0, 0, 0]), float(undist[0, 0, 1])
    if math.isfinite(ux) and math.isfinite(uy):
        return (ux, uy)
    return (px, py)


def compute_camera_fov_pitch_bounds(
    h_img_to_pitch: np.ndarray, img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    """Estimate visible pitch bounding box (x_min, x_max, y_min, y_max) from image corners/edges."""
    sample_img = [
        (0.0, 0.0), (img_w * 0.5, 0.0), (float(img_w), 0.0),
        (0.0, img_h * 0.5), (float(img_w), img_h * 0.5),
        (0.0, float(img_h)), (img_w * 0.5, float(img_h)), (float(img_w), float(img_h)),
    ]
    xs, ys = [], []
    for ix, iy in sample_img:
        pt = project_point_homography(h_img_to_pitch, ix, iy)
        if pt is not None and -30.0 <= pt[0] <= PITCH_LENGTH_M + 30.0 and -30.0 <= pt[1] <= PITCH_WIDTH_M + 30.0:
            xs.append(min(max(pt[0], 0.0), PITCH_LENGTH_M))
            ys.append(min(max(pt[1], 0.0), PITCH_WIDTH_M))
    if len(xs) < 2:
        return (0.0, PITCH_LENGTH_M, 0.0, PITCH_WIDTH_M)
    return (min(xs), max(xs), min(ys), max(ys))


_FORMATION_TEMPLATES_NORM: list[tuple[str, np.ndarray]] = [
    (
        name,
        (tmpl - tmpl.mean(axis=0)) / np.maximum(tmpl.std(axis=0), 1e-4),
    )
    for name, tmpl in FORMATION_TEMPLATES.items()
]


def _fast_percentile_sorted(vals_sorted: np.ndarray, q: float) -> float:
    """Exact NumPy-compatible linear-interpolated percentile on a pre-sorted 1D array (~40x faster)."""
    n = len(vals_sorted)
    if n == 1:
        return float(vals_sorted[0])
    pos = (q * 0.01) * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(vals_sorted[lo] + frac * (vals_sorted[hi] - vals_sorted[lo]))


def match_formation_hungarian_fov(
    outfield_xy: np.ndarray,
    attacking_right: bool,
    fov_bounds: tuple[float, float, float, float] | None = None,
    min_players: int = 6,
) -> tuple[str, float]:
    """Centroid-relative FOV-masked 2D Hungarian formation matcher.

    Matches N (6..10) visible outfield players to the 10-slot canonical formation templates
    using optimal 1-to-1 linear_sum_assignment over normalized centroid-relative coordinates.
    """
    n = len(outfield_xy)
    if n < min_players:
        return "unknown", 0.0

    pts = np.asarray(outfield_xy, dtype=np.float64).copy()
    if not attacking_right:
        pts[:, 0] = PITCH_LENGTH_M - pts[:, 0]
        pts[:, 1] = PITCH_WIDTH_M - pts[:, 1]

    # Centroid-relative normalization (translation & team-compactness invariant)
    p_mean = pts.mean(axis=0)
    p_std = np.maximum(pts.std(axis=0), np.array([6.0, 5.0]))
    pts_norm = (pts - p_mean) / p_std

    # Determine visible normalized X range if FOV bounds are supplied (for FOV masking)
    fov_x_min, fov_x_max = 0.0, PITCH_LENGTH_M
    check_fov = False
    if fov_bounds is not None:
        fx0, fx1, _, _ = fov_bounds
        if not attacking_right:
            fov_x_min, fov_x_max = PITCH_LENGTH_M - fx1, PITCH_LENGTH_M - fx0
        else:
            fov_x_min, fov_x_max = fx0, fx1
        check_fov = (fov_x_max - fov_x_min) < 85.0

    best_name = "unknown"
    best_cost = float("inf")
    second_cost = float("inf")

    for name, tmpl_norm in _FORMATION_TEMPLATES_NORM:
        # Pairwise Euclidean cost matrix (N_visible x 10_slots)
        dx = pts_norm[:, 0:1] - tmpl_norm[None, :, 0]
        dy = pts_norm[:, 1:2] - tmpl_norm[None, :, 1]
        cost_mat = np.hypot(dx, dy)

        # Mild FOV penalty for matching a visible player to a slot clearly outside camera FOV
        if check_fov:
            est_slot_x = p_mean[0] + tmpl_norm[:, 0] * p_std[0]
            out_fov = (est_slot_x < fov_x_min - 8.0) | (est_slot_x > fov_x_max + 8.0)
            if np.any(out_fov) and int((~out_fov).sum()) >= min(n, 10):
                cost_mat[:, out_fov] += 0.75

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        # A8: Eliminate partial-FOV standardization bias! When < 9 players are visible, re-align
        # the matched template subset by its OWN mean & std (so 6 zoomed players aren't stretched to 10-slot span)
        if n < 9:
            tmpl_raw = FORMATION_TEMPLATES[name]
            sub_tmpl = tmpl_raw[col_ind]
            sub_mean = sub_tmpl.mean(axis=0)
            sub_std = np.maximum(sub_tmpl.std(axis=0), np.array([0.12, 0.12]))
            sub_norm = (sub_tmpl - sub_mean) / sub_std
            mean_cost = float(np.mean(np.hypot(pts_norm[row_ind, 0] - sub_norm[:, 0], pts_norm[row_ind, 1] - sub_norm[:, 1])))
        else:
            mean_cost = float(cost_mat[row_ind, col_ind].mean())
        if mean_cost < best_cost:
            second_cost = best_cost
            best_cost = mean_cost
            best_name = name
        elif mean_cost < second_cost:
            second_cost = mean_cost

    # Calibrated confidence in [0, 1] from fit quality + margin vs runner-up
    fit_score = math.exp(-0.75 * best_cost)
    margin_bonus = min(0.25, max(0.0, (second_cost - best_cost) * 1.2))
    conf = float(min(max(fit_score + margin_bonus, 0.0), 0.99))
    return best_name, conf


_VORONOI_GRID: np.ndarray = np.stack(
    np.meshgrid(
        np.linspace(2.5, PITCH_LENGTH_M - 2.5, 21, dtype=np.float64),
        np.linspace(2.5, PITCH_WIDTH_M - 2.5, 14, dtype=np.float64),
    ),
    axis=-1,
).reshape(-1, 2)


def compute_voronoi_control_pct(
    team_a_xy: np.ndarray,
    team_b_xy: np.ndarray,
    fov_bounds: tuple[float, float, float, float] | None = None,
) -> tuple[float, float]:
    """Fast precomputed coarse-grid (21x14 = 294 cells) FOV-masked Euclidean Voronoi pitch control % (A8)."""
    if len(team_a_xy) == 0 and len(team_b_xy) == 0:
        return (50.0, 50.0)
    if len(team_a_xy) == 0:
        return (0.0, 100.0)
    if len(team_b_xy) == 0:
        return (100.0, 0.0)

    grid = _VORONOI_GRID
    if fov_bounds is not None:
        fx0, fx1, fy0, fy1 = fov_bounds
        in_fov = (
            (grid[:, 0] >= fx0 - 2.5)
            & (grid[:, 0] <= fx1 + 2.5)
            & (grid[:, 1] >= fy0 - 2.5)
            & (grid[:, 1] <= fy1 + 2.5)
        )
        if int(in_fov.sum()) >= 12:
            grid = grid[in_fov]

    da = np.min(np.sum((grid[:, None, :] - team_a_xy[None, :, :]) ** 2, axis=-1), axis=1)
    db = np.min(np.sum((grid[:, None, :] - team_b_xy[None, :, :]) ** 2, axis=-1), axis=1)
    pct_a = float(100.0 * np.mean(da <= db))
    return (round(pct_a, 2), round(100.0 - pct_a, 2))


# =============================================================================
# Main Stage 5 Class: TacticalMapper2D
# =============================================================================


@dataclass
class _ActorMemory:
    """Short-term spatial memory for an actor that exited the broadcast camera FOV."""

    track_id: int
    team_id: Literal["team_A", "team_B", "neutral"]
    side_label: Literal["left", "right", "neutral", "none"]
    role: Literal["outfield_player", "goalkeeper", "referee"]
    bbox_xyxy: tuple[float, float, float, float]
    x: float
    y: float
    vx: float
    vy: float
    heading_deg: float
    last_seen_frame: int
    last_seen_ts_ms: float
    in_fov_miss_streak: int = 0


def _point_in_camera_fov(
    h_p2i: np.ndarray | None,
    x_m: float,
    y_m: float,
    img_w: int,
    img_h: int,
    margin_px: float = 35.0,
) -> bool:
    """Return True if pitch point (x_m, y_m) projects cleanly inside the current broadcast frame."""
    if h_p2i is None:
        return False
    pt = project_point_homography(h_p2i, x_m, y_m)
    if pt is None:
        return False
    return (margin_px <= pt[0] <= (img_w - margin_px)) and (margin_px <= pt[1] <= (img_h - margin_px))


class TacticalMapper2D:
    """Guarded 2D tactical pitch mapper, Kalman smoother, off-screen memory & formation analyzer."""

    def __init__(self, config: TacticalMapperConfig | None = None) -> None:
        self.cfg = config or TacticalMapperConfig()
        self._ball_tracker = _BallTracker2D(self.cfg)
        self.reset()

    def reset(self) -> None:
        """Clear all player/ball filter, off-screen memory, and formation hysteresis states."""
        self._track_filters: dict[int, _TrackKalman2D] = {}
        self._actor_memory: dict[int, _ActorMemory] = {}
        self._prev_team_cx: dict[str, float] = {}
        self._prev_frame_ts_ms: float | None = None
        self._last_valid_output: FrameTacticalOutput | None = None
        self._consec_calib_fail: int = 0
        self._ball_tracker.reset()
        self._form_hist_a: deque[str] = deque(maxlen=self.cfg.formation_hysteresis_frames)
        self._form_hist_b: deque[str] = deque(maxlen=self.cfg.formation_hysteresis_frames)

    def _project_entity_footpoint(
        self,
        entity: ClusteredEntity,
        h_img_to_pitch: np.ndarray,
        img_w: int,
        img_h: int,
        camera_k: list[list[float]] | None,
        radial_k1: float,
    ) -> tuple[float, float] | None:
        """Project footpoint with shared (K, k1) undistortion + bottom-border slide-clamping guard."""
        px, py = entity.bottom_center_pixel
        x1, y1, x2, y2 = entity.bbox_xyxy
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)

        # A8: Bottom-border slide-clamping guard — protect BOTH cropped-legs AND upright ankle-cropped actors
        near_bottom_edge = (y2 >= img_h - 4.0)
        ux, uy = undistort_pixel_if_needed(px, py, camera_k, radial_k1)
        pt = project_point_homography(h_img_to_pitch, ux, uy)
        if pt is None:
            return None

        xm, ym = pt
        if near_bottom_edge:
            xm = min(max(xm, -self.cfg.apron_margin_m), PITCH_LENGTH_M + self.cfg.apron_margin_m)
            ym = min(max(ym, -self.cfg.apron_margin_m), PITCH_WIDTH_M + self.cfg.apron_margin_m)
            return (xm, ym)

        if not is_within_pitch_apron(xm, ym, margin_m=self.cfg.apron_margin_m + 3.0):
            # Clamp slightly outside apron if valid actor, reject extreme singularities (>15m out)
            if -15.0 <= xm <= PITCH_LENGTH_M + 15.0 and -15.0 <= ym <= PITCH_WIDTH_M + 15.0:
                xm = min(max(xm, -self.cfg.apron_margin_m), PITCH_LENGTH_M + self.cfg.apron_margin_m)
                ym = min(max(ym, -self.cfg.apron_margin_m), PITCH_WIDTH_M + self.cfg.apron_margin_m)
                return (xm, ym)
            return None
        return (xm, ym)

    def _compute_team_stats(
        self,
        actors: list[MappedActor2D],
        team_key: Literal["team_A", "team_B"],
        voronoi_pct: float,
        fov_bounds: tuple[float, float, float, float],
        hist_deque: deque[str],
    ) -> TeamTacticalStats:
        outfield = [a for a in actors if a.team_id == team_key and a.role == "outfield_player"]
        if not outfield:
            return TeamTacticalStats(voronoi_control_pct=voronoi_pct)

        xy = np.array([[a.pitch_x_meters, a.pitch_y_meters] for a in outfield], dtype=np.float64)
        cx, cy = float(xy[:, 0].mean()), float(xy[:, 1].mean())
        # Infer attacking direction from side_label ('left' defends X=0 -> attacks +X)
        sides = [a.side_label for a in outfield if a.side_label in ("left", "right")]
        attacking_right = True if not sides else (sides.count("left") >= sides.count("right"))

        xs_sorted = np.sort(xy[:, 0])
        ys_sorted = np.sort(xy[:, 1])
        if attacking_right:
            def_line = _fast_percentile_sorted(xs_sorted, 15.0)
        else:
            def_line = PITCH_LENGTH_M - _fast_percentile_sorted(xs_sorted, 85.0)
        compact_x = (
            _fast_percentile_sorted(xs_sorted, 90.0) - _fast_percentile_sorted(xs_sorted, 10.0)
            if len(xs_sorted) >= 2
            else 0.0
        )
        stretch_y = (
            _fast_percentile_sorted(ys_sorted, 90.0) - _fast_percentile_sorted(ys_sorted, 10.0)
            if len(ys_sorted) >= 2
            else 0.0
        )

        raw_form, form_conf = match_formation_hungarian_fov(
            xy,
            attacking_right=attacking_right,
            fov_bounds=fov_bounds,
            min_players=self.cfg.min_outfield_for_formation,
        )
        if raw_form != "unknown":
            hist_deque.append(raw_form)
        stable_form = Counter(hist_deque).most_common(1)[0][0] if hist_deque else raw_form

        return TeamTacticalStats(
            formation=stable_form,
            formation_confidence=form_conf,
            outfield_count=len(outfield),
            centroid_meters=(cx, cy),
            defensive_line_depth_m=max(0.0, def_line),
            longitudinal_compactness_m=max(0.0, compact_x),
            lateral_stretch_m=max(0.0, stretch_y),
            voronoi_control_pct=voronoi_pct,
        )

    def _prune_stale(self, frame_id: int) -> None:
        if len(self._track_filters) <= 64:
            return
        stale = [
            tid for tid, kf in self._track_filters.items()
            if (frame_id - kf.last_frame_id) > self.cfg.stale_track_max_age_frames
        ]
        for tid in stale:
            del self._track_filters[tid]

    def map_frame(
        self,
        match_id: str,
        frame_id: int,
        timestamp_ms: float,
        entities: list[ClusteredEntity],
        smoothed_h_img_to_pitch: np.ndarray | list[list[float]],
        calib_result: PitchCalibrationResult | None = None,
        image_width: int = 1920,
        image_height: int = 1080,
        mode: PipelineMode = "LIVE",
        cut_detected: bool = False,
    ) -> FrameTacticalOutput:
        """Map all clustered entities & ball to 2D FIFA pitch coordinates + team tactical state."""
        # A8: Propagate Stage 4B camera cuts to reset Kalman & ball trackers cleanly (no false teleport rejects!)
        if cut_detected:
            self._track_filters.clear()
            self._ball_tracker.reset()

        h_mat = np.asarray(smoothed_h_img_to_pitch, dtype=np.float64)
        calib_status: CalibStatus = calib_result.calibration_status if calib_result is not None else "success"
        low_conf = calib_status != "success"
        cam_k = calib_result.camera_matrix_k if calib_result is not None else None
        k1 = float(calib_result.radial_k1) if calib_result is not None else 0.0

        # A9: FPS-normalize frame-count thresholds cleanly relative to canonical 25 FPS
        fps_ratio = max(self.cfg.fps, 1.0) / 25.0
        min_fail_frames = max(1, int(round(self.cfg.closeup_hold_min_fail_frames * fps_ratio)))
        max_hold_frames = max(min_fail_frames + 1, int(round(self.cfg.max_hold_sec * max(self.cfg.fps, 1.0))))

        # Broadcast close-up / replay guard with temporal hysteresis & bounded max_hold_sec (A9):
        # Brief keyframe misses keep projecting smoothly via SL(3) H; sustained close-ups hold up to max_hold_sec!
        if calib_status == "failed":
            self._consec_calib_fail += 1
        else:
            self._consec_calib_fail = 0

        if (
            self._consec_calib_fail >= min_fail_frames
            and self.cfg.hold_state_on_calib_failed
            and self._last_valid_output is not None
        ):
            held = self._last_valid_output.model_copy(deep=True)
            held.frame_id = frame_id
            held.timestamp_ms = timestamp_ms
            held.mode = mode
            held.ball_2d.is_detected = False
            if self._consec_calib_fail > (min_fail_frames + max_hold_frames):
                # Beyond max_hold_sec (e.g. 5s continuous replay/crowd), stop streaming stale frozen actors
                held.actors_2d = []
            self._prev_frame_ts_ms = float(timestamp_ms)
            return held

        visible_actors: list[MappedActor2D] = []
        ball_meas_xy: tuple[float, float] | None = None
        ball_pixel_xy: tuple[float, float] | None = None

        for ent in entities:
            if ent.role == "ball":
                if ball_meas_xy is None:
                    ball_pixel_xy = ent.bottom_center_pixel
                    ux, uy = undistort_pixel_if_needed(
                        ent.bottom_center_pixel[0], ent.bottom_center_pixel[1], cam_k, k1
                    )
                    pt_b = project_point_homography(h_mat, ux, uy)
                    if pt_b is not None:
                        ball_meas_xy = pt_b
                continue

            proj = self._project_entity_footpoint(ent, h_mat, image_width, image_height, cam_k, k1)
            tid = ent.global_track_id
            kf = self._track_filters.get(tid)
            if kf is None:
                if proj is None:
                    continue
                kf = _TrackKalman2D(proj[0], proj[1], frame_id, timestamp_ms=timestamp_ms)
                self._track_filters[tid] = kf
                px_m, py_m, speed_mps, heading_deg = proj[0], proj[1], 0.0, 0.0
            else:
                mx, my = (proj[0], proj[1]) if proj is not None else (None, None)
                px_m, py_m, speed_mps, heading_deg = kf.update(
                    mx, my, frame_id, self.cfg, low_conf=low_conf, timestamp_ms=timestamp_ms
                )

            # Enforce SCHEMA_C6 / MappedActor2D allowed team_id set
            team_id: Literal["team_A", "team_B", "neutral"] = (
                ent.team_id if ent.team_id in ("team_A", "team_B", "neutral") else "neutral"  # type: ignore[assignment]
            )
            role_actor: Literal["outfield_player", "goalkeeper", "referee"] = (
                ent.role if ent.role in ("outfield_player", "goalkeeper", "referee") else "outfield_player"  # type: ignore[assignment]
            )
            visible_actors.append(
                MappedActor2D(
                    global_track_id=tid,
                    team_id=team_id,
                    side_label=ent.side_label,
                    role=role_actor,
                    bbox_xyxy=ent.bbox_xyxy,
                    pitch_x_meters=px_m,
                    pitch_y_meters=py_m,
                    speed_meters_per_sec=speed_mps,
                    heading_degrees=heading_deg,
                    visibility="visible",
                    memory_age_sec=0.0,
                )
            )

        # Compute per-frame dt & visible team X-centroid shift for off-screen tactical block drift
        dt_frame = (
            min(max((float(timestamp_ms) - self._prev_frame_ts_ms) * 0.001, 1e-3), 0.5)
            if self._prev_frame_ts_ms is not None and float(timestamp_ms) > self._prev_frame_ts_ms
            else (1.0 / max(self.cfg.fps, 1.0))
        )
        self._prev_frame_ts_ms = float(timestamp_ms)

        team_dx: dict[str, float] = {"team_A": 0.0, "team_B": 0.0}
        for tk in ("team_A", "team_B"):
            xs = [a.pitch_x_meters for a in visible_actors if a.team_id == tk and a.role == "outfield_player"]
            if len(xs) >= 3:
                cx_now = float(np.mean(xs))
                if tk in self._prev_team_cx:
                    team_dx[tk] = float(np.clip(cx_now - self._prev_team_cx[tk], -0.8, 0.8))
                self._prev_team_cx[tk] = cx_now

        # Update Off-Screen Player Memory Bank & synthesize persistent ghost actors
        actors_2d: list[MappedActor2D] = list(visible_actors)
        if self.cfg.enable_offscreen_memory and mode != "PAUSED_REFINED":
            vis_tids = {a.global_track_id for a in visible_actors}
            h_p2i = invert_homography_safely(h_mat)

            # 1) Refresh memory for all currently visible actors + absorb nearby duplicate ghosts
            for a in visible_actors:
                kf_a = self._track_filters.get(a.global_track_id)
                vx_a = float(kf_a.state[2]) if kf_a is not None else 0.0
                vy_a = float(kf_a.state[3]) if kf_a is not None else 0.0
                # If a newly visible track appears near a remembered ghost of the same team/role, absorb the ghost
                to_absorb = [
                    gid
                    for gid, mem in self._actor_memory.items()
                    if gid not in vis_tids
                    and mem.team_id == a.team_id
                    and mem.role == a.role
                    and math.hypot(mem.x - a.pitch_x_meters, mem.y - a.pitch_y_meters) <= self.cfg.memory_absorb_radius_m
                ]
                for gid in to_absorb:
                    del self._actor_memory[gid]

                self._actor_memory[a.global_track_id] = _ActorMemory(
                    track_id=a.global_track_id,
                    team_id=a.team_id,
                    side_label=a.side_label,
                    role=a.role,
                    bbox_xyxy=a.bbox_xyxy,
                    x=float(a.pitch_x_meters),
                    y=float(a.pitch_y_meters),
                    vx=vx_a,
                    vy=vy_a,
                    heading_deg=float(a.heading_degrees),
                    last_seen_frame=frame_id,
                    last_seen_ts_ms=float(timestamp_ms),
                    in_fov_miss_streak=0,
                )

            # 2) Propagate unseen remembered actors with damped coasting + tactical team-shift drift
            ghost_candidates: list[tuple[float, MappedActor2D]] = []
            evict_ids: list[int] = []
            for tid, mem in self._actor_memory.items():
                if tid in vis_tids:
                    continue
                age_s = max(0.0, (float(timestamp_ms) - mem.last_seen_ts_ms) * 0.001)
                if age_s <= 0.0 and frame_id > mem.last_seen_frame:
                    age_s = (frame_id - mem.last_seen_frame) / max(self.cfg.fps, 1.0)
                ttl = (
                    self.cfg.memory_ttl_gk_sec
                    if mem.role == "goalkeeper"
                    else (self.cfg.memory_ttl_ref_sec if mem.role == "referee" else self.cfg.memory_ttl_outfield_sec)
                )
                if age_s > ttl:
                    evict_ids.append(tid)
                    continue

                if age_s <= 2.0:
                    decay = math.exp(-1.6 * dt_frame)
                    cand_x = min(max(mem.x + mem.vx * dt_frame, 1.5), PITCH_LENGTH_M - 1.5)
                    cand_y = min(max(mem.y + mem.vy * dt_frame, 1.5), PITCH_WIDTH_M - 1.5)
                    mem.vx *= decay
                    mem.vy *= decay
                    # Do not coast a ghost into the live FOV where we know it's not detected
                    if not _point_in_camera_fov(h_p2i, cand_x, cand_y, image_width, image_height):
                        mem.x, mem.y = cand_x, cand_y
                elif mem.role == "outfield_player" and mem.team_id in team_dx:
                    shift_x = 0.55 * team_dx[mem.team_id]
                    cand_x = min(max(mem.x + shift_x, 4.0), PITCH_LENGTH_M - 4.0)
                    if not _point_in_camera_fov(h_p2i, cand_x, mem.y, image_width, image_height):
                        mem.x = cand_x
                    mem.vx = mem.vy = 0.0
                else:
                    mem.vx = mem.vy = 0.0

                # Evict stale ghosts that sit unobserved inside the live camera FOV (A9 FPS-normalized)
                evict_fov_frames = max(1, int(round(self.cfg.memory_in_fov_evict_frames * fps_ratio)))
                if _point_in_camera_fov(h_p2i, mem.x, mem.y, image_width, image_height):
                    mem.in_fov_miss_streak += 1
                    if mem.in_fov_miss_streak >= evict_fov_frames:
                        evict_ids.append(tid)
                        continue
                else:
                    mem.in_fov_miss_streak = 0

                ghost_candidates.append(
                    (
                        age_s,
                        MappedActor2D(
                            global_track_id=mem.track_id,
                            team_id=mem.team_id,
                            side_label=mem.side_label,
                            role=mem.role,
                            bbox_xyxy=mem.bbox_xyxy,
                            pitch_x_meters=mem.x,
                            pitch_y_meters=mem.y,
                            speed_meters_per_sec=round(math.hypot(mem.vx, mem.vy), 2),
                            heading_degrees=mem.heading_deg,
                            visibility="off_screen_memory",
                            memory_age_sec=round(age_s, 2),
                        ),
                    )
                )

            for tid in evict_ids:
                self._actor_memory.pop(tid, None)

            # 3) Enforce realistic football roster caps (max 10 outfield + 1 GK per team, max 1 ref)
            vis_counts: Counter[tuple[str, str]] = Counter((a.team_id, a.role) for a in visible_actors)
            caps = {
                ("team_A", "outfield_player"): 10,
                ("team_B", "outfield_player"): 10,
                ("team_A", "goalkeeper"): 1,
                ("team_B", "goalkeeper"): 1,
                ("neutral", "referee"): 1,
            }
            ghost_candidates.sort(key=lambda pair: pair[0])  # freshest off-screen memories first
            for _, g_actor in ghost_candidates:
                key = (g_actor.team_id, g_actor.role)
                cap = caps.get(key, 0)
                if vis_counts[key] < cap:
                    actors_2d.append(g_actor)
                    vis_counts[key] += 1

        ball_2d = self._ball_tracker.update(
            ball_meas_xy,
            frame_id,
            timestamp_ms=timestamp_ms,
            ball_pixel_xy=ball_pixel_xy,
            image_height=image_height,
        )

        # Use visible + fresh off-screen memory (<= memory_formation_max_age_sec) for stable tactical stats!
        tactical_actors = [
            a for a in actors_2d
            if a.visibility == "visible" or a.memory_age_sec <= self.cfg.memory_formation_max_age_sec
        ]
        fov_bounds = compute_camera_fov_pitch_bounds(h_mat, image_width, image_height)
        pts_a = np.array(
            [[a.pitch_x_meters, a.pitch_y_meters] for a in tactical_actors if a.team_id == "team_A" and a.role != "referee"],
            dtype=np.float64,
        )
        pts_b = np.array(
            [[a.pitch_x_meters, a.pitch_y_meters] for a in tactical_actors if a.team_id == "team_B" and a.role != "referee"],
            dtype=np.float64,
        )
        # Expand Voronoi / formation domain to full pitch when off-screen memory fills the team shape
        eval_bounds = (
            (0.0, PITCH_LENGTH_M, 0.0, PITCH_WIDTH_M)
            if (len(pts_a) >= 7 and len(pts_b) >= 7)
            else fov_bounds
        )
        vor_a, vor_b = compute_voronoi_control_pct(pts_a, pts_b, fov_bounds=eval_bounds)

        stats_a = self._compute_team_stats(tactical_actors, "team_A", vor_a, eval_bounds, self._form_hist_a)
        stats_b = self._compute_team_stats(tactical_actors, "team_B", vor_b, eval_bounds, self._form_hist_b)

        self._prune_stale(frame_id)

        out = FrameTacticalOutput(
            match_id=match_id,
            frame_id=frame_id,
            timestamp_ms=timestamp_ms,
            mode=mode,
            smoothed_homography_img_to_pitch=h_mat.tolist(),
            ball_2d=ball_2d,
            team_A_stats=stats_a,
            team_B_stats=stats_b,
            actors_2d=actors_2d,
        )
        if calib_status != "failed":
            self._last_valid_output = out
        return out
