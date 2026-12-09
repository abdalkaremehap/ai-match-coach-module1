"""Stage 4B: 2nd-Order SL(3) Lie-Algebra Alpha-Beta Homography Smoother.

Implements Audit B1 & B2 fixes:
- Strict dimensionless NDC preconditioning: H_ndc = N_pitch @ H_raw @ N_img^-1.
- Exact SL(3) unit-determinant normalization via real cube root H / cbrt(det(H))
  (NEVER flips sign on Tr < 0, which destroys det(H) = +1 in SL(3)!).
- 2nd-order Lie-algebra alpha-beta filter on sl(3) eliminating steady-state pan lag:
    * Predict : H_pred = H_prev @ expm(V_prev)
    * Residual: Delta  = logm(H_pred^-1 @ H_meas)  (traceless sl(3) projection)
    * Update  : H_hat  = H_pred @ expm(alpha * Delta)
                V_hat  = gamma * V_prev + beta * Delta
- Condition-number (cond(H_ndc) < 1e4) & imaginary-eigenvalue (|Im(Delta)| < 1e-4) guards.
- Dual hard camera-cut detection (||Delta||_F > 0.55 OR HSV Bhattacharyya > 0.45)
  triggering instant zero-ghosting state reset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.linalg import expm, logm

from ai_match_module1.contracts import (
    CalibStatus,
    homography_to_ndc,
    invert_homography_safely,
    ndc_to_homography,
)
from ai_match_module1.pitch_calibrator import compute_hsv_hist_fast


@dataclass
class HomographySmootherConfig:
    """Tuning parameters for the 2nd-order SL(3) Lie-algebra alpha-beta filter."""

    alpha: float = 0.50              # Responsive zero-lag pose innovation gain
    beta: float = 0.14               # Velocity gain (tracks fast pans with ~0 lag)
    velocity_damping: float = 0.78   # Damping gamma in (0, 1) prevents overshoot on pan stops
    low_conf_gain_scale: float = 0.5 # Reduce gain during low-confidence/coasted frames

    # Guards (Audit B1 & B2)
    max_ndc_cond: float = 1e4
    max_imag_norm: float = 1e-4
    cut_geodesic_threshold: float = 0.55
    cut_hist_bhatt_threshold: float = 0.45
    max_velocity_norm: float = 0.35


@dataclass(frozen=True)
class SmootherStepInfo:
    """Diagnostic metadata returned alongside each smoothed homography."""

    homography_img_to_pitch: np.ndarray
    cut_detected: bool
    measurement_accepted: bool
    geodesic_delta_norm: float
    velocity_norm: float


def normalize_to_sl3(h: np.ndarray) -> np.ndarray | None:
    """Project a nonsingular 3x3 real matrix strictly onto SL(3) (det = +1) WITHOUT sign flip.

    Uses real cube root np.cbrt(det) so even if det < 0, H / cbrt(det) has det = +1.0!
    """
    arr = np.asarray(h, dtype=np.float64)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        return None
    det = float(np.linalg.det(arr))
    if not math.isfinite(det) or abs(det) < 1e-15:
        return None
    scale = float(np.cbrt(det))
    if not math.isfinite(scale) or abs(scale) < 1e-12:
        return None
    out = arr / scale
    return out if np.all(np.isfinite(out)) else None


def project_to_sl3_algebra(mat: np.ndarray) -> np.ndarray:
    """Enforce exact sl(3) traceless constraint: A <- A - (tr(A)/3) * I."""
    tr = float(np.trace(mat)) / 3.0
    return mat - tr * np.eye(3, dtype=np.float64)


_EYE3: np.ndarray = np.eye(3, dtype=np.float64)


def safe_sl3_logm(rel_h: np.ndarray, max_imag_norm: float = 1e-4) -> np.ndarray | None:
    """Compute real traceless logm(rel_h) in sl(3), rejecting branch-cut / complex failures.

    Uses exact atanh matrix series log(A) = 2 * sum_{k=0..6} X^{2k+1}/(2k+1) where
    X = (A - I)(A + I)^{-1} for near-identity 3x3 motions (||A - I||_F < 0.35 -> <1e-12 err,
    ~200x faster than scipy.linalg.logm), falling back to scipy.linalg.logm for large jumps.
    """
    if rel_h.shape != (3, 3) or not np.all(np.isfinite(rel_h)):
        return None
    diff = rel_h - _EYE3
    if float(np.linalg.norm(diff, ord="fro")) < 0.35:
        try:
            x = np.linalg.solve(rel_h + _EYE3, diff)
            x2 = x @ x
            term = x
            acc = x.copy()
            for denom in (3.0, 5.0, 7.0, 9.0, 11.0, 13.0):
                term = term @ x2
                acc += term / denom
            lg_fast = 2.0 * acc
            if np.all(np.isfinite(lg_fast)):
                return project_to_sl3_algebra(lg_fast)
        except np.linalg.LinAlgError:
            pass
    try:
        lg = logm(rel_h)
    except Exception:
        return None
    if not np.all(np.isfinite(lg)):
        return None
    imag_max = float(np.max(np.abs(np.imag(lg))))
    if imag_max > max_imag_norm:
        return None
    return project_to_sl3_algebra(np.real(lg).astype(np.float64))


class SL3HomographySmoother:
    """Stateful 2nd-order SL(3) Lie-algebra alpha-beta homography stabilizer."""

    def __init__(self, config: HomographySmootherConfig | None = None) -> None:
        self.cfg = config or HomographySmootherConfig()
        self.reset()

    def reset(self) -> None:
        """Clear filter pose, velocity, and cut-detector state."""
        self._h_ndc: np.ndarray | None = None
        self._vel: np.ndarray = np.zeros((3, 3), dtype=np.float64)
        self._prev_hist: np.ndarray | None = None
        self._consec_outliers: int = 0
        self._pending_cut_h: np.ndarray | None = None

    @property
    def is_initialized(self) -> bool:
        return self._h_ndc is not None

    def update(
        self,
        raw_h_img_to_pitch: np.ndarray | list[list[float]],
        image_width: int = 1920,
        image_height: int = 1080,
        calib_status: CalibStatus = "success",
        frame_bgr: np.ndarray | None = None,
        precomputed_bhatt: float | None = None,
        coasting_frames: int = 0,
        num_inliers: int | None = None,
        reproj_error_px: float | None = None,
    ) -> SmootherStepInfo:
        """Filter one raw homography measurement and return smoothed H_img_to_pitch + diagnostics."""
        # 1) Fast cached HSV Bhattacharyya camera-cut check (~0.2 ms or 0 ms when precomputed)
        visual_bhatt: float | None = precomputed_bhatt
        if visual_bhatt is None and frame_bgr is not None:
            curr_hist = compute_hsv_hist_fast(frame_bgr)
            if self._prev_hist is not None:
                visual_bhatt = float(cv2.compareHist(self._prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA))
            self._prev_hist = curr_hist
        visual_cut = (visual_bhatt is not None) and (visual_bhatt >= self.cfg.cut_hist_bhatt_threshold)

        # 2) Validate & NDC-precondition incoming measurement
        h_raw = np.asarray(raw_h_img_to_pitch, dtype=np.float64)
        meas_valid = (
            calib_status != "failed"
            and h_raw.shape == (3, 3)
            and np.all(np.isfinite(h_raw))
        )
        h_meas_sl3: np.ndarray | None = None
        if meas_valid:
            h_ndc_raw = homography_to_ndc(h_raw, image_width, image_height)
            cond_ndc = float(np.linalg.cond(h_ndc_raw)) if np.all(np.isfinite(h_ndc_raw)) else float("inf")
            if math.isfinite(cond_ndc) and cond_ndc < self.cfg.max_ndc_cond:
                h_meas_sl3 = normalize_to_sl3(h_ndc_raw)

        # 3) Cold-start or post-visual-cut re-initialization
        if self._h_ndc is None or visual_cut:
            if h_meas_sl3 is not None:
                self._h_ndc = h_meas_sl3
                self._vel = np.zeros((3, 3), dtype=np.float64)
                out_h = ndc_to_homography(self._h_ndc, image_width, image_height)
                return SmootherStepInfo(
                    homography_img_to_pitch=out_h,
                    cut_detected=visual_cut,
                    measurement_accepted=True,
                    geodesic_delta_norm=0.0,
                    velocity_norm=0.0,
                )
            # No valid measurement on cold start or right on a cut
            if visual_cut:
                self._h_ndc = None
                self._vel = np.zeros((3, 3), dtype=np.float64)
            fallback = h_raw if (h_raw.shape == (3, 3) and np.all(np.isfinite(h_raw))) else np.eye(3, dtype=np.float64)
            return SmootherStepInfo(
                homography_img_to_pitch=fallback,
                cut_detected=visual_cut,
                measurement_accepted=False,
                geodesic_delta_norm=0.0,
                velocity_norm=0.0,
            )

        # 4) 2nd-order Lie-algebra prediction: H_pred = H_prev @ expm(V_prev)
        h_pred = normalize_to_sl3(self._h_ndc @ expm(self._vel))
        if h_pred is None:
            h_pred = self._h_ndc

        # If measurement is missing/corrupted, gently coast on damped prediction
        if h_meas_sl3 is None:
            self._vel = project_to_sl3_algebra(self._vel * (self.cfg.velocity_damping * 0.7))
            self._h_ndc = h_pred
            out_h = ndc_to_homography(self._h_ndc, image_width, image_height)
            return SmootherStepInfo(
                homography_img_to_pitch=out_h,
                cut_detected=False,
                measurement_accepted=False,
                geodesic_delta_norm=0.0,
                velocity_norm=float(np.linalg.norm(self._vel, ord="fro")),
            )

        # 5) Tangent-space innovation Delta = logm(H_pred^-1 @ H_meas)
        h_pred_inv = invert_homography_safely(h_pred)
        delta = safe_sl3_logm(h_pred_inv @ h_meas_sl3, max_imag_norm=self.cfg.max_imag_norm) if h_pred_inv is not None else None

        # Complex logm branch-cut -> treat as hard cut and snap cleanly to valid measurement
        if delta is None:
            self._h_ndc = h_meas_sl3
            self._vel = np.zeros((3, 3), dtype=np.float64)
            out_h = ndc_to_homography(self._h_ndc, image_width, image_height)
            return SmootherStepInfo(
                homography_img_to_pitch=out_h,
                cut_detected=True,
                measurement_accepted=True,
                geodesic_delta_norm=float("inf"),
                velocity_norm=0.0,
            )

        delta_norm = float(np.linalg.norm(delta, ord="fro"))

        # 6) Geodesic hard camera-cut vs single-frame calibration outlier rejection (A6 deadband closed!)
        if delta_norm > self.cfg.cut_geodesic_threshold:
            # A6 Fix: Close the [0.22, 0.45) deadband! Whenever visual evidence exists and is BELOW
            # the hard cut threshold (bhatt < 0.45), require 2 consecutive consistent shifted frames
            # before accepting a geodesic reset (instant 1-frame reset only at bhatt >= 0.45 or no visual cue).
            if visual_bhatt is not None and visual_bhatt < self.cfg.cut_hist_bhatt_threshold:
                is_consistent_second = False
                if self._pending_cut_h is not None and self._consec_outliers >= 1:
                    pend_inv = invert_homography_safely(self._pending_cut_h)
                    if pend_inv is not None:
                        d_pend = safe_sl3_logm(pend_inv @ h_meas_sl3, max_imag_norm=self.cfg.max_imag_norm)
                        if d_pend is not None and float(np.linalg.norm(d_pend, ord="fro")) < 0.45:
                            is_consistent_second = True
                if not is_consistent_second:
                    self._consec_outliers += 1
                    self._pending_cut_h = h_meas_sl3
                    self._vel = project_to_sl3_algebra(self._vel * (self.cfg.velocity_damping * 0.7))
                    self._h_ndc = h_pred
                    out_h = ndc_to_homography(self._h_ndc, image_width, image_height)
                    return SmootherStepInfo(
                        homography_img_to_pitch=out_h,
                        cut_detected=False,
                        measurement_accepted=False,
                        geodesic_delta_norm=delta_norm,
                        velocity_norm=float(np.linalg.norm(self._vel, ord="fro")),
                    )

            self._consec_outliers = 0
            self._pending_cut_h = None
            self._h_ndc = h_meas_sl3
            self._vel = np.zeros((3, 3), dtype=np.float64)
            out_h = ndc_to_homography(self._h_ndc, image_width, image_height)
            return SmootherStepInfo(
                homography_img_to_pitch=out_h,
                cut_detected=True,
                measurement_accepted=True,
                geodesic_delta_norm=delta_norm,
                velocity_norm=0.0,
            )

        self._consec_outliers = 0
        self._pending_cut_h = None

        # 7) Source- & quality-adaptive 2nd-order alpha-beta update on SL(3) x sl(3) (A6)
        gain_s = self.cfg.low_conf_gain_scale if calib_status == "low_confidence" else 1.0
        if coasting_frames > 0:
            # LK-coasted frames have low relative frame-to-frame jitter; trust smoothly during short coasts
            if coasting_frames <= 10:
                gain_s *= 0.90
        else:
            # Independent neural keyframe: weight alpha by inlier support & reprojection residual
            if num_inliers is not None:
                if num_inliers < 6:
                    gain_s *= 0.65
                elif num_inliers >= 12 and (reproj_error_px is None or reproj_error_px < 2.5):
                    gain_s *= 1.05
            if reproj_error_px is not None and reproj_error_px > 4.0:
                gain_s *= max(0.55, 4.0 / reproj_error_px)

        alpha = min(0.85, max(0.15, self.cfg.alpha * gain_s))
        beta = min(0.35, max(0.05, self.cfg.beta * gain_s))

        h_upd = normalize_to_sl3(h_pred @ expm(alpha * delta))
        if h_upd is not None:
            self._h_ndc = h_upd
        else:
            self._h_ndc = h_meas_sl3

        v_next = project_to_sl3_algebra(self.cfg.velocity_damping * self._vel + beta * delta)
        v_norm = float(np.linalg.norm(v_next, ord="fro"))
        if v_norm > self.cfg.max_velocity_norm:
            v_next = v_next * (self.cfg.max_velocity_norm / v_norm)
            v_norm = self.cfg.max_velocity_norm
        self._vel = v_next

        out_h = ndc_to_homography(self._h_ndc, image_width, image_height)
        return SmootherStepInfo(
            homography_img_to_pitch=out_h,
            cut_detected=False,
            measurement_accepted=True,
            geodesic_delta_norm=delta_norm,
            velocity_norm=v_norm,
        )


def smooth_sequence_zero_phase(
    homographies: list[np.ndarray],
    image_width: int = 1920,
    image_height: int = 1080,
    calib_statuses: list[CalibStatus] | None = None,
    cut_flags: list[bool] | None = None,
    config: HomographySmootherConfig | None = None,
) -> list[np.ndarray]:
    """Non-causal zero-phase forward-backward SL(3) Lie-group smoother for OFFLINE_EVAL (A6).

    Splits sequence at camera cuts so smoothing never bleeds across shots, runs forward and
    backward 2nd-order SL(3) passes per segment, and takes the exact SL(3) geodesic midpoint
    H_zp = H_fwd @ expm(0.5 * logm(H_fwd^-1 @ H_bwd)) — eliminating pan lag & RANSAC jitter.
    """
    n = len(homographies)
    if n <= 1:
        return [np.asarray(h, dtype=np.float64).copy() for h in homographies]

    statuses: list[CalibStatus] = calib_statuses if calib_statuses is not None else ["success"] * n
    cuts: list[bool] = cut_flags if cut_flags is not None else [False] * n
    # Slightly stronger smoothing gain in offline zero-phase mode (no lag penalty thanks to bwd pass!)
    cfg = config or HomographySmootherConfig(alpha=0.40, beta=0.14, velocity_damping=0.85)

    # Identify continuous shot segments [start, end)
    segments: list[tuple[int, int]] = []
    seg_start = 0
    for i in range(1, n):
        if cuts[i]:
            segments.append((seg_start, i))
            seg_start = i
    segments.append((seg_start, n))

    out: list[np.ndarray] = [np.asarray(h, dtype=np.float64).copy() for h in homographies]
    for s0, s1 in segments:
        if s1 - s0 <= 1:
            continue
        fwd_sm = SL3HomographySmoother(cfg)
        bwd_sm = SL3HomographySmoother(cfg)
        fwd_h: list[np.ndarray] = []
        for i in range(s0, s1):
            # Inside a continuous shot segment (already split at cut_flags), pass precomputed_bhatt=0.0
            # so isolated single-frame RANSAC glitches are rejected instead of triggering false snaps!
            info = fwd_sm.update(
                homographies[i], image_width, image_height, calib_status=statuses[i], precomputed_bhatt=0.0
            )
            fwd_h.append(info.homography_img_to_pitch)

        bwd_h_rev: list[np.ndarray] = []
        for i in range(s1 - 1, s0 - 1, -1):
            info = bwd_sm.update(
                homographies[i], image_width, image_height, calib_status=statuses[i], precomputed_bhatt=0.0
            )
            bwd_h_rev.append(info.homography_img_to_pitch)
        bwd_h = list(reversed(bwd_h_rev))

        for k, i in enumerate(range(s0, s1)):
            hf = normalize_to_sl3(homography_to_ndc(fwd_h[k], image_width, image_height))
            hb = normalize_to_sl3(homography_to_ndc(bwd_h[k], image_width, image_height))
            if hf is not None and hb is not None:
                hf_inv = invert_homography_safely(hf)
                if hf_inv is not None:
                    d_fb = safe_sl3_logm(hf_inv @ hb, max_imag_norm=cfg.max_imag_norm)
                    if d_fb is not None:
                        h_mid = normalize_to_sl3(hf @ expm(0.5 * d_fb))
                        if h_mid is not None:
                            out[i] = ndc_to_homography(h_mid, image_width, image_height)
                            continue
            out[i] = fwd_h[k]
    return out
