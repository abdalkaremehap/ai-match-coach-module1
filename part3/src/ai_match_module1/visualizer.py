"""Broadcast Pitch-Grid Overlay, Dynamic 2D Tactical Radar & Split-Screen Coach Dashboard."""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from ai_match_module1 import PITCH_LENGTH_M, PITCH_WIDTH_M
from ai_match_module1.contracts import (
    FrameTacticalOutput,
    PitchCalibrationResult,
    clamp_to_fifa_pitch,
    invert_homography_safely,
    project_point_homography,
)

# BGR Color Palette (High-Contrast Broadcast Theme)
COLOR_TEAM_A = (245, 195, 50)    # Electric Cyan-Blue
COLOR_TEAM_B = (65, 95, 245)     # Vibrant Crimson-Orange
COLOR_GK_RING = (40, 215, 255)   # Gold ring for goalkeepers
COLOR_REF = (0, 230, 230)        # Referee Yellow
COLOR_BALL = (255, 255, 255)     # Bright White
COLOR_GRID = (110, 255, 130)     # Projected FIFA wireframe green

# FIFA straight pitch lines for wireframe projection: ((x1, y1), (x2, y2))
_FIFA_LINES_2D: list[tuple[tuple[float, float], tuple[float, float]]] = [
    ((0.0, 0.0), (105.0, 0.0)),
    ((0.0, 68.0), (105.0, 68.0)),
    ((0.0, 0.0), (0.0, 68.0)),
    ((105.0, 0.0), (105.0, 68.0)),
    ((52.5, 0.0), (52.5, 68.0)),
    # Left penalty & 6-yard box
    ((0.0, 13.84), (16.5, 13.84)),
    ((16.5, 13.84), (16.5, 54.16)),
    ((16.5, 54.16), (0.0, 54.16)),
    ((0.0, 24.84), (5.5, 24.84)),
    ((5.5, 24.84), (5.5, 43.16)),
    ((5.5, 43.16), (0.0, 43.16)),
    # Right penalty & 6-yard box
    ((105.0, 13.84), (88.5, 13.84)),
    ((88.5, 13.84), (88.5, 54.16)),
    ((88.5, 54.16), (105.0, 54.16)),
    ((105.0, 24.84), (99.5, 24.84)),
    ((99.5, 24.84), (99.5, 43.16)),
    ((99.5, 43.16), (105.0, 43.16)),
]


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 8,
    gap_len: int = 6,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    step = dash_len + gap_len
    pos = 0.0
    while pos < dist:
        p_a = (int(round(x1 + dx * pos)), int(round(y1 + dy * pos)))
        end_p = min(dist, pos + dash_len)
        p_b = (int(round(x1 + dx * end_p)), int(round(y1 + dy * end_p)))
        cv2.line(img, p_a, p_b, color, thickness, cv2.LINE_AA)
        pos += step


def _draw_dashed_circle(
    img: np.ndarray,
    center: tuple[int, int],
    radius: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    n_dashes: int = 10,
) -> None:
    arc_step = 360.0 / max(1, n_dashes)
    for i in range(n_dashes):
        a0 = int(round(i * arc_step))
        a1 = int(round(i * arc_step + arc_step * 0.55))
        cv2.ellipse(img, center, (radius, radius), 0, a0, a1, color, thickness, cv2.LINE_AA)


class TacticalVisualizer:
    """Renders broadcast overlay, dynamic 2D FIFA tactical pitch radar, and Coach Split-Screen Dashboard."""

    def __init__(self, radar_w: int = 560, radar_h: int = 364, pad: int = 22) -> None:
        self.radar_w = radar_w
        self.radar_h = radar_h
        self.pad = pad
        self._pitch_template = self._build_pitch_canvas()

        # Precompute Voronoi evaluation grid (84 x 54 cells -> <0.4 ms/frame)
        self._vor_gx = np.linspace(0.5, PITCH_LENGTH_M - 0.5, 84, dtype=np.float32)
        self._vor_gy = np.linspace(0.5, PITCH_WIDTH_M - 0.5, 54, dtype=np.float32)
        self._vor_grid_x, self._vor_grid_y = np.meshgrid(self._vor_gx, self._vor_gy)  # (54, 84)

        # Rolling dynamic state (motion trails + cumulative possession + close-up hysteresis)
        self._ball_trail: deque[tuple[float, float]] = deque(maxlen=32)
        self._actor_trails: dict[int, deque[tuple[float, float]]] = {}
        self._poss_frames: dict[str, int] = {"team_A": 0, "team_B": 0}
        self._last_frame_id: int = -1
        self._consec_fail_frames: int = 0
        self._last_fail_check_frame: int = -1
        self._closeup_min_fail_frames: int = 8

    def reset_trails(self) -> None:
        self._ball_trail.clear()
        self._actor_trails.clear()
        self._poss_frames = {"team_A": 0, "team_B": 0}
        self._last_frame_id = -1
        self._consec_fail_frames = 0
        self._last_fail_check_frame = -1

    def _is_sustained_closeup(self, frame_id: int, calib: PitchCalibrationResult | None) -> bool:
        """Return True only on sustained calibration failure (>=8 consecutive frames), eliminating 1-frame flicker."""
        if frame_id != self._last_fail_check_frame:
            self._last_fail_check_frame = frame_id
            if calib is not None and calib.calibration_status == "failed":
                self._consec_fail_frames += 1
            else:
                self._consec_fail_frames = 0
        return self._consec_fail_frames >= self._closeup_min_fail_frames

    def _m_to_px(self, x_m: float, y_m: float) -> tuple[int, int]:
        cx, cy = clamp_to_fifa_pitch(x_m, y_m)
        px = int(round(self.pad + (cx / PITCH_LENGTH_M) * self.radar_w))
        py = int(round(self.pad + (cy / PITCH_WIDTH_M) * self.radar_h))
        return (px, py)

    def _build_pitch_canvas(self) -> np.ndarray:
        h = self.radar_h + 2 * self.pad
        w = self.radar_w + 2 * self.pad
        canvas = np.full((h, w, 3), (26, 76, 32), dtype=np.uint8)
        stripe_w = self.radar_w / 10.0
        for i in range(10):
            if i % 2 == 0:
                x0 = int(round(self.pad + i * stripe_w))
                x1 = int(round(self.pad + (i + 1) * stripe_w))
                canvas[self.pad : self.pad + self.radar_h, x0:x1] = (32, 90, 39)

        line_c = (225, 240, 225)
        for p1, p2 in _FIFA_LINES_2D:
            cv2.line(canvas, self._m_to_px(*p1), self._m_to_px(*p2), line_c, 2, cv2.LINE_AA)

        c_px = self._m_to_px(52.5, 34.0)
        rx = int(round((9.15 / PITCH_LENGTH_M) * self.radar_w))
        ry = int(round((9.15 / PITCH_WIDTH_M) * self.radar_h))
        cv2.ellipse(canvas, c_px, (rx, ry), 0, 0, 360, line_c, 2, cv2.LINE_AA)
        cv2.circle(canvas, c_px, 4, line_c, -1, cv2.LINE_AA)
        cv2.circle(canvas, self._m_to_px(11.0, 34.0), 3, line_c, -1, cv2.LINE_AA)
        cv2.circle(canvas, self._m_to_px(94.0, 34.0), 3, line_c, -1, cv2.LINE_AA)
        return canvas

    def _update_dynamic_state(self, tactical: FrameTacticalOutput, is_closeup_hold: bool) -> None:
        if tactical.frame_id == self._last_frame_id:
            return
        self._last_frame_id = tactical.frame_id
        if is_closeup_hold:
            return

        # Ball trail + nearest-player live possession estimator
        b = tactical.ball_2d
        if b.is_detected or b.coasting_frames > 0:
            self._ball_trail.append((b.pitch_x_meters, b.pitch_y_meters))
            best_d = 4.5
            best_tm: str | None = None
            for a in tactical.actors_2d:
                if a.visibility != "visible" or a.team_id not in ("team_A", "team_B"):
                    continue
                d = math.hypot(a.pitch_x_meters - b.pitch_x_meters, a.pitch_y_meters - b.pitch_y_meters)
                if d < best_d:
                    best_d = d
                    best_tm = a.team_id
            if best_tm is not None:
                self._poss_frames[best_tm] += 1

        # Player trails (visible actors only)
        active_ids: set[int] = set()
        for a in tactical.actors_2d:
            if a.visibility == "visible":
                active_ids.add(a.global_track_id)
                dq = self._actor_trails.setdefault(a.global_track_id, deque(maxlen=16))
                dq.append((a.pitch_x_meters, a.pitch_y_meters))
        if len(self._actor_trails) > 80:
            for k in list(self._actor_trails.keys()):
                if k not in active_ids:
                    del self._actor_trails[k]

    def _compute_fov_polygon_px(
        self,
        h_i2p: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> np.ndarray | None:
        """Project broadcast frame perimeter onto the 2D radar canvas to highlight live camera FOV."""
        border_pts = [
            (0.0, img_h * 0.15),
            (img_w * 0.5, img_h * 0.15),
            (float(img_w), img_h * 0.15),
            (float(img_w), float(img_h)),
            (img_w * 0.5, float(img_h)),
            (0.0, float(img_h)),
        ]
        proj_px: list[tuple[int, int]] = []
        for u, v in border_pts:
            pt = project_point_homography(h_i2p, u, v)
            if pt is not None and -40.0 <= pt[0] <= PITCH_LENGTH_M + 40.0 and -40.0 <= pt[1] <= PITCH_WIDTH_M + 40.0:
                proj_px.append(self._m_to_px(pt[0], pt[1]))
        if len(proj_px) < 4:
            return None
        arr = np.array(proj_px, dtype=np.int32)
        hull = cv2.convexHull(arr)
        if cv2.contourArea(hull) < 400.0:
            return None
        return hull

    def _draw_voronoi_layer(self, radar: np.ndarray, tactical: FrameTacticalOutput) -> None:
        pts_a = [
            (a.pitch_x_meters, a.pitch_y_meters)
            for a in tactical.actors_2d
            if a.team_id == "team_A" and a.role != "referee"
        ]
        pts_b = [
            (a.pitch_x_meters, a.pitch_y_meters)
            for a in tactical.actors_2d
            if a.team_id == "team_B" and a.role != "referee"
        ]
        if not pts_a or not pts_b:
            return
        pa = np.asarray(pts_a, dtype=np.float32)
        pb = np.asarray(pts_b, dtype=np.float32)
        gx = self._vor_grid_x[..., None]
        gy = self._vor_grid_y[..., None]
        da = np.min((gx - pa[:, 0]) ** 2 + (gy - pa[:, 1]) ** 2, axis=-1)
        db = np.min((gx - pb[:, 0]) ** 2 + (gy - pb[:, 1]) ** 2, axis=-1)

        mask_a = da <= db
        vor_small = np.zeros((54, 84, 3), dtype=np.uint8)
        vor_small[mask_a] = COLOR_TEAM_A
        vor_small[~mask_a] = COLOR_TEAM_B
        vor_full = cv2.resize(vor_small, (self.radar_w, self.radar_h), interpolation=cv2.INTER_LINEAR)
        roi = radar[self.pad : self.pad + self.radar_h, self.pad : self.pad + self.radar_w]
        cv2.addWeighted(vor_full, 0.19, roi, 0.81, 0.0, dst=roi)

    def render_radar_2d(
        self,
        tactical: FrameTacticalOutput,
        calib: PitchCalibrationResult | None = None,
        img_w: int = 1920,
        img_h: int = 1080,
        include_footer: bool = True,
    ) -> np.ndarray:
        """Render dynamic 2D FIFA tactical pitch radar with Voronoi, FOV, trails & off-screen memory."""
        is_closeup = self._is_sustained_closeup(tactical.frame_id, calib)
        self._update_dynamic_state(tactical, is_closeup_hold=is_closeup)

        radar = self._pitch_template.copy()

        # 1) Live Dynamic Voronoi Pitch-Control Heatmap
        self._draw_voronoi_layer(radar, tactical)

        # 2) Camera FOV Trapezoid (dim off-camera zone slightly, highlight live camera window)
        h_i2p = np.asarray(tactical.smoothed_homography_img_to_pitch, dtype=np.float64)
        fov_hull = None if is_closeup else self._compute_fov_polygon_px(h_i2p, img_w, img_h)
        if fov_hull is not None:
            shade = radar.copy()
            # Dim the pitch outside the live camera FOV
            outside_mask = np.ones((radar.shape[0], radar.shape[1]), dtype=np.uint8) * 255
            cv2.fillPoly(outside_mask, [fov_hull], 0)
            shade[outside_mask > 0] = (shade[outside_mask > 0].astype(np.float32) * 0.72).astype(np.uint8)
            radar = shade
            cv2.polylines(radar, [fov_hull], True, (220, 255, 220), 2, cv2.LINE_AA)

        # 3) Team Tactical Shape Hulls + Defensive / High-Press Lines
        for team_key, col in (("team_A", COLOR_TEAM_A), ("team_B", COLOR_TEAM_B)):
            outfield = [
                a for a in tactical.actors_2d
                if a.team_id == team_key and a.role == "outfield_player"
            ]
            if len(outfield) >= 3:
                pts_px = np.array(
                    [self._m_to_px(a.pitch_x_meters, a.pitch_y_meters) for a in outfield], dtype=np.int32
                )
                hull = cv2.convexHull(pts_px)
                hull_layer = radar.copy()
                cv2.fillPoly(hull_layer, [hull], col)
                cv2.addWeighted(hull_layer, 0.12, radar, 0.88, 0.0, dst=radar)
                cv2.polylines(radar, [hull], True, col, 1, cv2.LINE_AA)

                xs_m = [a.pitch_x_meters for a in outfield]
                x_min_px = self._m_to_px(min(xs_m), 0.0)[0]
                x_max_px = self._m_to_px(max(xs_m), 0.0)[0]
                _draw_dashed_line(radar, (x_min_px, self.pad), (x_min_px, self.pad + self.radar_h), col, 1, 6, 5)
                _draw_dashed_line(radar, (x_max_px, self.pad), (x_max_px, self.pad + self.radar_h), col, 1, 6, 5)

        # 4) Player Movement Trails (for visible actors)
        for a in tactical.actors_2d:
            if a.visibility != "visible" or a.role == "referee":
                continue
            trail = self._actor_trails.get(a.global_track_id)
            if not trail or len(trail) < 2:
                continue
            col = COLOR_TEAM_A if a.team_id == "team_A" else COLOR_TEAM_B
            pts = [self._m_to_px(x, y) for x, y in trail]
            for i in range(1, len(pts)):
                alpha = 0.15 + 0.55 * (i / len(pts))
                c_fade = tuple(int(c * alpha) for c in col)
                cv2.line(radar, pts[i - 1], pts[i], c_fade, 2, cv2.LINE_AA)

        # 5) Draw Off-Screen Remembered Ghosts FIRST (translucent + dashed halo), then Live Visible Players ON TOP
        ordered_actors = sorted(tactical.actors_2d, key=lambda a: 0 if a.visibility == "off_screen_memory" else 1)
        for a in ordered_actors:
            pt = self._m_to_px(a.pitch_x_meters, a.pitch_y_meters)
            if a.role == "referee":
                col = COLOR_REF
                rad = 7
            else:
                col = COLOR_TEAM_A if a.team_id == "team_A" else COLOR_TEAM_B
                rad = 10

            is_mem = a.visibility == "off_screen_memory"
            if is_mem:
                # Translucent off-screen remembered player with dashed perimeter ring
                fade = max(0.32, 0.72 * (1.0 - min(a.memory_age_sec / 18.0, 0.75)))
                ghost_layer = radar.copy()
                cv2.circle(ghost_layer, pt, rad, col, -1, cv2.LINE_AA)
                cv2.addWeighted(ghost_layer, fade, radar, 1.0 - fade, 0.0, dst=radar)
                ring_c = COLOR_GK_RING if a.role == "goalkeeper" else (230, 235, 240)
                _draw_dashed_circle(radar, pt, rad + 1, ring_c, thickness=1, n_dashes=8)
                disc_txt = f"#{a.jersey_number}" if a.jersey_number is not None else str(a.global_track_id)
                x_off = -10 if len(disc_txt) >= 3 else (-7 if len(disc_txt) == 2 else -4)
                cv2.putText(
                    radar, disc_txt, (pt[0] + x_off, pt[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (240, 245, 245), 1, cv2.LINE_AA,
                )
            else:
                # Live visible player: velocity arrow + bright solid disc + bold badge
                if a.speed_meters_per_sec >= 1.2:
                    rad_ang = math.radians(a.heading_degrees)
                    arrow_len = min(24.0, a.speed_meters_per_sec * 2.6)
                    tip = (
                        int(round(pt[0] + arrow_len * math.cos(rad_ang))),
                        int(round(pt[1] + arrow_len * math.sin(rad_ang))),
                    )
                    cv2.arrowedLine(radar, pt, tip, col, 2, cv2.LINE_AA, tipLength=0.35)

                cv2.circle(radar, pt, rad, col, -1, cv2.LINE_AA)
                border_c = COLOR_GK_RING if a.role == "goalkeeper" else (15, 18, 22)
                cv2.circle(radar, pt, rad, border_c, 2, cv2.LINE_AA)
                disc_txt = f"#{a.jersey_number}" if a.jersey_number is not None else str(a.global_track_id)
                x_off = -10 if len(disc_txt) >= 3 else (-7 if len(disc_txt) == 2 else -4)
                cv2.putText(
                    radar, disc_txt, (pt[0] + x_off, pt[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (12, 14, 18), 1, cv2.LINE_AA,
                )

        # 6) Ball Trajectory Comet Trail + Live Ball Dot
        if len(self._ball_trail) >= 2:
            b_pts = [self._m_to_px(x, y) for x, y in self._ball_trail]
            for i in range(1, len(b_pts)):
                if math.hypot(b_pts[i][0] - b_pts[i - 1][0], b_pts[i][1] - b_pts[i - 1][1]) > 140:
                    continue
                t_frac = i / len(b_pts)
                b_col = (int(100 + 155 * t_frac), int(215 + 40 * t_frac), 255)
                cv2.line(radar, b_pts[i - 1], b_pts[i], b_col, max(1, int(round(1 + 2.5 * t_frac))), cv2.LINE_AA)

        b = tactical.ball_2d
        b_pt = self._m_to_px(b.pitch_x_meters, b.pitch_y_meters)
        if b.is_detected:
            cv2.circle(radar, b_pt, 7, (0, 235, 255), 2, cv2.LINE_AA)
            cv2.circle(radar, b_pt, 5, COLOR_BALL, -1, cv2.LINE_AA)
            cv2.circle(radar, b_pt, 5, (0, 0, 0), 1, cv2.LINE_AA)
        elif b.coasting_frames > 0:
            cv2.circle(radar, b_pt, 8, (0, 210, 255), 2, cv2.LINE_AA)
            cv2.circle(radar, b_pt, 4, COLOR_BALL, -1, cv2.LINE_AA)

        # 7) Legend strip inside top pad + Close-up Hold Banner
        cv2.putText(
            radar,
            "SOLID = LIVE CAMERA  |  DASHED = OFF-SCREEN MEMORY  |  BOX = CAMERA FOV",
            (self.pad, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (215, 230, 215),
            1,
            cv2.LINE_AA,
        )
        if is_closeup:
            banner = radar.copy()
            cv2.rectangle(banner, (self.pad, self.pad), (self.pad + self.radar_w, self.pad + 30), (20, 40, 120), -1)
            cv2.addWeighted(banner, 0.78, radar, 0.22, 0.0, dst=radar)
            cv2.putText(
                radar,
                "TV CLOSE-UP / REPLAY  —  HOLDING LAST TACTICAL STATE",
                (self.pad + 48, self.pad + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (120, 225, 255),
                1,
                cv2.LINE_AA,
            )

        if not include_footer:
            return radar

        # 8) Footer telemetry bar (Formations, Live+Mem counts, Compactness & Voronoi)
        bar_h = 54
        footer = np.full((bar_h, radar.shape[1], 3), (20, 24, 30), dtype=np.uint8)
        ta, tb = tactical.team_A_stats, tactical.team_B_stats
        va_live = sum(1 for a in tactical.actors_2d if a.team_id == "team_A" and a.role != "referee" and a.visibility == "visible")
        va_mem = sum(1 for a in tactical.actors_2d if a.team_id == "team_A" and a.role != "referee" and a.visibility == "off_screen_memory")
        vb_live = sum(1 for a in tactical.actors_2d if a.team_id == "team_B" and a.role != "referee" and a.visibility == "visible")
        vb_mem = sum(1 for a in tactical.actors_2d if a.team_id == "team_B" and a.role != "referee" and a.visibility == "off_screen_memory")
        cv2.putText(
            footer,
            f"Team A: {ta.formation} ({va_live} live+{va_mem} mem) | Def:{ta.defensive_line_depth_m:.0f}m Cmp:{ta.longitudinal_compactness_m:.1f}m | Vor:{ta.voronoi_control_pct:.0f}%",
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            COLOR_TEAM_A,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            footer,
            f"Team B: {tb.formation} ({vb_live} live+{vb_mem} mem) | Def:{tb.defensive_line_depth_m:.0f}m Cmp:{tb.longitudinal_compactness_m:.1f}m | Vor:{tb.voronoi_control_pct:.0f}%",
            (10, 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            COLOR_TEAM_B,
            1,
            cv2.LINE_AA,
        )
        return np.vstack([radar, footer])

    def _draw_broadcast_annotations(
        self,
        frame_bgr: np.ndarray,
        tactical: FrameTacticalOutput,
        calib: PitchCalibrationResult | None = None,
        fps: float | None = None,
    ) -> np.ndarray:
        """Draw FIFA wireframe + live visible actor ellipses/tags + top HUD on the broadcast frame."""
        vis = frame_bgr.copy()
        img_h, img_w = vis.shape[:2]
        is_closeup = self._is_sustained_closeup(tactical.frame_id, calib)

        # 1) Project FIFA wireframe pitch grid (only on confident wide calibrated shots — never draw skewed coast grids!)
        h_i2p = np.asarray(tactical.smoothed_homography_img_to_pitch, dtype=np.float64)
        h_p2i = invert_homography_safely(h_i2p)
        grid_ok = (calib is None) or (calib.calibration_status == "success" and calib.reprojection_error_pixels <= 4.5)
        if h_p2i is not None and not is_closeup and grid_ok:
            grid_layer = vis.copy()
            for p1, p2 in _FIFA_LINES_2D:
                pts_2d: list[tuple[int, int]] = []
                for t in np.linspace(0.0, 1.0, 9):
                    xm = p1[0] + t * (p2[0] - p1[0])
                    ym = p1[1] + t * (p2[1] - p1[1])
                    q = project_point_homography(h_p2i, float(xm), float(ym))
                    if q is not None and -img_w <= q[0] <= 2 * img_w and -img_h <= q[1] <= 2 * img_h:
                        pts_2d.append((int(round(q[0])), int(round(q[1]))))
                for i in range(len(pts_2d) - 1):
                    cv2.line(grid_layer, pts_2d[i], pts_2d[i + 1], COLOR_GRID, 2, cv2.LINE_AA)

            cc_pts: list[tuple[int, int]] = []
            for ang in np.linspace(0.0, 2.0 * math.pi, 37):
                q = project_point_homography(h_p2i, 52.5 + 9.15 * math.cos(ang), 34.0 + 9.15 * math.sin(ang))
                if q is not None and -img_w <= q[0] <= 2 * img_w and -img_h <= q[1] <= 2 * img_h:
                    cc_pts.append((int(round(q[0])), int(round(q[1]))))
            for i in range(len(cc_pts) - 1):
                cv2.line(grid_layer, cc_pts[i], cc_pts[i + 1], COLOR_GRID, 2, cv2.LINE_AA)
            cv2.addWeighted(grid_layer, 0.42, vis, 0.58, 0.0, dst=vis)

        # 2) Draw tracked VISIBLE actors only (never draw stale boxes on close-ups or off-screen ghosts!)
        if not is_closeup:
            for a in tactical.actors_2d:
                if a.visibility != "visible":
                    continue
                x1, y1, x2, y2 = (int(round(v)) for v in a.bbox_xyxy)
                cx = (x1 + x2) // 2
                bw = max(12, x2 - x1)
                col = COLOR_REF if a.role == "referee" else (COLOR_TEAM_A if a.team_id == "team_A" else COLOR_TEAM_B)
                cv2.ellipse(vis, (cx, y2), (max(10, bw // 2), max(5, bw // 5)), 0, -35, 215, col, 3, cv2.LINE_AA)
                if a.role == "goalkeeper":
                    cv2.ellipse(vis, (cx, y2), (max(13, bw // 2 + 3), max(7, bw // 5 + 2)), 0, 0, 360, COLOR_GK_RING, 2, cv2.LINE_AA)
                id_lbl = f"#{a.jersey_number}" if a.jersey_number is not None else f"ID {a.global_track_id}"
                tag = id_lbl + (" GK" if a.role == "goalkeeper" else (" REF" if a.role == "referee" else ""))
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
                ty = max(th + 4, y1 - 6)
                cv2.rectangle(vis, (x1 - 2, ty - th - 4), (x1 + tw + 4, ty + 2), (18, 22, 28), -1)
                cv2.putText(vis, tag, (x1 + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 2, cv2.LINE_AA)

        # 3) Top HUD banner
        hud_h = 40
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (img_w, hud_h), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.74, vis, 0.26, 0.0, dst=vis)
        is_brief_coast = (not is_closeup) and (calib is not None and calib.calibration_status == "failed")
        status_str = (
            "CLOSE-UP HOLD"
            if is_closeup
            else ("COASTING (SL3)" if is_brief_coast else (calib.calibration_status.upper() if calib is not None else "OK"))
        )
        err_str = "-" if (is_closeup or is_brief_coast) else (f"{calib.reprojection_error_pixels:.1f}px" if calib is not None else "-")
        coast_str = f" (LK:{calib.coasting_frames})" if (calib is not None and not is_closeup and calib.coasting_frames > 0) else ""
        fps_str = f" | {fps:.1f} FPS" if (fps is not None and fps > 0) else ""
        hud_txt = (
            f"AI Match Coach M1 [{tactical.mode}] | Frame {tactical.frame_id:04d} | "
            f"Calib: {status_str}{coast_str} ({err_str}){fps_str}"
        )
        cv2.putText(vis, hud_txt, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 245, 250), 2, cv2.LINE_AA)
        return vis

    def render_broadcast_overlay(
        self,
        frame_bgr: np.ndarray,
        tactical: FrameTacticalOutput,
        calib: PitchCalibrationResult | None = None,
        fps: float | None = None,
        embed_radar_pip: bool = True,
    ) -> np.ndarray:
        """Render broadcast overlay with optional bottom-center dynamic 2D radar PiP."""
        vis = self._draw_broadcast_annotations(frame_bgr, tactical, calib=calib, fps=fps)
        img_h, img_w = vis.shape[:2]

        if embed_radar_pip:
            radar = self.render_radar_2d(tactical, calib=calib, img_w=img_w, img_h=img_h, include_footer=True)
            target_w = min(int(img_w * 0.36), radar.shape[1])
            scale = target_w / float(radar.shape[1])
            target_h = int(round(radar.shape[0] * scale))
            radar_sm = cv2.resize(radar, (target_w, target_h), interpolation=cv2.INTER_AREA)

            x0 = (img_w - target_w) // 2
            y0 = max(48, img_h - target_h - 14)
            roi = vis[y0 : y0 + target_h, x0 : x0 + target_w]
            cv2.addWeighted(radar_sm, 0.90, roi, 0.10, 0.0, dst=roi)
            cv2.rectangle(vis, (x0 - 2, y0 - 2), (x0 + target_w + 2, y0 + target_h + 2), (240, 245, 250), 2)
        return vis

    def render_coach_dashboard(
        self,
        frame_bgr: np.ndarray,
        tactical: FrameTacticalOutput,
        calib: PitchCalibrationResult | None = None,
        fps: float | None = None,
        out_w: int = 1920,
        out_h: int = 720,
    ) -> np.ndarray:
        """Render unobstructed Side-by-Side Coach Tactical Dashboard (Broadcast Left | Dynamic Radar + Analytics Right)."""
        src_h, src_w = frame_bgr.shape[:2]
        broad = self._draw_broadcast_annotations(frame_bgr, tactical, calib=calib, fps=fps)
        radar = self.render_radar_2d(tactical, calib=calib, img_w=src_w, img_h=src_h, include_footer=False)

        canvas = np.full((out_h, out_w, 3), (18, 22, 28), dtype=np.uint8)

        # Left Panel: full unobstructed broadcast video (1280x720 exact at out_h=720!)
        left_w = int(round(src_w * (out_h / float(src_h))))
        left_w = min(left_w, int(out_w * 0.68))
        broad_rs = cv2.resize(broad, (left_w, out_h), interpolation=cv2.INTER_AREA)
        canvas[0:out_h, 0:left_w] = broad_rs
        cv2.line(canvas, (left_w, 0), (left_w, out_h), (70, 82, 96), 2)

        # Right Panel: Large Dynamic 2D Tactical Radar (top) + Coach Telemetry Card (bottom)
        right_x = left_w + 14
        right_w = out_w - right_x - 14
        rad_h = int(round(radar.shape[0] * (right_w / float(radar.shape[1]))))
        rad_h = min(rad_h, int(out_h * 0.60))
        rad_w = int(round(radar.shape[1] * (rad_h / float(radar.shape[0]))))
        rad_rs = cv2.resize(radar, (rad_w, rad_h), interpolation=cv2.INTER_AREA)
        rx0 = right_x + (right_w - rad_w) // 2
        ry0 = 12
        canvas[ry0 : ry0 + rad_h, rx0 : rx0 + rad_w] = rad_rs
        cv2.rectangle(canvas, (rx0 - 1, ry0 - 1), (rx0 + rad_w + 1, ry0 + rad_h + 1), (190, 205, 215), 1)

        # Bottom-Right: Live Match Tactical Analytics Card
        card_y = ry0 + rad_h + 14
        card_h = out_h - card_y - 12
        cv2.rectangle(canvas, (right_x, card_y), (right_x + right_w, card_y + card_h), (26, 31, 40), -1)
        cv2.rectangle(canvas, (right_x, card_y), (right_x + right_w, card_y + card_h), (65, 78, 92), 1)

        ta, tb = tactical.team_A_stats, tactical.team_B_stats
        va_live = sum(1 for a in tactical.actors_2d if a.team_id == "team_A" and a.role != "referee" and a.visibility == "visible")
        va_mem = sum(1 for a in tactical.actors_2d if a.team_id == "team_A" and a.role != "referee" and a.visibility == "off_screen_memory")
        vb_live = sum(1 for a in tactical.actors_2d if a.team_id == "team_B" and a.role != "referee" and a.visibility == "visible")
        vb_mem = sum(1 for a in tactical.actors_2d if a.team_id == "team_B" and a.role != "referee" and a.visibility == "off_screen_memory")

        tot_poss = self._poss_frames["team_A"] + self._poss_frames["team_B"]
        poss_a = 100.0 * self._poss_frames["team_A"] / tot_poss if tot_poss > 0 else 50.0
        poss_b = 100.0 - poss_a

        vis_speeds = [a.speed_meters_per_sec for a in tactical.actors_2d if a.visibility == "visible" and a.role != "referee"]
        top_kmh = (max(vis_speeds) * 3.6) if vis_speeds else 0.0
        ball_kmh = tactical.ball_2d.speed_meters_per_sec * 3.6

        px = right_x + 14
        py = card_y + 26
        cv2.putText(canvas, "LIVE TACTICAL ANALYTICS", (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 242, 248), 2, cv2.LINE_AA)

        # Helper to draw dual-team percentage bar
        def _draw_bar(y_pos: int, label: str, pct_a: float, pct_b: float) -> None:
            cv2.putText(canvas, f"{label}:  Team A {pct_a:.0f}%  vs  {pct_b:.0f}% Team B", (px, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (205, 215, 225), 1, cv2.LINE_AA)
            by = y_pos + 7
            bw = right_w - 28
            bh = 12
            wa = int(round(bw * max(0.0, min(1.0, pct_a / 100.0))))
            cv2.rectangle(canvas, (px, by), (px + wa, by + bh), COLOR_TEAM_A, -1)
            cv2.rectangle(canvas, (px + wa, by), (px + bw, by + bh), COLOR_TEAM_B, -1)
            cv2.rectangle(canvas, (px, by), (px + bw, by + bh), (95, 108, 122), 1)

        _draw_bar(py + 28, "Voronoi Space Control", ta.voronoi_control_pct, tb.voronoi_control_pct)
        _draw_bar(py + 66, "Match Possession", poss_a, poss_b)

        # Two-column Team A / Team B metrics
        col_y = py + 114
        mid_x = right_x + right_w // 2
        cv2.putText(canvas, f"TEAM A  [{ta.formation}]", (px, col_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEAM_A, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Tracked: {va_live} live + {va_mem} mem = {va_live + va_mem}", (px, col_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 236), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Def Line: {ta.defensive_line_depth_m:.1f}m | Cmp: {ta.longitudinal_compactness_m:.1f}m", (px, col_y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 236), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Width: {ta.lateral_stretch_m:.1f}m", (px, col_y + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 236), 1, cv2.LINE_AA)

        cv2.putText(canvas, f"TEAM B  [{tb.formation}]", (mid_x, col_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEAM_B, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Tracked: {vb_live} live + {vb_mem} mem = {vb_live + vb_mem}", (mid_x, col_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 236), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Def Line: {tb.defensive_line_depth_m:.1f}m | Cmp: {tb.longitudinal_compactness_m:.1f}m", (mid_x, col_y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 236), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Width: {tb.lateral_stretch_m:.1f}m", (mid_x, col_y + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 236), 1, cv2.LINE_AA)

        # Bottom speed bar
        cv2.line(canvas, (px, col_y + 78), (right_x + right_w - 14, col_y + 78), (60, 72, 86), 1)
        cv2.putText(
            canvas,
            f"Top Player Sprint: {top_kmh:.1f} km/h   |   Ball Speed: {ball_kmh:.1f} km/h",
            (px, col_y + 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (180, 235, 255),
            1,
            cv2.LINE_AA,
        )
        return canvas
