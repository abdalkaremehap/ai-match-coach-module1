from __future__ import annotations
import math
from typing import Any, Literal
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from ai_match_module1 import PITCH_LENGTH_M, PITCH_WIDTH_M
# Pitch apron bounds preserved for sn-gamestate GS-HOTA (throw-ins / corner takers)
APRON_MARGIN_M: float = 3.0
APRON_X_MIN: float = -APRON_MARGIN_M
APRON_X_MAX: float = PITCH_LENGTH_M + APRON_MARGIN_M
APRON_Y_MIN: float = -APRON_MARGIN_M
APRON_Y_MAX: float = PITCH_WIDTH_M + APRON_MARGIN_M

MAX_PLAYER_SPEED_MPS: float = 12.0
MAX_BALL_SPEED_MPS: float = 45.0



def soccernet_to_fifa(x_sn: float, y_sn: float) -> tuple[float, float]:
    """Convert SoccerNet center-origin [-52.5..52.5, -34..34] to FIFA [0..105, 0..68]."""
    return (float(x_sn) + PITCH_LENGTH_M * 0.5, float(y_sn) + PITCH_WIDTH_M * 0.5)
def fifa_to_soccernet(x_m: float, y_m: float) -> tuple[float, float]:
    """Convert FIFA [0..105, 0..68] to SoccerNet center-origin [-52.5..52.5, -34..34]."""
    return (float(x_m) - PITCH_LENGTH_M * 0.5, float(y_m) - PITCH_WIDTH_M * 0.5)

def is_within_pitch_apron(x_m: float, y_m: float, margin_m: float = APRON_MARGIN_M) -> bool:
    """Return True if (x_m, y_m) lies on the pitch or within the playable apron."""
    return (
        math.isfinite(x_m)
        and math.isfinite(y_m)
        and (-margin_m <= x_m <= PITCH_LENGTH_M + margin_m)
        and (-margin_m <= y_m <= PITCH_WIDTH_M + margin_m)
    )
def clamp_to_fifa_pitch(x_m: float, y_m: float) -> tuple[float, float]:
    """Clamp FIFA coordinates strictly to [0.0, 105.0] x [0.0, 68.0] for SCHEMA_C6."""
    cx = min(max(float(x_m), 0.0), PITCH_LENGTH_M)
    cy = min(max(float(y_m), 0.0), PITCH_WIDTH_M)
    return (cx, cy)

def build_image_ndc_matrix(image_width: int = 1920, image_height: int = 1080) -> np.ndarray:
    """Map image pixels [0..W, 0..H] to dimensionless NDC [-1, +1]^2."""
    w = float(image_width)
    h = float(image_height)
    return np.array(
        [
            [2.0 / w, 0.0, -1.0],
            [0.0, 2.0 / h, -1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )



def build_pitch_ndc_matrix(
    pitch_length: float = PITCH_LENGTH_M,
    pitch_width: float = PITCH_WIDTH_M,
) -> np.ndarray:
    """Map FIFA pitch [0..105, 0..68] meters to dimensionless NDC [-1, +1]^2."""
    return np.array(
        [
            [2.0 / pitch_length, 0.0, -1.0],
            [0.0, 2.0 / pitch_width, -1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )



def homography_to_ndc(
    h_img_to_pitch: np.ndarray,
    image_width: int = 1920,
    image_height: int = 1080,
) -> np.ndarray:
    """Conjugate H_img_to_pitch into dimensionless NDC: H_ndc = N_pitch @ H @ N_img^-1."""
    n_img_inv = np.linalg.inv(build_image_ndc_matrix(image_width, image_height))
    n_pitch = build_pitch_ndc_matrix()
    return n_pitch @ np.asarray(h_img_to_pitch, dtype=np.float64) @ n_img_inv




def ndc_to_homography(
    h_ndc: np.ndarray,
    image_width: int = 1920,
    image_height: int = 1080,
) -> np.ndarray:
    """Un-condition H_ndc back to pixel-to-meter H_img_to_pitch."""
    n_img = build_image_ndc_matrix(image_width, image_height)
    n_pitch_inv = np.linalg.inv(build_pitch_ndc_matrix())
    h_raw = n_pitch_inv @ np.asarray(h_ndc, dtype=np.float64) @ n_img
    if abs(h_raw[2, 2]) > 1e-12:
        h_raw = h_raw / h_raw[2, 2]
    return h_raw



def invert_homography_safely(
    h_matrix: np.ndarray,
    max_cond: float = 1e12,
) -> np.ndarray | None:
    """Safely invert a 3x3 homography; returns None if singular or non-finite."""
    h = np.asarray(h_matrix, dtype=np.float64)
    if h.shape != (3, 3) or not np.all(np.isfinite(h)):
        return None
    det = float(np.linalg.det(h))
    if abs(det) < 1e-15 or float(np.linalg.cond(h)) > max_cond:
        return None
    try:
        h_inv = np.linalg.inv(h)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(h_inv)):
        return None
    if abs(h_inv[2, 2]) > 1e-12:
        h_inv = h_inv / h_inv[2, 2]
    return h_inv







def project_point_homography(
    h_matrix: np.ndarray,
    x: float,
    y: float,
    min_w: float = 1e-9,
) -> tuple[float, float] | None:
    """Project a 2D point (x, y) through a 3x3 homography; returns None if degenerate."""
    h = np.asarray(h_matrix, dtype=np.float64)
    vec = h @ np.array([float(x), float(y), 1.0], dtype=np.float64)
    w = float(vec[2])
    if not math.isfinite(w) or abs(w) < min_w:
        return None
    px, py = float(vec[0] / w), float(vec[1] / w)
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return (px, py)













RoleC4 = Literal["outfield_player", "goalkeeper", "referee", "ball"]
TeamIdC4 = Literal["team_A", "team_B", "neutral", "none"]
SideLabel = Literal["left", "right", "neutral", "none"]
CalibStatus = Literal["success", "low_confidence", "failed"]
PipelineMode = Literal["LIVE", "PAUSED_REFINED", "OFFLINE_EVAL"]





class TrackInput(BaseModel):
    """Unified upstream track record accepted from Oracle GT, SCHEMA_C3, or SCHEMA_C4."""
    model_config = ConfigDict(extra="ignore")
    global_track_id: int = Field(..., ge=1)
    class_name: Literal["player", "goalkeeper", "referee", "ball"]
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    raw_track_id: int | None = None
    occlusion_healed: bool = False
    reid_embedding_512: list[float] | None = None
    # Optional pre-clustered fields when upstream provides SCHEMA_C4 or Oracle GT
    team_id: TeamIdC4 | None = None
    side_label: SideLabel | None = None
    jersey_color_hex: str | None = None
    @property
    def bottom_center_pixel(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, y2)







class ClusteredEntity(BaseModel):
    """Output entity from Stage 3 (Team & Role Clustering)."""
    global_track_id: int = Field(..., ge=1)
    role: RoleC4
    team_id: TeamIdC4
    side_label: SideLabel = "none"
    jersey_color_hex: str = Field(default="#808080", pattern=r"^#[0-9A-Fa-f]{6}$")
    bbox_xyxy: tuple[float, float, float, float]
    bottom_center_pixel: tuple[float, float]
    cluster_confidence: float = Field(..., ge=0.0, le=1.0)




class CalibrationKeypoint(BaseModel):
    """Single detected pitch landmark (image px <-> FIFA pitch meters)."""
    keypoint_id: int = Field(..., ge=0)
    keypoint_name: str
    pixel_coords: tuple[float, float]
    pitch_coords_meters: tuple[float, float]
    pitch_z_meters: float = 0.0
    confidence: float = Field(..., ge=0.0, le=1.0)




class PitchCalibrationResult(BaseModel):
    """Output from Stage 4 (Pitch Calibration & Pitch-Polygon LK Coasting)."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    calibration_status: CalibStatus
    reprojection_error_pixels: float = Field(..., ge=0.0)
    homography_img_to_pitch: list[list[float]]  # 3x3
    detected_keypoints: list[CalibrationKeypoint] = []
    coasting_frames: int = Field(default=0, ge=0)
    radial_k1: float = 0.0
    camera_matrix_k: list[list[float]] | None = None
    pnlcalib_status: Literal["skipped", "accepted", "rejected", "failed"] = "skipped"
    pnlcalib_ms: float = Field(default=0.0, ge=0.0)




class MappedActor2D(BaseModel):
    """Mapped 2D actor on the FIFA pitch (preserving unclipped apron coords internally)."""
    global_track_id: int = Field(..., ge=1)
    team_id: Literal["team_A", "team_B", "neutral"]
    side_label: SideLabel = "neutral"
    role: Literal["outfield_player", "goalkeeper", "referee"]
    bbox_xyxy: tuple[float, float, float, float]
    pitch_x_meters: float
    pitch_y_meters: float
    speed_meters_per_sec: float = Field(default=0.0, ge=0.0)
    heading_degrees: float = Field(default=0.0)
    jersey_number: int | None = None
    jersey_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    visibility: Literal["visible", "off_screen_memory"] = "visible"
    memory_age_sec: float = Field(default=0.0, ge=0.0)



class BallState2D(BaseModel):
    """Mapped 2D ball state (with ballistic coasting and airborne suspect flag)."""
    is_detected: bool
    pitch_x_meters: float
    pitch_y_meters: float
    speed_meters_per_sec: float = Field(default=0.0, ge=0.0)
    coasting_frames: int = Field(default=0, ge=0)
    is_airborne_suspected: bool = False




class TeamTacticalStats(BaseModel):
    """Per-team tactical summary for Module 3 & SCHEMA_C6."""
    formation: str = "unknown"
    formation_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    outfield_count: int = Field(default=0, ge=0)
    centroid_meters: tuple[float, float] = (PITCH_LENGTH_M * 0.5, PITCH_WIDTH_M * 0.5)
    defensive_line_depth_m: float = 0.0
    longitudinal_compactness_m: float = 0.0
    lateral_stretch_m: float = 0.0
    voronoi_control_pct: float = Field(default=50.0, ge=0.0, le=100.0)


class FrameTacticalOutput(BaseModel):
    """Complete per-frame output of Module 1 — Part 3."""
    match_id: str
    frame_id: int = Field(..., ge=0)
    timestamp_ms: float = Field(..., ge=0.0)
    mode: PipelineMode = "LIVE"
    smoothed_homography_img_to_pitch: list[list[float]]  # 3x3
    ball_2d: BallState2D
    team_A_stats: TeamTacticalStats
    team_B_stats: TeamTacticalStats
    actors_2d: list[MappedActor2D] = []


# =============================================================================
# Input Adapter (Accepts Both SCHEMA_C3 and SCHEMA_C4)
# =============================================================================

_ROLE_TO_CLASS: dict[str, Literal["player", "goalkeeper", "referee", "ball"]] = {
    "outfield_player": "player",
    "player": "player",
    "goalkeeper": "goalkeeper",
    "referee": "referee",
    "ball": "ball",
}


def parse_tracks_from_contract(
    payload: dict[str, Any],
) -> tuple[str, int, float, list[TrackInput]]:
    """Parse either SCHEMA_C3 ('tracks') or SCHEMA_C4 ('entities') into TrackInput list."""
    video_id = str(payload["video_id"])
    frame_id = int(payload["frame_id"])
    timestamp_ms = float(payload["timestamp_ms"])
    parsed: list[TrackInput] = []

    if "tracks" in payload:
        # SCHEMA_C3: Stage2b_RefinedTracklets
        for item in payload["tracks"]:
            x1, y1, x2, y2 = (float(v) for v in item["bbox_xyxy"])
            parsed.append(
                TrackInput(
                    global_track_id=int(item["global_track_id"]),
                    raw_track_id=int(item.get("raw_track_id", item["global_track_id"])),
                    class_name=_ROLE_TO_CLASS[item["class_name"]],
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=float(item.get("reid_confidence", 1.0)),
                    occlusion_healed=bool(item.get("occlusion_healed", False)),
                    reid_embedding_512=item.get("reid_embedding_512"),
                )
            )
    elif "entities" in payload:
        # SCHEMA_C4: Stage3_ClusteredTracklets
        for item in payload["entities"]:
            x1, y1, x2, y2 = (float(v) for v in item["bbox_xyxy"])
            parsed.append(
                TrackInput(
                    global_track_id=int(item["global_track_id"]),
                    class_name=_ROLE_TO_CLASS[item["role"]],
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=float(item.get("cluster_confidence", 1.0)),
                    team_id=item.get("team_id"),
                    jersey_color_hex=item.get("jersey_color_hex"),
                )
            )
    else:
        raise ValueError(
            "Payload must contain either 'tracks' (SCHEMA_C3) or 'entities' (SCHEMA_C4)."
        )

    return video_id, frame_id, timestamp_ms, parsed


# =============================================================================
# Output Serializers (SCHEMA_C4, SCHEMA_C5, SCHEMA_C6, Module 3, sn-gamestate)
# =============================================================================


def _sanitize_matrix_3x3(matrix: list[list[float]] | np.ndarray) -> list[list[float]]:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        arr = np.eye(3, dtype=np.float64)
    return [[float(v) for v in row] for row in arr]


def to_stage3_contract_c4(
    video_id: str,
    frame_id: int,
    timestamp_ms: float,
    entities: list[ClusteredEntity],
) -> dict[str, Any]:
    """Serialize Stage 3 output matching SCHEMA_C4 (Stage3_ClusteredTracklets)."""
    return {
        "video_id": str(video_id),
        "frame_id": int(frame_id),
        "timestamp_ms": float(timestamp_ms),
        "entities": [
            {
                "global_track_id": int(e.global_track_id),
                "role": e.role,
                "team_id": e.team_id,
                "jersey_color_hex": e.jersey_color_hex,
                "bbox_xyxy": [float(v) for v in e.bbox_xyxy],
                "bottom_center_pixel": [float(v) for v in e.bottom_center_pixel],
                "cluster_confidence": float(min(max(e.cluster_confidence, 0.0), 1.0)),
            }
            for e in entities
        ],
    }


def to_stage4_contract_c5(
    video_id: str,
    frame_id: int,
    timestamp_ms: float,
    calib: PitchCalibrationResult,
) -> dict[str, Any]:
    """Serialize Stage 4 output matching SCHEMA_C5 (Stage4_PitchCalibration)."""
    reproj_err = calib.reprojection_error_pixels
    if not math.isfinite(reproj_err) or reproj_err < 0.0:
        reproj_err = 999.0

    return {
        "video_id": str(video_id),
        "frame_id": int(frame_id),
        "timestamp_ms": float(timestamp_ms),
        "calibration_status": calib.calibration_status,
        "reprojection_error_pixels": float(reproj_err),
        "homography_matrix_3x3": _sanitize_matrix_3x3(calib.homography_img_to_pitch),
        "detected_keypoints": [
            {
                "keypoint_id": int(kp.keypoint_id),
                "keypoint_name": kp.keypoint_name,
                "pixel_coords": [float(kp.pixel_coords[0]), float(kp.pixel_coords[1])],
                "pitch_coords_meters": [
                    float(kp.pitch_coords_meters[0]),
                    float(kp.pitch_coords_meters[1]),
                ],
                "confidence": float(min(max(kp.confidence, 0.0), 1.0)),
            }
            for kp in calib.detected_keypoints
        ],
    }


def to_stage5_contract_c6(frame_out: FrameTacticalOutput) -> dict[str, Any]:
    """Serialize Stage 5 output matching SCHEMA_C6 (Stage5_TacticalMinimapOutput).

    Enforces all strict SCHEMA_C6 invariants:
    - FIFA pitch bounds clamped to [0..105] x [0..68]
    - Ball excluded from players_2d; ball_2d always populated with finite numbers
    - Player speed capped at 12.0 m/s, ball speed capped at 45.0 m/s
    - Heading wrapped to [0.0, 360.0)
    """
    players_2d = []
    for actor in frame_out.actors_2d:
        px, py = clamp_to_fifa_pitch(actor.pitch_x_meters, actor.pitch_y_meters)
        speed = min(max(float(actor.speed_meters_per_sec), 0.0), MAX_PLAYER_SPEED_MPS)
        heading = float(actor.heading_degrees) % 360.0
        item: dict[str, Any] = {
            "global_track_id": int(actor.global_track_id),
            "team_id": actor.team_id,
            "role": actor.role,
            "pitch_x_meters": round(px, 3),
            "pitch_y_meters": round(py, 3),
            "speed_meters_per_sec": round(speed, 3),
            "heading_degrees": round(heading, 2),
            "visibility": actor.visibility,
            "memory_age_sec": round(float(actor.memory_age_sec), 2),
        }
        if actor.jersey_number is not None:
            item["jersey_number"] = int(actor.jersey_number)
        players_2d.append(item)

    bx, by = clamp_to_fifa_pitch(
        frame_out.ball_2d.pitch_x_meters, frame_out.ball_2d.pitch_y_meters
    )
    b_speed = min(max(float(frame_out.ball_2d.speed_meters_per_sec), 0.0), MAX_BALL_SPEED_MPS)

    c_a = clamp_to_fifa_pitch(*frame_out.team_A_stats.centroid_meters)
    c_b = clamp_to_fifa_pitch(*frame_out.team_B_stats.centroid_meters)

    return {
        "match_metadata": {
            "match_id": frame_out.match_id,
            "pitch_length_meters": PITCH_LENGTH_M,
            "pitch_width_meters": PITCH_WIDTH_M,
        },
        "frame_id": int(frame_out.frame_id),
        "timestamp_ms": float(frame_out.timestamp_ms),
        "smoothed_homography_3x3": _sanitize_matrix_3x3(
            frame_out.smoothed_homography_img_to_pitch
        ),
        "players_2d": players_2d,
        "ball_2d": {
            "is_detected": bool(frame_out.ball_2d.is_detected),
            "pitch_x_meters": round(bx, 3),
            "pitch_y_meters": round(by, 3),
            "speed_meters_per_sec": round(b_speed, 3),
        },
        "tactical_state": {
            "team_A_formation": frame_out.team_A_stats.formation,
            "team_B_formation": frame_out.team_B_stats.formation,
            "team_A_centroid_meters": [round(c_a[0], 3), round(c_a[1], 3)],
            "team_B_centroid_meters": [round(c_b[0], 3), round(c_b[1], 3)],
            "defensive_line_depth_meters": round(
                float(frame_out.team_A_stats.defensive_line_depth_m), 3
            ),
            "team_compactness_length_meters": round(
                float(frame_out.team_A_stats.longitudinal_compactness_m), 3
            ),
        },
    }


def to_module3_tactical_payload(frame_out: FrameTacticalOutput) -> dict[str, Any]:
    """Serialize Module 1 spatial JSON payload consumed by Module 3 (RAG-LLM Coach)."""

    def _build_team_block(
        team_key: Literal["team_A", "team_B"],
        stats: TeamTacticalStats,
    ) -> dict[str, Any]:
        players = []
        for actor in frame_out.actors_2d:
            if actor.team_id != team_key or actor.role == "referee":
                continue
            role_upper = "GOALKEEPER" if actor.role == "goalkeeper" else "OUTFIELD"
            p_rec: dict[str, Any] = {
                "track_id": int(actor.global_track_id),
                "role": role_upper,
                "bbox_1080p": [round(float(v), 2) for v in actor.bbox_xyxy],
                "pitch_coords_metric": [
                    round(float(actor.pitch_x_meters), 3),
                    round(float(actor.pitch_y_meters), 3),
                ],
                "visibility": actor.visibility,
                "memory_age_sec": round(float(actor.memory_age_sec), 2),
            }
            if actor.jersey_number is not None:
                p_rec["jersey_number"] = int(actor.jersey_number)
            players.append(p_rec)
        return {
            "formation": stats.formation,
            "outfield_count": int(stats.outfield_count),
            "centroid_metric": [
                round(float(stats.centroid_meters[0]), 3),
                round(float(stats.centroid_meters[1]), 3),
            ],
            "defensive_line_depth_m": round(float(stats.defensive_line_depth_m), 3),
            "longitudinal_compactness_m": round(float(stats.longitudinal_compactness_m), 3),
            "lateral_stretch_m": round(float(stats.lateral_stretch_m), 3),
            "players": players,
        }

    referees = [
        {
            "track_id": int(actor.global_track_id),
            "pitch_coords_metric": [
                round(float(actor.pitch_x_meters), 3),
                round(float(actor.pitch_y_meters), 3),
            ],
        }
        for actor in frame_out.actors_2d
        if actor.role == "referee"
    ]

    return {
        "frame_idx": int(frame_out.frame_id),
        "timestamp_ms": float(frame_out.timestamp_ms),
        "mode": frame_out.mode,
        "homography_matrix": _sanitize_matrix_3x3(
            frame_out.smoothed_homography_img_to_pitch
        ),
        "team_A": _build_team_block("team_A", frame_out.team_A_stats),
        "team_B": _build_team_block("team_B", frame_out.team_B_stats),
        "ball": {
            "is_detected": bool(frame_out.ball_2d.is_detected),
            "pitch_coords_metric": [
                round(float(frame_out.ball_2d.pitch_x_meters), 3),
                round(float(frame_out.ball_2d.pitch_y_meters), 3),
            ],
            "coasting_frames": int(frame_out.ball_2d.coasting_frames),
            "is_airborne_suspected": bool(frame_out.ball_2d.is_airborne_suspected),
        },
        "referees": referees,
    }


def to_sngamestate_frame_dict(
    frame_out: FrameTacticalOutput,
    image_id: str,
) -> list[dict[str, Any]]:
    """Serialize predictions for official sn-gamestate GS-HOTA evaluation.

    Preserves unclipped apron coordinates ([-3..108] x [-3..71] -> center-origin)
    and emits SoccerNet's 'left'/'right' team attribute.
    """
    predictions: list[dict[str, Any]] = []
    for actor in frame_out.actors_2d:
        # Never emit off-screen remembered ghosts into sn-gamestate evaluation predictions!
        if actor.visibility != "visible":
            continue
        x_sn, y_sn = fifa_to_soccernet(actor.pitch_x_meters, actor.pitch_y_meters)
        x1, y1, x2, y2 = actor.bbox_xyxy
        sn_role = "player" if actor.role == "outfield_player" else actor.role
        sn_team = actor.side_label if actor.side_label in ("left", "right") else None
        attrs: dict[str, Any] = {
            "role": sn_role,
            "team": sn_team,
        }
        if actor.jersey_number is not None:
            attrs["jersey"] = str(int(actor.jersey_number))
        predictions.append(
            {
                "image_id": str(image_id),
                "track_id": int(actor.global_track_id),
                "category_id": 1,
                "bbox_ltwh": [
                    round(float(x1), 2),
                    round(float(y1), 2),
                    round(float(x2 - x1), 2),
                    round(float(y2 - y1), 2),
                ],
                "bbox_pitch": {
                    "x_bottom_middle": round(x_sn, 4),
                    "y_bottom_middle": round(y_sn, 4),
                },
                "attributes": attrs,
            }
        )

    if frame_out.ball_2d.is_detected:
        bx_sn, by_sn = fifa_to_soccernet(
            frame_out.ball_2d.pitch_x_meters, frame_out.ball_2d.pitch_y_meters
        )
        predictions.append(
            {
                "image_id": str(image_id),
                "track_id": 999999,
                "category_id": 4,
                "bbox_pitch": {
                    "x_bottom_middle": round(bx_sn, 4),
                    "y_bottom_middle": round(by_sn, 4),
                },
                "attributes": {"role": "ball", "team": None},
            }
        )
    return predictions







