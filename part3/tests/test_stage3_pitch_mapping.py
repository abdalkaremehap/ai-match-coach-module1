"""Unit & integration test suite for Module 1 — Part 3 (Phases 1–8)."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pytest

from ai_match_module1 import GOAL_HEIGHT_M, PITCH_LENGTH_M, PITCH_WIDTH_M
from ai_match_module1.contracts import (
    BallState2D,
    CalibrationKeypoint,
    ClusteredEntity,
    FrameTacticalOutput,
    MappedActor2D,
    PitchCalibrationResult,
    TeamTacticalStats,
    clamp_to_fifa_pitch,
    fifa_to_soccernet,
    homography_to_ndc,
    invert_homography_safely,
    is_within_pitch_apron,
    ndc_to_homography,
    parse_tracks_from_contract,
    project_point_homography,
    soccernet_to_fifa,
    to_module3_tactical_payload,
    to_sngamestate_frame_dict,
    to_stage3_contract_c4,
    to_stage4_contract_c5,
    to_stage5_contract_c6,
)
from ai_match_module1.oracle_loader import SNGameStateClipReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MINI_CLIP_021 = PROJECT_ROOT / "data_mini" / "valid" / "SNGS-021"

# Authoritative Draft-07 JSON Schemas (from MODULE1_TEAM_SPECIFICATION.md)
SCHEMA_C4 = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["video_id", "frame_id", "timestamp_ms", "entities"],
    "properties": {
        "video_id": {"type": "string"},
        "frame_id": {"type": "integer", "minimum": 0},
        "timestamp_ms": {"type": "number", "minimum": 0.0},
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "global_track_id",
                    "role",
                    "team_id",
                    "bbox_xyxy",
                    "bottom_center_pixel",
                    "cluster_confidence",
                ],
                "properties": {
                    "global_track_id": {"type": "integer", "minimum": 1},
                    "role": {"type": "string", "enum": ["outfield_player", "goalkeeper", "referee", "ball"]},
                    "team_id": {"type": "string", "enum": ["team_A", "team_B", "neutral", "none"]},
                    "jersey_color_hex": {"type": "string", "pattern": "^#[0-9A-Fa-f]{6}$"},
                    "bbox_xyxy": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                    "bottom_center_pixel": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                    "cluster_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
            },
        },
    },
}

SCHEMA_C5 = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": [
        "video_id",
        "frame_id",
        "timestamp_ms",
        "calibration_status",
        "reprojection_error_pixels",
        "homography_matrix_3x3",
        "detected_keypoints",
    ],
    "properties": {
        "video_id": {"type": "string"},
        "frame_id": {"type": "integer", "minimum": 0},
        "timestamp_ms": {"type": "number", "minimum": 0.0},
        "calibration_status": {"type": "string", "enum": ["success", "low_confidence", "failed"]},
        "reprojection_error_pixels": {"type": "number", "minimum": 0.0},
        "homography_matrix_3x3": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "minItems": 3,
            "maxItems": 3,
        },
        "detected_keypoints": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["keypoint_id", "keypoint_name", "pixel_coords", "pitch_coords_meters", "confidence"],
                "properties": {
                    "keypoint_id": {"type": "integer", "minimum": 0},
                    "keypoint_name": {"type": "string"},
                    "pixel_coords": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                    "pitch_coords_meters": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
            },
        },
    },
}

SCHEMA_C6 = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": [
        "match_metadata",
        "frame_id",
        "timestamp_ms",
        "smoothed_homography_3x3",
        "players_2d",
        "ball_2d",
        "tactical_state",
    ],
    "properties": {
        "match_metadata": {
            "type": "object",
            "required": ["match_id", "pitch_length_meters", "pitch_width_meters"],
            "properties": {
                "match_id": {"type": "string"},
                "pitch_length_meters": {"type": "number", "enum": [105.0]},
                "pitch_width_meters": {"type": "number", "enum": [68.0]},
            },
        },
        "frame_id": {"type": "integer", "minimum": 0},
        "timestamp_ms": {"type": "number", "minimum": 0.0},
        "smoothed_homography_3x3": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "minItems": 3,
            "maxItems": 3,
        },
        "players_2d": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "global_track_id",
                    "team_id",
                    "role",
                    "pitch_x_meters",
                    "pitch_y_meters",
                    "speed_meters_per_sec",
                    "heading_degrees",
                ],
                "properties": {
                    "global_track_id": {"type": "integer", "minimum": 1},
                    "team_id": {"type": "string", "enum": ["team_A", "team_B", "neutral"]},
                    "role": {"type": "string", "enum": ["outfield_player", "goalkeeper", "referee"]},
                    "pitch_x_meters": {"type": "number", "minimum": 0.0, "maximum": 105.0},
                    "pitch_y_meters": {"type": "number", "minimum": 0.0, "maximum": 68.0},
                    "speed_meters_per_sec": {"type": "number", "minimum": 0.0, "maximum": 12.0},
                    "heading_degrees": {"type": "number", "minimum": 0.0, "maximum": 360.0},
                },
            },
        },
        "ball_2d": {
            "type": "object",
            "required": ["is_detected", "pitch_x_meters", "pitch_y_meters", "speed_meters_per_sec"],
            "properties": {
                "is_detected": {"type": "boolean"},
                "pitch_x_meters": {"type": "number", "minimum": 0.0, "maximum": 105.0},
                "pitch_y_meters": {"type": "number", "minimum": 0.0, "maximum": 68.0},
                "speed_meters_per_sec": {"type": "number", "minimum": 0.0, "maximum": 45.0},
            },
        },
        "tactical_state": {
            "type": "object",
            "required": [
                "team_A_formation",
                "team_B_formation",
                "team_A_centroid_meters",
                "team_B_centroid_meters",
                "defensive_line_depth_meters",
                "team_compactness_length_meters",
            ],
            "properties": {
                "team_A_formation": {"type": "string"},
                "team_B_formation": {"type": "string"},
                "team_A_centroid_meters": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "team_B_centroid_meters": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "defensive_line_depth_meters": {"type": "number"},
                "team_compactness_length_meters": {"type": "number"},
            },
        },
    },
}


# =============================================================================
# Phase 1 Tests — Coordinates, Homography Utilities & Dual JSON Contracts
# =============================================================================


class TestPhase1ContractsAndCoordinates:
    def test_fifa_constants(self) -> None:
        assert PITCH_LENGTH_M == 105.0
        assert PITCH_WIDTH_M == 68.0
        assert GOAL_HEIGHT_M == 2.44

    @pytest.mark.parametrize(
        ("x_sn", "y_sn", "x_fifa", "y_fifa"),
        [
            (0.0, 0.0, 52.5, 34.0),
            (-52.5, -34.0, 0.0, 0.0),
            (52.5, 34.0, 105.0, 68.0),
            (-12.5, 8.2, 40.0, 42.2),
        ],
    )
    def test_soccernet_fifa_roundtrip(
        self, x_sn: float, y_sn: float, x_fifa: float, y_fifa: float
    ) -> None:
        assert np.allclose(soccernet_to_fifa(x_sn, y_sn), (x_fifa, y_fifa), atol=1e-12)
        assert np.allclose(fifa_to_soccernet(x_fifa, y_fifa), (x_sn, y_sn), atol=1e-12)

    def test_apron_and_clamping(self) -> None:
        assert is_within_pitch_apron(-2.9, 70.5) is True
        assert is_within_pitch_apron(107.8, 0.0) is True
        assert is_within_pitch_apron(-3.5, 34.0) is False
        assert is_within_pitch_apron(float("nan"), 34.0) is False
        assert clamp_to_fifa_pitch(-2.0, 71.0) == (0.0, 68.0)

    def test_ndc_and_homography_helpers(self) -> None:
        h = np.array([[0.052, -0.004, 4.0], [0.002, 0.061, 1.5], [1e-5, 2e-5, 1.0]])
        h_ndc = homography_to_ndc(h, 1920, 1080)
        assert np.allclose(ndc_to_homography(h_ndc, 1920, 1080), h, atol=1e-9)

        h_inv = invert_homography_safely(h)
        assert h_inv is not None
        prod = h @ h_inv
        assert np.allclose(prod / prod[2, 2], np.eye(3), atol=1e-8)
        assert invert_homography_safely(np.zeros((3, 3))) is None

        pt = project_point_homography(np.eye(3), 12.0, 34.0)
        assert pt == (12.0, 34.0)
        # Degenerate w = 0 guard
        h_zero_w = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        assert project_point_homography(h_zero_w, 10.0, 20.0) is None

    def test_serializers_validate_against_draft07_schemas(self) -> None:
        h = np.array([[0.05, 0.0, 5.0], [0.0, 0.06, 2.0], [0.0, 0.0, 1.0]])

        c4 = to_stage3_contract_c4(
            "SNGS-021",
            10,
            400.0,
            [
                ClusteredEntity(
                    global_track_id=7,
                    role="outfield_player",
                    team_id="team_A",
                    side_label="left",
                    jersey_color_hex="#CC1122",
                    bbox_xyxy=(400.0, 300.0, 450.0, 420.0),
                    bottom_center_pixel=(425.0, 420.0),
                    cluster_confidence=0.97,
                )
            ],
        )
        jsonschema.validate(instance=c4, schema=SCHEMA_C4)
        _, _, _, parsed_c4 = parse_tracks_from_contract(c4)
        assert len(parsed_c4) == 1 and parsed_c4[0].team_id == "team_A"

        c5 = to_stage4_contract_c5(
            "SNGS-021",
            10,
            400.0,
            PitchCalibrationResult(
                calibration_status="low_confidence",
                reprojection_error_pixels=0.0,
                homography_img_to_pitch=h.tolist(),
                detected_keypoints=[
                    CalibrationKeypoint(
                        keypoint_id=0,
                        keypoint_name="center_spot",
                        pixel_coords=(960.0, 540.0),
                        pitch_coords_meters=(52.5, 34.0),
                        confidence=0.92,
                    )
                ],
            ),
        )
        jsonschema.validate(instance=c5, schema=SCHEMA_C5)
        assert math.isfinite(c5["reprojection_error_pixels"])

        # Adversarial C6 + Module 3 + sn-gamestate test (apron -1.5m, overspeed, undetected ball)
        frame_out = FrameTacticalOutput(
            match_id="SNGS-021",
            frame_id=10,
            timestamp_ms=400.0,
            smoothed_homography_img_to_pitch=h.tolist(),
            ball_2d=BallState2D(
                is_detected=False,
                pitch_x_meters=52.5,
                pitch_y_meters=34.0,
                speed_meters_per_sec=60.0,
                coasting_frames=3,
            ),
            team_A_stats=TeamTacticalStats(formation="4-3-3", outfield_count=10),
            team_B_stats=TeamTacticalStats(formation="4-4-2", outfield_count=10),
            actors_2d=[
                MappedActor2D(
                    global_track_id=7,
                    team_id="team_A",
                    side_label="left",
                    role="outfield_player",
                    bbox_xyxy=(400.0, 300.0, 450.0, 420.0),
                    pitch_x_meters=-1.5,
                    pitch_y_meters=34.0,
                    speed_meters_per_sec=18.5,
                    heading_degrees=-45.0,
                ),
                MappedActor2D(
                    global_track_id=23,
                    team_id="neutral",
                    side_label="neutral",
                    role="referee",
                    bbox_xyxy=(900.0, 400.0, 940.0, 500.0),
                    pitch_x_meters=50.0,
                    pitch_y_meters=30.0,
                    speed_meters_per_sec=3.0,
                    heading_degrees=90.0,
                ),
            ],
        )

        c6 = to_stage5_contract_c6(frame_out)
        jsonschema.validate(instance=c6, schema=SCHEMA_C6)
        assert c6["players_2d"][0]["pitch_x_meters"] == 0.0
        assert c6["players_2d"][0]["speed_meters_per_sec"] == 12.0
        assert c6["players_2d"][0]["heading_degrees"] == 315.0
        assert c6["ball_2d"]["is_detected"] is False
        assert c6["ball_2d"]["speed_meters_per_sec"] == 45.0

        m3 = to_module3_tactical_payload(frame_out)
        assert m3["team_A"]["players"][0]["role"] == "OUTFIELD"
        assert len(m3["referees"]) == 1

        sn = to_sngamestate_frame_dict(frame_out, "2021000010")
        assert sn[0]["bbox_pitch"]["x_bottom_middle"] == -54.0  # Unclipped apron preserved!
        assert sn[0]["attributes"]["team"] == "left"


# =============================================================================
# Phase 1 Integration Tests — Real SN-GSR-2025 Oracle Clip Streaming
# =============================================================================


@pytest.mark.data_mini
class TestOracleLoaderSNMini:
    def test_stream_first_five_frames_sngs021(self) -> None:
        if not MINI_CLIP_021.exists():
            pytest.skip("data_mini/valid/SNGS-021 not downloaded")

        reader = SNGameStateClipReader(MINI_CLIP_021)
        assert reader.clip_name == "SNGS-021"
        assert len(reader) == 750
        assert reader.fps == 25.0

        frames = list(reader.iter_frames(start_idx=0, max_frames=5, load_images=True))
        assert len(frames) == 5

        f0 = frames[0]
        assert f0.frame_idx == 0
        assert f0.timestamp_ms == 0.0
        assert f0.frame_bgr is not None
        assert f0.frame_bgr.shape == (1080, 1920, 3)
        assert len(f0.oracle_tracks) > 10
        # By default expose_gt_side=False so team_classifier cannot cheat
        assert all(t.side_label is None for t in f0.oracle_tracks)
        # Verify GT FIFA pitch coords exist and lie within reasonable pitch apron
        valid_gt = [g for g in f0.gt_annotations if g.gt_x_fifa is not None and g.gt_y_fifa is not None]
        assert len(valid_gt) > 10
        assert all(is_within_pitch_apron(g.gt_x_fifa, g.gt_y_fifa, margin_m=8.0) for g in valid_gt)

        # Verify SCHEMA_C3 round-trip from real Oracle frame
        c3_payload = reader.to_schema_c3_payload(f0)
        vid, fid, ts, parsed = parse_tracks_from_contract(c3_payload)
        assert vid == "SNGS-021" and fid == 0 and ts == 0.0
        assert len(parsed) == len(f0.oracle_tracks)


# =============================================================================
# Phase 3 Tests — Team & Role Clustering (PRTReID ONNX + CIE-Lab Fallback)
# =============================================================================

from ai_match_module1.contracts import TrackInput
from ai_match_module1.team_classifier import (
    TeamAndRoleClassifier,
    TeamClassifierConfig,
    extract_pitch_safe_lab_pigments,
    spherical_kmeans_k2,
    symmetric_pigment_distance,
)

PRTREID_ONNX_PATH = PROJECT_ROOT / "weights" / "prtreid_fp16.onnx"
PRTREID_CFG_PATH = PROJECT_ROOT / "weights" / "prtreid_config.json"


class TestPhase3TeamClassifier:
    def test_cyan_kit_protected_from_grass_mask_and_black_white_separated(self) -> None:
        # Cyan/teal jersey (BGR = (230, 220, 40) -> OpenCV H ~ 92) MUST survive pitch green mask
        cyan_torso = np.full((60, 40, 3), (230, 220, 40), dtype=np.uint8)
        c1, c2, rgb = extract_pitch_safe_lab_pigments(cyan_torso)
        assert rgb[2] > 180 and rgb[1] > 180 and rgb[0] < 80

        # Achromatic black vs white (even under shadow!) must stay far apart
        sunlit_black = np.full((60, 40, 3), (35, 35, 35), dtype=np.uint8)
        shadow_white = np.full((60, 40, 3), (150, 150, 150), dtype=np.uint8)
        sunlit_white = np.full((60, 40, 3), (235, 235, 235), dtype=np.uint8)

        sb1, sb2, _ = extract_pitch_safe_lab_pigments(sunlit_black)
        sw1, sw2, _ = extract_pitch_safe_lab_pigments(shadow_white)
        lw1, lw2, _ = extract_pitch_safe_lab_pigments(sunlit_white)

        d_white_white = symmetric_pigment_distance(sw1, sw2, lw1, lw2)
        d_black_shadow_white = symmetric_pigment_distance(sb1, sb2, sw1, sw2)
        assert d_white_white < d_black_shadow_white

    def test_symmetric_striped_pigment_order_invariance(self) -> None:
        red = np.array([50.0, 65.0, 45.0], dtype=np.float32)
        white = np.array([92.0, 0.0, 0.0], dtype=np.float32)
        assert symmetric_pigment_distance(red, white, white, red) == pytest.approx(0.0, abs=1e-6)

    def test_spherical_kmeans_and_ema_centroid_anti_flip(self) -> None:
        rng = np.random.default_rng(42)
        c_true_a = np.zeros(128, dtype=np.float32)
        c_true_a[0] = 1.0
        c_true_b = np.zeros(128, dtype=np.float32)
        c_true_b[1] = 1.0

        embs_a = c_true_a + 0.05 * rng.standard_normal((10, 128)).astype(np.float32)
        embs_b = c_true_b + 0.05 * rng.standard_normal((10, 128)).astype(np.float32)
        all_embs = np.vstack([embs_a, embs_b])

        centroids, labels = spherical_kmeans_k2(all_embs)
        assert centroids.shape == (2, 128)
        # First 10 and last 10 must be in opposite clusters (100% purity)
        assert len(set(labels[:10].tolist())) == 1
        assert len(set(labels[10:].tolist())) == 1
        assert labels[0] != labels[10]

    def test_cie_lab_fallback_clustering_and_c4_schema(self) -> None:
        # Synthetic 1080p green pitch frame with 4 red players (left) & 4 blue players (right) + 1 ball
        frame = np.full((1080, 1920, 3), (40, 140, 40), dtype=np.uint8)
        tracks: list[TrackInput] = []
        # Team Red on left side (x in 200..600)
        for i in range(4):
            x1, y1 = 200 + i * 100, 400
            x2, y2 = x1 + 60, y1 + 140
            frame[y1:y2, x1:x2] = (30, 30, 220)  # BGR Red
            tracks.append(TrackInput(global_track_id=i + 1, class_name="player", bbox_xyxy=(x1, y1, x2, y2)))
        # Team Blue on right side (x in 1100..1500)
        for i in range(4):
            x1, y1 = 1100 + i * 100, 400
            x2, y2 = x1 + 60, y1 + 140
            frame[y1:y2, x1:x2] = (220, 40, 30)  # BGR Blue
            tracks.append(TrackInput(global_track_id=i + 10, class_name="player", bbox_xyxy=(x1, y1, x2, y2)))
        # Referee (yellow)
        frame[400:540, 860:920] = (30, 220, 230)
        tracks.append(TrackInput(global_track_id=99, class_name="referee", bbox_xyxy=(860, 400, 920, 540)))
        # Ball
        tracks.append(TrackInput(global_track_id=100, class_name="ball", bbox_xyxy=(940, 520, 960, 540)))

        clf = TeamAndRoleClassifier(TeamClassifierConfig(onnx_path=None, trust_upstream_role=True))
        assert clf.backend == "cie_lab_fallback"

        entities = clf.classify_frame(frame, tracks, frame_id=0)
        c4 = to_stage3_contract_c4("synthetic_match", 0, 0.0, entities)
        jsonschema.validate(instance=c4, schema=SCHEMA_C4)

        by_id = {e.global_track_id: e for e in entities}
        red_teams = {by_id[i].team_id for i in range(1, 5)}
        blue_teams = {by_id[i].team_id for i in range(10, 14)}
        assert len(red_teams) == 1 and len(blue_teams) == 1
        assert red_teams != blue_teams
        assert by_id[1].side_label == "left"
        assert by_id[10].side_label == "right"
        assert by_id[99].role == "referee" and by_id[99].team_id == "neutral"
        assert by_id[100].role == "ball" and by_id[100].team_id == "none"

    def test_match_context_referee_outlier_guard_and_sweeper_gk(self) -> None:
        clf = TeamAndRoleClassifier(TeamClassifierConfig(onnx_path=None, trust_upstream_role=False))
        # Inject synthetic club centroids and track memories to verify match-context gating
        c_a = np.zeros(128, dtype=np.float32); c_a[0] = 1.0
        c_b = np.zeros(128, dtype=np.float32); c_b[1] = 1.0
        c_ref = np.zeros(128, dtype=np.float32); c_ref[2] = 1.0
        c_gk = np.zeros(128, dtype=np.float32); c_gk[3] = 1.0
        clf._centroids = np.stack([c_a, c_b], axis=0)
        clf._team_to_side = {"team_A": "left", "team_B": "right"}
        # Pretend neural runner is active so neural role gating runs
        clf.runner = object()  # type: ignore[assignment]

        from ai_match_module1.team_classifier import _TrackMemory

        # Case 1: Outfield player wearing Team A's kit who got a noisy single-crop p_ref=0.60
        # Because max_club_sim = 1.0 >= 0.52, match-context gate MUST reject false referee!
        mem_pl = _TrackMemory(
            track_id=1, n_obs=5, team_emb=c_a,
            role_probs=np.array([0.35, 0.03, 0.60, 0.02], dtype=np.float32),
        )
        tr_pl = TrackInput(global_track_id=1, class_name="player", bbox_xyxy=(100, 100, 150, 220))
        role_pl, team_pl, _ = clf._classify_track_role_and_team(tr_pl, mem_pl, pitch_x=40.0, image_width=1920)
        assert role_pl == "outfield_player" and team_pl == "team_A"

        # Case 2: Real referee wearing distinct 3rd kit (max_club_sim = 0.0 < 0.52) with p_ref=0.60
        mem_ref = _TrackMemory(
            track_id=2, n_obs=5, team_emb=c_ref,
            role_probs=np.array([0.35, 0.03, 0.60, 0.02], dtype=np.float32),
        )
        tr_ref = TrackInput(global_track_id=2, class_name="player", bbox_xyxy=(500, 100, 550, 220))
        role_ref, team_ref, _ = clf._classify_track_role_and_team(tr_ref, mem_ref, pitch_x=52.0, image_width=1920)
        assert role_ref == "referee" and team_ref == "neutral"

        # Case 3: Sweeper goalkeeper operating far outside the box (pitch_x = 38m, still in left half)
        mem_gk = _TrackMemory(
            track_id=3, n_obs=5, team_emb=c_gk,
            role_probs=np.array([0.20, 0.75, 0.03, 0.02], dtype=np.float32),
        )
        tr_gk = TrackInput(global_track_id=3, class_name="player", bbox_xyxy=(300, 100, 350, 220))
        role_gk, team_gk, _ = clf._classify_track_role_and_team(tr_gk, mem_gk, pitch_x=38.0, image_width=1920)
        assert role_gk == "goalkeeper" and team_gk == "team_A"
        assert mem_gk.locked_role == "goalkeeper"

    @pytest.mark.data_mini
    def test_prtreid_onnx_real_clip_sngs021(self) -> None:
        if not (MINI_CLIP_021.exists() and PRTREID_ONNX_PATH.exists()):
            pytest.skip("SNGS-021 or weights/prtreid_fp16.onnx not available")

        reader = SNGameStateClipReader(MINI_CLIP_021)
        clf = TeamAndRoleClassifier(
            TeamClassifierConfig(
                onnx_path=PRTREID_ONNX_PATH,
                config_json_path=PRTREID_CFG_PATH,
                use_gpu=True,
                trust_upstream_role=True,
            )
        )
        assert clf.backend == "prtreid_onnx"

        # Stream 15 frames spaced across clip (stride=50 -> full 30s clip coverage)
        gt_side_by_tid: dict[int, str] = {}
        pred_team_votes: dict[int, list[str]] = {}
        for idx in range(0, min(len(reader), 750), 50):
            frame = reader.get_frame(idx, load_image=True, expose_gt_side=False)
            assert frame.frame_bgr is not None
            pitch_x = {
                g.track_id: g.gt_x_fifa
                for g in frame.gt_annotations
                if g.gt_x_fifa is not None
            }
            entities = clf.classify_frame(
                frame.frame_bgr, frame.oracle_tracks, frame_id=frame.frame_idx, track_pitch_x=pitch_x
            )
            c4 = to_stage3_contract_c4(frame.clip_name, frame.frame_idx, frame.timestamp_ms, entities)
            jsonschema.validate(instance=c4, schema=SCHEMA_C4)

            for g in frame.gt_annotations:
                if g.class_name == "player" and g.side_label in ("left", "right"):
                    gt_side_by_tid[g.track_id] = g.side_label
            for e in entities:
                if e.role == "outfield_player" and e.team_id in ("team_A", "team_B"):
                    pred_team_votes.setdefault(e.global_track_id, []).append(e.team_id)

        # Evaluate permutation-invariant track-level outfield team clustering accuracy
        common = [tid for tid in gt_side_by_tid if tid in pred_team_votes]
        assert len(common) >= 12
        direct_hits = 0
        swap_hits = 0
        for tid in common:
            votes = pred_team_votes[tid]
            maj = "team_A" if votes.count("team_A") >= votes.count("team_B") else "team_B"
            gt = gt_side_by_tid[tid]
            if (maj == "team_A" and gt == "left") or (maj == "team_B" and gt == "right"):
                direct_hits += 1
            else:
                swap_hits += 1
        track_acc = max(direct_hits, swap_hits) / len(common)
        assert track_acc >= 0.95, f"Expected >=95% TeamTrack on SNGS-021, got {track_acc:.3f}"


# =============================================================================
# Phase 4 & Phase 5 Tests — Pitch Calibration, LK Coasting & SL(3) Smoothing
# =============================================================================

from ai_match_module1.homography_smoother import (
    HomographySmootherConfig,
    SL3HomographySmoother,
    normalize_to_sl3,
)
from ai_match_module1.pitch_calibrator import (
    KP_WORLD_2D,
    KP_WORLD_3D,
    LINE_NAME_TO_IDX,
    PitchCalibrator,
    PitchCalibratorConfig,
    complete_keypoints_from_lines,
    propagate_homography_lk,
    refine_camera_pnlcalib,
    solve_homography_magsac,
)

W32_ONNX_PATH = PROJECT_ROOT / "weights" / "hrnet_w32_calib_fp16.onnx"


def _synthetic_broadcast_homography(
    x_min: float = 10.0, x_max: float = 95.0, y_min: float = 2.0, y_max: float = 66.0,
    w: int = 1920, h: int = 1080,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a realistic perspective broadcast H_pitch_to_img & H_img_to_pitch."""
    src_pitch = np.array(
        [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]], dtype=np.float64
    )
    dst_img = np.array(
        [[0.18 * w, 0.22 * h], [0.82 * w, 0.22 * h], [0.95 * w, 0.90 * h], [0.05 * w, 0.90 * h]],
        dtype=np.float64,
    )
    h_p2i, _ = cv2.findHomography(src_pitch, dst_img)
    h_i2p = invert_homography_safely(h_p2i)
    assert h_p2i is not None and h_i2p is not None
    return h_p2i, h_i2p


class TestPhase4PitchCalibrator:
    def test_z_negative_244_goalposts_excluded_from_planar_homography(self) -> None:
        h_p2i_true, _ = _synthetic_broadcast_homography(0.0, 105.0, 0.0, 68.0)
        kp_dict: dict[int, dict[str, float]] = {}
        # 10 clean Z=0 keypoints (1-based NBJW IDs)
        for k1b in [1, 2, 3, 4, 5, 24, 25, 28, 29, 30]:
            pt = project_point_homography(h_p2i_true, float(KP_WORLD_2D[k1b - 1, 0]), float(KP_WORLD_2D[k1b - 1, 1]))
            assert pt is not None
            kp_dict[k1b] = {"x": pt[0], "y": pt[1], "p": 0.9}
        # Inject Z=-2.44m elevated crossbar keypoints (1-based 12, 15, 16, 19) shifted wildly upward by 200px
        for k1b in [12, 15, 16, 19]:
            kp_dict[k1b] = {"x": 500.0 + k1b * 5.0, "y": 50.0, "p": 0.95}

        h_i2p, h_p2i, inl, err, _ = solve_homography_magsac(kp_dict, None, 1920, 1080)
        assert h_i2p is not None and h_p2i is not None
        assert inl == 10
        assert err < 1e-4

    def test_24_line_virtual_keypoint_bridge_recovers_homography(self) -> None:
        h_p2i_true, _ = _synthetic_broadcast_homography(0.0, 55.0, 0.0, 68.0)

        def _line_dict_entry(p1: tuple[float, float], p2: tuple[float, float]) -> dict[str, float]:
            q1 = project_point_homography(h_p2i_true, p1[0], p1[1])
            q2 = project_point_homography(h_p2i_true, p2[0], p2[1])
            assert q1 is not None and q2 is not None
            return {"x_1": q1[0], "y_1": q1[1], "x_2": q2[0], "y_2": q2[1], "p_1": 0.8, "p_2": 0.8}

        lines = {
            LINE_NAME_TO_IDX["Side line top"] + 1: _line_dict_entry((0.0, 0.0), (105.0, 0.0)),
            LINE_NAME_TO_IDX["Side line bottom"] + 1: _line_dict_entry((0.0, 68.0), (105.0, 68.0)),
            LINE_NAME_TO_IDX["Side line left"] + 1: _line_dict_entry((0.0, 0.0), (0.0, 68.0)),
            LINE_NAME_TO_IDX["Big rect. left main"] + 1: _line_dict_entry((16.5, 13.84), (16.5, 54.16)),
            LINE_NAME_TO_IDX["Big rect. left top"] + 1: _line_dict_entry((0.0, 13.84), (16.5, 13.84)),
            LINE_NAME_TO_IDX["Big rect. left bottom"] + 1: _line_dict_entry((0.0, 54.16), (16.5, 54.16)),
        }
        # Zero direct keypoints — strictly synthesized by 24-line bridge!
        comp = complete_keypoints_from_lines({}, lines, 1920, 1080)
        assert len(comp) >= 6
        h_i2p, _, inl, err, _ = solve_homography_magsac({}, lines, 1920, 1080)
        assert h_i2p is not None and inl >= 6 and err < 1e-3

    def test_penalty_box_zoom_passes_ndc_cond_guard_and_collinear_rejected(self) -> None:
        # Tight right penalty-box zoom [88.5..105] x [13.84..54.16]
        h_p2i_zoom, h_i2p_zoom = _synthetic_broadcast_homography(88.5, 105.0, 13.84, 54.16)
        assert float(np.linalg.cond(homography_to_ndc(h_i2p_zoom, 1920, 1080))) < 1e4

        kp_zoom = {}
        for k1b in [6, 7, 10, 11, 22, 23, 26, 27]:
            pt = project_point_homography(h_p2i_zoom, float(KP_WORLD_2D[k1b - 1, 0]), float(KP_WORLD_2D[k1b - 1, 1]))
            assert pt is not None
            kp_zoom[k1b] = {"x": pt[0], "y": pt[1], "p": 0.9}
        h_res, _, inl, err, _ = solve_homography_magsac(kp_zoom, None, 1920, 1080)
        assert h_res is not None and inl >= 6 and err < 1e-3

        # Collinear touchline points only (1, 2, 3 -> all Y=0) MUST be rejected!
        kp_col = {k: {"x": float(k * 400), "y": 200.0, "p": 0.9} for k in [1, 2, 3]}
        h_bad, _, _, _, _ = solve_homography_magsac(kp_col, None, 1920, 1080)
        assert h_bad is None

    def test_pitch_polygon_lk_coasting_tracks_camera_pan(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 540, 960
        # High-texture grass pattern so Shi-Tomasi finds rich ground features
        base = rng.integers(50, 200, size=(h, w), dtype=np.uint8)
        base = cv2.GaussianBlur(base, (3, 3), 0.7)
        # Simulate camera pan (+8 px right, -3 px up -> image shifts by (-8, +3))
        m_shift = np.array([[1.0, 0.0, -8.0], [0.0, 1.0, 3.0]], dtype=np.float32)
        shifted = cv2.warpAffine(base, m_shift, (w, h), borderMode=cv2.BORDER_REFLECT)
        # Corrupt a moving player bbox in frame 2 so we verify actor masking protects LK!
        player_box = (400.0, 220.0, 480.0, 360.0)
        shifted[220:360, 400:480] = 255

        _, h_i2p_prev = _synthetic_broadcast_homography(10.0, 95.0, 2.0, 66.0, w=w, h=h)
        h_i2p_new, fb_err = propagate_homography_lk(base, shifted, h_i2p_prev, exclude_bboxes=[player_box])
        assert h_i2p_new is not None and fb_err < 1.0

        # A static ground point at (480, 270) in prev moved to (472, 273) in curr -> must map to SAME pitch (X, Y)
        p_prev = project_point_homography(h_i2p_prev, 480.0, 270.0)
        p_curr = project_point_homography(h_i2p_new, 472.0, 273.0)
        assert p_prev is not None and p_curr is not None
        assert math.hypot(p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]) < 0.25

    def test_pnlcalib_polish_recovers_pinhole_and_distortion(self) -> None:
        w, h = 1920, 1080
        f_true, k1_true = 2000.0, -0.05
        k_true = np.array([[f_true, 0.0, w * 0.5], [0.0, f_true, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Build right-handed broadcast look-at camera from (52.5, 115.0, -28.0) looking at (52.5, 34.0, 0.0)
        cam_pos = np.array([52.5, 115.0, -28.0], dtype=np.float64)
        target = np.array([52.5, 34.0, 0.0], dtype=np.float64)
        z_cam = target - cam_pos
        z_cam /= np.linalg.norm(z_cam)
        x_cam = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        y_cam = np.cross(z_cam, x_cam)
        y_cam /= np.linalg.norm(y_cam)
        x_cam = np.cross(y_cam, z_cam)
        r_true = np.vstack([x_cam, y_cam, z_cam])
        rvec_true, _ = cv2.Rodrigues(r_true)
        rvec_true = rvec_true.reshape(3)
        tvec_true = -r_true @ cam_pos
        dist_true = np.array([k1_true, 0.0, 0.0, 0.0], dtype=np.float64)

        kp_ids = [1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 28, 29, 30, 12, 15, 16, 19]
        obj = KP_WORLD_3D[[k - 1 for k in kp_ids]]
        proj, _ = cv2.projectPoints(obj, rvec_true, tvec_true, k_true, dist_true)
        proj = proj.reshape(-1, 2)

        cal_kps = [
            CalibrationKeypoint(
                keypoint_id=k,
                keypoint_name=f"kp_{k:02d}",
                pixel_coords=(float(px), float(py)),
                pitch_coords_meters=(float(KP_WORLD_3D[k - 1, 0]), float(KP_WORLD_3D[k - 1, 1])),
                pitch_z_meters=float(KP_WORLD_3D[k - 1, 2]),
                confidence=0.95,
            )
            for k, (px, py) in zip(kp_ids, proj)
        ]
        # Build planar Z=0 init homography
        z0_p = np.array([KP_WORLD_2D[k - 1] for k in kp_ids[:14]], dtype=np.float64)
        z0_i = proj[:14]
        h_p2i_init, _ = cv2.findHomography(z0_p, z0_i, cv2.USAC_MAGSAC, 8.0)
        assert h_p2i_init is not None

        pol = refine_camera_pnlcalib(h_p2i_init, cal_kps, w, h)
        assert pol is not None
        h_i2p_ref, k_opt, k1_opt, err_px = pol
        assert err_px < 1.5
        assert abs(k1_opt - k1_true) < 0.04
        assert abs(k_opt[0, 0] - f_true) / f_true < 0.15

    @pytest.mark.data_mini
    def test_real_w32_live_and_lk_coasting_on_sngs021(self) -> None:
        if not (MINI_CLIP_021.exists() and W32_ONNX_PATH.exists()):
            pytest.skip("SNGS-021 or weights/hrnet_w32_calib_fp16.onnx not available")

        reader = SNGameStateClipReader(MINI_CLIP_021)
        cal = PitchCalibrator(
            PitchCalibratorConfig(
                mode="w32_live",
                w32_onnx_path=W32_ONNX_PATH,
                use_gpu=True,
                keyframe_interval=3,  # Frame 0 neural, Frames 1 & 2 LK coasted, Frame 3 neural
            )
        )
        proj_errs_m: list[float] = []
        for idx in range(6):
            f = reader.get_frame(idx, load_image=True)
            assert f.frame_bgr is not None
            boxes = [t.bbox_xyxy for t in f.oracle_tracks if t.class_name != "ball"]
            res = cal.calibrate_frame(f.frame_bgr, actor_bboxes=boxes)
            c5 = to_stage4_contract_c5(f.clip_name, f.frame_idx, f.timestamp_ms, res)
            jsonschema.validate(instance=c5, schema=SCHEMA_C5)
            assert res.calibration_status in ("success", "low_confidence")
            if idx in (1, 2, 4, 5):
                assert res.coasting_frames >= 1

            h_mat = np.asarray(res.homography_img_to_pitch, dtype=np.float64)
            for g in f.gt_annotations:
                if g.class_name == "player" and g.gt_x_fifa is not None and g.gt_y_fifa is not None:
                    x1, _, x2, y2 = g.bbox_xyxy
                    pt = project_point_homography(h_mat, 0.5 * (x1 + x2), y2)
                    if pt is not None:
                        proj_errs_m.append(math.hypot(pt[0] - g.gt_x_fifa, pt[1] - g.gt_y_fifa))

        assert len(proj_errs_m) >= 50
        med_err = float(np.median(proj_errs_m))
        assert med_err < 1.5, f"Expected <1.5m median 2D pitch error on SNGS-021, got {med_err:.2f}m"


class TestPhase5HomographySmoother:
    def test_sl3_normalization_preserves_positive_det_without_sign_flip(self) -> None:
        m_pos = np.diag([2.0, 3.0, 4.0])
        s_pos = normalize_to_sl3(m_pos)
        assert s_pos is not None and np.isclose(np.linalg.det(s_pos), 1.0, atol=1e-9)

        # Negative trace AND negative determinant -> real cbrt gives det = +1.0!
        m_neg = np.diag([-2.0, -3.0, -4.0])
        s_neg = normalize_to_sl3(m_neg)
        assert s_neg is not None and np.isclose(np.linalg.det(s_neg), 1.0, atol=1e-9)

    def test_jitter_reduction_and_smooth_pan_tracking(self) -> None:
        rng = np.random.default_rng(123)
        sm = SL3HomographySmoother(HomographySmootherConfig(alpha=0.45, beta=0.18))
        raw_xs, smooth_xs, true_xs = [], [], []
        for t in range(30):
            # Constant pan: pitch window slides right by +0.4m/frame
            _, h_true = _synthetic_broadcast_homography(10.0 + 0.4 * t, 70.0 + 0.4 * t, 2.0, 66.0)
            # Add synthetic calibration jitter to H_raw
            jitter = np.eye(3, dtype=np.float64)
            jitter[0, 2] = rng.normal(0.0, 0.35)
            jitter[1, 2] = rng.normal(0.0, 0.35)
            h_noisy = jitter @ h_true

            step = sm.update(h_noisy, 1920, 1080, calib_status="success")
            assert not step.cut_detected and step.measurement_accepted
            pt_true = project_point_homography(h_true, 960.0, 540.0)
            pt_raw = project_point_homography(h_noisy, 960.0, 540.0)
            pt_sm = project_point_homography(step.homography_img_to_pitch, 960.0, 540.0)
            assert pt_true is not None and pt_raw is not None and pt_sm is not None
            true_xs.append(pt_true[0])
            raw_xs.append(pt_raw[0])
            smooth_xs.append(pt_sm[0])

        # Second-order velocity diffs (jitter) must be significantly smaller after SL(3) smoothing
        raw_jitter = float(np.std(np.diff(raw_xs[5:])))
        smooth_jitter = float(np.std(np.diff(smooth_xs[5:])))
        assert smooth_jitter < raw_jitter * 0.75
        # And steady-state pan tracking error stays tiny (< 0.45m)
        assert float(np.mean(np.abs(np.array(smooth_xs[10:]) - np.array(true_xs[10:])))) < 0.45

    def test_hard_camera_cut_resets_zero_ghosting_and_singular_guarded(self) -> None:
        sm = SL3HomographySmoother()
        _, h_wide = _synthetic_broadcast_homography(5.0, 100.0, 0.0, 68.0)
        _, h_zoom = _synthetic_broadcast_homography(85.0, 105.0, 14.0, 54.0)

        for _ in range(5):
            st = sm.update(h_wide, 1920, 1080)
            assert not st.cut_detected

        # Abrupt wide -> right penalty-box camera cut MUST trigger reset & snap cleanly!
        st_cut = sm.update(h_zoom, 1920, 1080)
        assert st_cut.cut_detected is True
        p_true = project_point_homography(h_zoom, 960.0, 540.0)
        p_out = project_point_homography(st_cut.homography_img_to_pitch, 960.0, 540.0)
        assert p_true is not None and p_out is not None
        assert math.hypot(p_true[0] - p_out[0], p_true[1] - p_out[1]) < 1e-4

        # Singular / NaN input MUST be rejected gracefully without corrupting state
        st_bad = sm.update(np.zeros((3, 3)), 1920, 1080, calib_status="failed")
        assert st_bad.measurement_accepted is False
        assert np.all(np.isfinite(st_bad.homography_img_to_pitch))


# =============================================================================
# Phase 6 & Phase 7 Tests — 2D Tactical Mapping, Formations, Pipeline & Viz
# =============================================================================

from ai_match_module1.pipeline import Module1Part3Pipeline, PipelineConfig
from ai_match_module1.tactical_mapper import (
    FORMATION_TEMPLATES,
    TacticalMapper2D,
    TacticalMapperConfig,
    compute_voronoi_control_pct,
    match_formation_hungarian_fov,
)
from ai_match_module1.visualizer import TacticalVisualizer


class TestPhase6And7TacticalPipeline:
    def test_ballistic_ball_coasting_caps_at_five_frames_and_detects_airborne(self) -> None:
        mapper = TacticalMapper2D(TacticalMapperConfig(fps=25.0, max_ball_coast_frames=5))
        h_id = np.eye(3, dtype=np.float64)

        # Feed 4 frames of accelerating ball motion along X: x = 20 + 10*t + 5*t^2
        for f_idx in range(4):
            t = f_idx / 25.0
            bx = 20.0 + 10.0 * t + 5.0 * (t ** 2)
            by = 34.0
            ball_ent = ClusteredEntity(
                global_track_id=999, role="ball", team_id="none", side_label="none",
                bbox_xyxy=(bx - 2, by - 2, bx + 2, by), bottom_center_pixel=(bx, by), cluster_confidence=1.0,
            )
            out = mapper.map_frame("m1", f_idx, f_idx * 40.0, [ball_ent], h_id)
            assert out.ball_2d.is_detected is True and out.ball_2d.coasting_frames == 0

        # Miss ball for 7 consecutive frames: frames 4..8 coast (1..5), frames 9..10 hold speed=0
        for miss_i in range(1, 8):
            f_idx = 3 + miss_i
            out = mapper.map_frame("m1", f_idx, f_idx * 40.0, [], h_id)
            assert out.ball_2d.is_detected is False
            if miss_i <= 5:
                assert out.ball_2d.coasting_frames == miss_i
                assert out.ball_2d.pitch_x_meters > 21.0
            else:
                assert out.ball_2d.coasting_frames == 5
                assert out.ball_2d.speed_meters_per_sec == 0.0

        # Sudden 2.0m jump in 1 frame (50 m/s > 32 m/s) MUST flag airborne & cap speed <= 45 m/s
        air_ball = ClusteredEntity(
            global_track_id=999, role="ball", team_id="none", side_label="none",
            bbox_xyxy=(25.0, 32.0, 27.0, 34.0), bottom_center_pixel=(26.0, 34.0), cluster_confidence=1.0,
        )
        out1 = mapper.map_frame("m1", 20, 800.0, [air_ball], h_id)
        air_ball2 = ClusteredEntity(
            global_track_id=999, role="ball", team_id="none", side_label="none",
            bbox_xyxy=(27.0, 32.0, 29.0, 34.0), bottom_center_pixel=(28.0, 34.0), cluster_confidence=1.0,
        )
        out2 = mapper.map_frame("m1", 21, 840.0, [air_ball2], h_id)
        assert out2.ball_2d.is_airborne_suspected is True
        assert out2.ball_2d.speed_meters_per_sec <= 45.0

    def test_fov_masked_hungarian_formation_and_voronoi(self) -> None:
        # Construct exact 4-3-3 and 4-4-2 shapes shifted into attacking half
        pts_433 = FORMATION_TEMPLATES["4-3-3"] * np.array([50.0, 56.0]) + np.array([30.0, 6.0])
        form, conf = match_formation_hungarian_fov(pts_433, attacking_right=True)
        assert form == "4-3-3" and conf > 0.70

        # Mirrored 4-4-2 attacking left
        pts_442_left = FORMATION_TEMPLATES["4-4-2"] * np.array([45.0, 54.0]) + np.array([25.0, 7.0])
        pts_442_left[:, 0] = PITCH_LENGTH_M - pts_442_left[:, 0]
        pts_442_left[:, 1] = PITCH_WIDTH_M - pts_442_left[:, 1]
        form2, conf2 = match_formation_hungarian_fov(pts_442_left, attacking_right=False)
        assert form2 == "4-4-2" and conf2 > 0.70

        # Fewer than 6 visible outfielders -> MUST return 'unknown'
        form_u, conf_u = match_formation_hungarian_fov(pts_433[:4], attacking_right=True)
        assert form_u == "unknown" and conf_u == 0.0

        # Voronoi control sums strictly to 100.0%
        va, vb = compute_voronoi_control_pct(pts_433, pts_442_left)
        assert va + vb == pytest.approx(100.0, abs=0.05)

    def test_kalman_rejects_teleport_spike_and_bottom_border_clamps(self) -> None:
        mapper = TacticalMapper2D(TacticalMapperConfig(fps=25.0))
        h_id = np.eye(3, dtype=np.float64)
        e0 = ClusteredEntity(
            global_track_id=7, role="outfield_player", team_id="team_A", side_label="left",
            bbox_xyxy=(48.0, 30.0, 52.0, 34.0), bottom_center_pixel=(50.0, 34.0), cluster_confidence=0.95,
        )
        out0 = mapper.map_frame("m1", 0, 0.0, [e0], h_id)
        assert out0.actors_2d[0].pitch_x_meters == pytest.approx(50.0, abs=0.1)

        # Single-frame teleport spike +25m in 40ms -> Kalman jump guard MUST reject it!
        e_spike = ClusteredEntity(
            global_track_id=7, role="outfield_player", team_id="team_A", side_label="left",
            bbox_xyxy=(73.0, 30.0, 77.0, 34.0), bottom_center_pixel=(75.0, 34.0), cluster_confidence=0.95,
        )
        out1 = mapper.map_frame("m1", 1, 40.0, [e_spike], h_id)
        assert abs(out1.actors_2d[0].pitch_x_meters - 50.0) < 2.0

        # Sustained consistent observations (>=5 consecutive frames at x=75.0) MUST recover from latch-up!
        for k in range(2, 6):
            out_k = mapper.map_frame("m1", k, k * 40.0, [e_spike], h_id)
        assert out_k.actors_2d[0].pitch_x_meters == pytest.approx(75.0, abs=0.2)

    @pytest.mark.data_mini
    def test_end_to_end_live_pipeline_and_visualizer_on_sngs021(self) -> None:
        if not (MINI_CLIP_021.exists() and W32_ONNX_PATH.exists() and PRTREID_ONNX_PATH.exists()):
            pytest.skip("SNGS-021 or ONNX weights not available")

        reader = SNGameStateClipReader(MINI_CLIP_021)
        pipe = Module1Part3Pipeline(
            PipelineConfig(
                mode="LIVE",
                weights_dir=PROJECT_ROOT / "weights",
                use_gpu=True,
                fps=reader.fps,
                live_keyframe_interval=3,
            )
        )
        viz = TacticalVisualizer()

        # Stream 12 frames via SCHEMA_C3 payload to verify full end-to-end contract chain + bounded deque
        for idx in range(12):
            f = reader.get_frame(idx, load_image=True, expose_gt_side=False)
            assert f.frame_bgr is not None
            c3 = reader.to_schema_c3_payload(f)
            art = pipe.process_contract_payload(f.frame_bgr, c3)

            c4 = to_stage3_contract_c4(f.clip_name, f.frame_idx, f.timestamp_ms, art.entities)
            c5 = to_stage4_contract_c5(f.clip_name, f.frame_idx, f.timestamp_ms, art.calibration)
            c6 = to_stage5_contract_c6(art.tactical)
            jsonschema.validate(instance=c4, schema=SCHEMA_C4)
            jsonschema.validate(instance=c5, schema=SCHEMA_C5)
            jsonschema.validate(instance=c6, schema=SCHEMA_C6)
            m3 = to_module3_tactical_payload(art.tactical)
            assert "team_A" in m3 and "team_B" in m3 and "ball" in m3
            sn = to_sngamestate_frame_dict(art.tactical, f.image_id)
            assert len(sn) >= 10

            if idx == 11:
                vis = viz.render_broadcast_overlay(f.frame_bgr, art.tactical, calib=art.calibration, fps=25.0)
                assert vis.shape == f.frame_bgr.shape

        # Bounded streaming memory guarantee: deque maxlen == 10 even after 12 frames
        assert len(pipe.recent_outputs) == 10


# =============================================================================
# Phase 8 Adversarial & Multi-Mode Stress Tests
# =============================================================================

W48_KP_ONNX_PATH = PROJECT_ROOT / "weights" / "hrnetv2_w48_kp_teacher_fp16.onnx"
W48_LN_ONNX_PATH = PROJECT_ROOT / "weights" / "hrnetv2_w48_lines_teacher_fp16.onnx"


class TestPhase8AdversarialStress:
    def test_zero_tracks_and_crowded_30_actors_c4_c5_c6_valid(self) -> None:
        pipe = Module1Part3Pipeline(
            PipelineConfig(mode="LIVE", weights_dir="/nonexistent_fallback", use_prtreid_onnx=False)
        )
        frame = np.full((1080, 1920, 3), (40, 130, 40), dtype=np.uint8)

        # 1) Zero-track frame must not crash and must emit valid SCHEMA_C4/C5/C6
        art0 = pipe.process_frame(frame, [], match_id="stress", frame_id=0, timestamp_ms=0.0)
        jsonschema.validate(instance=to_stage3_contract_c4("stress", 0, 0.0, art0.entities), schema=SCHEMA_C4)
        jsonschema.validate(instance=to_stage4_contract_c5("stress", 0, 0.0, art0.calibration), schema=SCHEMA_C5)
        jsonschema.validate(instance=to_stage5_contract_c6(art0.tactical), schema=SCHEMA_C6)

        # 2) Crowded 30-actor frame (outfield + GKs + refs + ball)
        tracks: list[TrackInput] = []
        for i in range(1, 29):
            x1 = 100 + (i % 14) * 120
            y1 = 300 if i <= 14 else 620
            col = (20, 20, 220) if i % 2 == 0 else (220, 40, 20)
            frame[y1 : y1 + 120, x1 : x1 + 50] = col
            tracks.append(TrackInput(global_track_id=i, class_name="player", bbox_xyxy=(x1, y1, x1 + 50, y1 + 120)))
        tracks.append(TrackInput(global_track_id=29, class_name="referee", bbox_xyxy=(900, 450, 950, 570)))
        tracks.append(TrackInput(global_track_id=30, class_name="ball", bbox_xyxy=(950, 520, 970, 540)))

        art1 = pipe.process_frame(frame, tracks, match_id="stress", frame_id=1, timestamp_ms=40.0)
        jsonschema.validate(instance=to_stage3_contract_c4("stress", 1, 40.0, art1.entities), schema=SCHEMA_C4)
        jsonschema.validate(instance=to_stage5_contract_c6(art1.tactical), schema=SCHEMA_C6)

    def test_100_frame_long_horizon_cuts_and_nan_recovery(self) -> None:
        sm = SL3HomographySmoother()
        mapper = TacticalMapper2D(TacticalMapperConfig(fps=25.0))
        cuts_seen = 0
        for t in range(100):
            if t in (30, 60, 80):
                # Abrupt wide <-> penalty-box cut
                _, h_in = _synthetic_broadcast_homography(85.0, 105.0, 14.0, 54.0) if t == 30 else _synthetic_broadcast_homography(5.0, 100.0, 0.0, 68.0)
                status = "success"
            elif t in (15, 45, 70):
                # Corrupted NaN / singular calibration dropout
                h_in = np.full((3, 3), float("nan"))
                status = "failed"
            else:
                shift = 0.15 * (t % 30)
                _, h_in = _synthetic_broadcast_homography(10.0 + shift, 80.0 + shift, 2.0, 66.0)
                status = "success"

            st = sm.update(h_in, 1920, 1080, calib_status=status)  # type: ignore[arg-type]
            assert np.all(np.isfinite(st.homography_img_to_pitch))
            if st.cut_detected:
                cuts_seen += 1

            ent = ClusteredEntity(
                global_track_id=1, role="outfield_player", team_id="team_A", side_label="left",
                bbox_xyxy=(900.0, 480.0, 960.0, 600.0), bottom_center_pixel=(930.0, 600.0), cluster_confidence=0.9,
            )
            out = mapper.map_frame("long", t, t * 40.0, [ent], st.homography_img_to_pitch)
            c6 = to_stage5_contract_c6(out)
            jsonschema.validate(instance=c6, schema=SCHEMA_C6)
        assert cuts_seen >= 2

    @pytest.mark.data_mini
    def test_paused_refined_and_offline_w48_modes_on_sngs021(self) -> None:
        if not (MINI_CLIP_021.exists() and W48_KP_ONNX_PATH.exists() and W48_LN_ONNX_PATH.exists()):
            pytest.skip("SNGS-021 or W48 teacher ONNX weights not available")

        reader = SNGameStateClipReader(MINI_CLIP_021)
        f0 = reader.get_frame(0, load_image=True, expose_gt_side=False)
        assert f0.frame_bgr is not None

        for mode in ("PAUSED_REFINED", "OFFLINE_EVAL"):
            pipe = Module1Part3Pipeline(
                PipelineConfig(mode=mode, weights_dir=PROJECT_ROOT / "weights", use_gpu=True)  # type: ignore[arg-type]
            )
            art = pipe.process_frame(f0.frame_bgr, f0.oracle_tracks, f0.clip_name, f0.frame_idx, f0.timestamp_ms)
            assert art.calibration.calibration_status in ("success", "low_confidence")
            jsonschema.validate(instance=to_stage5_contract_c6(art.tactical), schema=SCHEMA_C6)
            del pipe


class TestAuditHardeningA3ThroughA10:
    """Targeted regression tests verifying senior-review audit fixes A3 through A10."""

    def test_a4_a5_mode_thresholds_and_guarded_virtual_intersections(self) -> None:
        from ai_match_module1.pitch_calibrator import _seg_intersect_2d, complete_keypoints_from_lines

        # A4: Mode-specific default line thresholds (0.22 for W32, 0.388 for W48)
        c_w32 = PitchCalibrator(PitchCalibratorConfig(mode="w32_live", w32_onnx_path=None))
        c_w48 = PitchCalibrator(PitchCalibratorConfig(mode="w48_refined", w48_kp_onnx_path=None))
        assert abs(c_w32.line_threshold - 0.22) < 1e-6
        assert abs(c_w48.line_threshold - 0.388) < 1e-6

        # A5: Near-parallel segments (sin theta < 0.25) MUST be rejected
        pt_par = _seg_intersect_2d(0.0, 0.0, 500.0, 0.0, 0.0, 20.0, 500.0, 25.0, min_seg_len_px=50.0, min_sin_theta=0.25)
        assert pt_par is None
        # Orthogonal segments pass cleanly
        pt_orth = _seg_intersect_2d(0.0, 100.0, 500.0, 100.0, 250.0, 0.0, 250.0, 300.0, min_seg_len_px=50.0, min_sin_theta=0.25)
        assert pt_orth is not None and abs(pt_orth[0] - 250.0) < 1e-3 and abs(pt_orth[1] - 100.0) < 1e-3

        # A5: Far out-of-frame intersections (> +-0.20x) rejected
        far_lines = {
            1: {"x_1": 100.0, "y_1": 100.0, "x_2": 400.0, "y_2": 100.0, "p_1": 0.9, "p_2": 0.9},   # Big rect left top
            3: {"x_1": -700.0, "y_1": 0.0, "x_2": -700.0, "y_2": 500.0, "p_1": 0.9, "p_2": 0.9},  # Far OOB x=-700
        }
        comp = complete_keypoints_from_lines({}, far_lines, img_w=1920, img_h=1080, oob_margin_frac=0.20)
        assert all(-0.20 * 1920 <= v["x"] <= 1.20 * 1920 for v in comp.values())

    def test_a6_deadband_closed_and_zero_phase_offline_smoother(self) -> None:
        from ai_match_module1.homography_smoother import smooth_sequence_zero_phase

        sm = SL3HomographySmoother()
        _, h_base = _synthetic_broadcast_homography(10.0, 80.0, 2.0, 66.0)
        _, h_spike = _synthetic_broadcast_homography(75.0, 105.0, 14.0, 54.0)
        sm.update(h_base, 1920, 1080, precomputed_bhatt=0.05)

        # Single-frame calibration spike in the old [0.22, 0.45) deadband (bhatt=0.30) MUST NOT reset!
        st1 = sm.update(h_spike, 1920, 1080, precomputed_bhatt=0.30)
        assert not st1.cut_detected and not st1.measurement_accepted

        # 2nd consecutive consistent shifted frame DOES trigger reset cleanly
        st2 = sm.update(h_spike, 1920, 1080, precomputed_bhatt=0.30)
        assert st2.cut_detected and st2.measurement_accepted

        # Zero-phase smoother reduces noisy RANSAC jitter vs raw sequence without crossing cuts
        rng = np.random.default_rng(12)
        raw_hs = []
        for t in range(30):
            dx = 0.2 * t + float(rng.normal(0.0, 0.35))
            _, h = _synthetic_broadcast_homography(10.0 + dx, 80.0 + dx, 2.0, 66.0)
            raw_hs.append(h)
        zp_hs = smooth_sequence_zero_phase(raw_hs, 1920, 1080)
        raw_c = [project_point_homography(h, 960.0, 540.0)[0] for h in raw_hs]  # type: ignore[index]
        zp_c = [project_point_homography(h, 960.0, 540.0)[0] for h in zp_hs]  # type: ignore[index]
        assert float(np.std(np.diff(zp_c))) < float(np.std(np.diff(raw_c))) * 0.65

    def test_a7_a8_timestamp_dt_fov_voronoi_airborne_arc_and_cut_reset(self) -> None:
        # A7: 25 FPS and 30 FPS timestamp_ms streams with identical 6.0 m/s physical motion
        # produce matching physical speeds even when cfg.fps=25.0 (eliminating the 20% 30-FPS bias!)
        _, h_i2p = _synthetic_broadcast_homography(0.0, 105.0, 0.0, 68.0)
        h_p2i = np.linalg.inv(h_i2p)

        def _run_const_speed(fps_stream: float) -> tuple[float, TacticalMapper2D]:
            m = TacticalMapper2D(TacticalMapperConfig(fps=25.0))
            n_steps = int(round(1.0 * fps_stream))  # Exact 1.0 second of motion
            last_spd = 0.0
            for t in range(n_steps):
                ts_ms = t * (1000.0 / fps_stream)
                px_m = 20.0 + 6.0 * (ts_ms / 1000.0)
                ix, iy = project_point_homography(h_p2i, px_m, 34.0)  # type: ignore[misc]
                ent = ClusteredEntity(
                    global_track_id=10, role="outfield_player", team_id="team_A", side_label="left",
                    bbox_xyxy=(ix - 20, iy - 80, ix + 20, iy), bottom_center_pixel=(ix, iy), cluster_confidence=0.95,
                )
                out = m.map_frame("fps_test", t, ts_ms, [ent], h_i2p)
                last_spd = out.actors_2d[0].speed_meters_per_sec
            return last_spd, m

        spd_25, _ = _run_const_speed(25.0)
        spd_30, mapper = _run_const_speed(30.0)
        assert spd_30 > 1.8 and abs(spd_30 - spd_25) < 0.30

        # A8: Propagated cut_detected resets Kalman without false teleport rejection
        ix_jump, iy_jump = project_point_homography(h_p2i, 85.0, 34.0)  # type: ignore[misc]
        ent_jump = ClusteredEntity(
            global_track_id=10, role="outfield_player", team_id="team_A", side_label="left",
            bbox_xyxy=(ix_jump - 20, iy_jump - 80, ix_jump + 20, iy_jump),
            bottom_center_pixel=(ix_jump, iy_jump), cluster_confidence=0.95,
        )
        out_cut = mapper.map_frame("fps_test", 31, 1033.3, [ent_jump], h_i2p, cut_detected=True)
        assert abs(out_cut.actors_2d[0].pitch_x_meters - 85.0) < 1.0

        # A8: Lofted 18 m/s airborne ball detected via image-plane vertical parabolic v(t) curvature
        mapper_b = TacticalMapper2D(TacticalMapperConfig(fps=25.0))
        airborne_flagged = False
        for k in range(6):
            t_s = k * 0.04
            bx_m = 30.0 + 18.0 * t_s  # Slow 18 m/s ground speed (< 32 m/s threshold!)
            # Parabolic gravity arc in image y: rises then falls with accel = 2*900 = 1800 px/s^2 > 0.32*1080
            img_y = 600.0 - 220.0 * t_s + 900.0 * (t_s ** 2)
            ball = ClusteredEntity(
                global_track_id=99, role="ball", team_id="none", side_label="none",
                bbox_xyxy=(950.0, img_y - 10.0, 970.0, img_y),
                bottom_center_pixel=(960.0, img_y), cluster_confidence=0.95,
            )
            ob = mapper_b.map_frame("arc", k, t_s * 1000.0, [ball], h_i2p)
            if ob.ball_2d.is_airborne_suspected:
                airborne_flagged = True
        assert airborne_flagged

        # A8: FOV-masked Voronoi ignores off-screen pitch territory
        pa = np.array([[25.0, 34.0]])
        pb = np.array([[35.0, 34.0]])
        va_full, _ = compute_voronoi_control_pct(pa, pb, fov_bounds=None)
        va_fov, _ = compute_voronoi_control_pct(pa, pb, fov_bounds=(20.0, 40.0, 0.0, 68.0))
        assert abs(va_fov - 50.0) < abs(va_full - 50.0)

    def test_a9_green_kit_guard_and_hysteresis_unlock(self) -> None:
        # A9: Neon-green jersey torso falls back to unmasked inner core instead of noise
        green_torso = np.full((64, 48, 3), (40, 210, 45), dtype=np.uint8)  # Pure vivid green BGR
        p1, _, mean_rgb = extract_pitch_safe_lab_pigments(green_torso)
        assert mean_rgb[1] > 180.0 and p1[1] < -20.0  # Preserves green pigment (negative CIE a*)

        # A9: Side lock hysteresis + reset_side_lock() hook
        clf = TeamAndRoleClassifier(TeamClassifierConfig(onnx_path=None, side_lock_confirm_frames=3))
        clf._sides_locked = True
        clf.reset_side_lock()
        assert not clf._sides_locked


class TestPhase2IntegrationAdapters:
    """Phase 2 end-to-end integration adapter & contract regression tests."""

    def test_gk_finalize_sides_offline_realigns_early_warmup_flip(self) -> None:
        from ai_match_module1.team_classifier import _TrackMemory

        clf = TeamAndRoleClassifier(TeamClassifierConfig(onnx_path=None))
        # Set up centroids & tracks so final clip-wide side_map is team_A=right, team_B=left
        clf._centroids = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        for tid in (1, 2, 3):
            m = _TrackMemory(track_id=tid, team_emb=np.array([1.0, 0.0], dtype=np.float32), pitch_x_history=[75.0])
            clf._tracks[tid] = m
        for tid in (4, 5, 6):
            m = _TrackMemory(track_id=tid, team_emb=np.array([0.0, 1.0], dtype=np.float32), pitch_x_history=[30.0])
            clf._tracks[tid] = m
        # Goalkeeper defends left goal (pitch_x=5.0m), so belongs to team_B ("left") —
        # even though on early warmup frame 0 they were mistakenly assigned team_A!
        clf._tracks[99] = _TrackMemory(track_id=99, pitch_x_history=[5.0, 6.0, 5.5])
        gk_ent = ClusteredEntity(
            global_track_id=99, role="goalkeeper", team_id="team_A", side_label="left",
            bbox_xyxy=(100.0, 300.0, 140.0, 420.0), bottom_center_pixel=(120.0, 420.0), cluster_confidence=0.9,
        )
        side_map = clf.finalize_sides_offline([[gk_ent]])
        assert side_map == {"team_A": "right", "team_B": "left"}
        assert gk_ent.team_id == "team_B" and gk_ent.side_label == "left"

    def test_tracks_json_reader_teams_export_jerseys_attach_and_stitch(self, tmp_path: Path) -> None:
        import json
        from ai_match_module1.io_adapters import (
            BALL_TRACK_ID,
            TracksJsonClipReader,
            attach_jerseys_to_tactical,
            export_teams_json,
            load_jerseys_json,
            stitch_tracks_by_jersey,
        )

        # Build synthetic 2-frame img1/ + Labels-GameState.json + INTERFACES.md tracks.json
        img_dir = tmp_path / "SNGS-999" / "img1"
        img_dir.mkdir(parents=True)
        dummy_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        cv2.imwrite(str(img_dir / "000001.jpg"), dummy_img)
        cv2.imwrite(str(img_dir / "000002.jpg"), dummy_img)
        (tmp_path / "SNGS-999" / "Labels-GameState.json").write_text(
            json.dumps({
                "images": [
                    {"image_id": "2999000001", "file_name": "000001.jpg"},
                    {"image_id": "2999000002", "file_name": "000002.jpg"},
                ]
            }),
            encoding="utf-8",
        )
        tracks_payload = {
            "video": "SNGS-999", "width": 1920, "height": 1080, "fps": 25,
            "frames": [
                {"frame": 1, "objects": [
                    {"track_id": 7, "bbox": [500.0, 400.0, 550.0, 520.0], "conf": 0.92, "cls": 0},
                    {"track_id": 1, "bbox": [900.0, 500.0, 920.0, 520.0], "conf": 0.70, "cls": 3, "state": "detected"},
                ]},
                {"frame": 2, "objects": [
                    {"track_id": 19, "bbox": [510.0, 400.0, 560.0, 520.0], "conf": 0.91, "cls": 0},
                    {"track_id": 1, "bbox": [910.0, 500.0, 930.0, 520.0], "conf": 0.50, "cls": 3, "state": "interpolated"},
                ]},
            ],
        }
        tracks_p = tmp_path / "tracks.json"
        tracks_p.write_text(json.dumps(tracks_payload), encoding="utf-8")

        reader = TracksJsonClipReader(img_dir, tracks_p, accept_interpolated_ball=False)
        frames = list(reader.iter_frames(load_images=False))
        assert len(frames) == 2
        assert frames[0].frame_idx == 0 and frames[0].image_id == "2999000001"
        assert frames[1].frame_idx == 1 and frames[1].image_id == "2999000002"
        # Defensive ball remap -> 999999 on frame 1; interpolated ball skipped on frame 2
        f0_balls = [t for t in frames[0].tracks if t.class_name == "ball"]
        f1_balls = [t for t in frames[1].tracks if t.class_name == "ball"]
        assert len(f0_balls) == 1 and f0_balls[0].global_track_id == BALL_TRACK_ID
        assert len(f1_balls) == 0

        # Export teams.json (ball excluded, ref -> -1, team_A -> 0)
        ents = [[
            ClusteredEntity(global_track_id=7, role="outfield_player", team_id="team_A", side_label="left",
                            bbox_xyxy=(500, 400, 550, 520), bottom_center_pixel=(525, 520), cluster_confidence=0.95),
            ClusteredEntity(global_track_id=19, role="outfield_player", team_id="team_A", side_label="left",
                            bbox_xyxy=(510, 400, 560, 520), bottom_center_pixel=(535, 520), cluster_confidence=0.92),
            ClusteredEntity(global_track_id=50, role="referee", team_id="neutral", side_label="neutral",
                            bbox_xyxy=(800, 400, 840, 520), bottom_center_pixel=(820, 520), cluster_confidence=0.99),
            ClusteredEntity(global_track_id=BALL_TRACK_ID, role="ball", team_id="none", side_label="none",
                            bbox_xyxy=(900, 500, 920, 520), bottom_center_pixel=(910, 510), cluster_confidence=0.80),
        ]]
        teams_out = export_teams_json("SNGS-999", ents, tmp_path / "teams.json")
        assert teams_out["teams"]["7"]["team"] == 0
        assert teams_out["teams"]["50"]["team"] == -1
        assert str(BALL_TRACK_ID) not in teams_out["teams"]

        # Parse jerseys.json + stitch disjoint same-team/same-jersey tracks 7 & 19
        jerseys_payload = {
            "video": "SNGS-999",
            "jerseys": {
                "7": {"jersey": 10, "conf": 0.96, "n_reads": 12},
                "19": {"jersey": 10, "conf": 0.94, "n_reads": 8},
                "50": {"jersey": -1, "conf": 0.0, "n_reads": 0},
            },
        }
        jerseys_p = tmp_path / "jerseys.json"
        jerseys_p.write_text(json.dumps(jerseys_payload), encoding="utf-8")
        jmap = load_jerseys_json(jerseys_p)
        assert jmap[7][0] == 10 and 50 not in jmap

        stitched, remap = stitch_tracks_by_jersey(tracks_payload, teams_out, jerseys_payload)
        assert remap == {19: 7}
        assert stitched["frames"][1]["objects"][0]["track_id"] == 7

        # Attach jersey onto FrameTacticalOutput and validate Draft-07 SCHEMA_C6 + sn-gamestate + visualizer
        tac = FrameTacticalOutput(
            match_id="SNGS-999", frame_id=0, timestamp_ms=0.0, mode="LIVE",
            smoothed_homography_img_to_pitch=np.eye(3).tolist(),
            ball_2d=BallState2D(is_detected=True, pitch_x_meters=52.5, pitch_y_meters=34.0),
            team_A_stats=TeamTacticalStats(formation="4-3-3", outfield_count=10),
            team_B_stats=TeamTacticalStats(formation="4-4-2", outfield_count=10),
            actors_2d=[
                MappedActor2D(
                    global_track_id=7, team_id="team_A", side_label="left", role="outfield_player",
                    bbox_xyxy=(500.0, 400.0, 550.0, 520.0), pitch_x_meters=40.0, pitch_y_meters=30.0,
                )
            ],
        )
        attach_jerseys_to_tactical(tac, jmap)
        c6 = to_stage5_contract_c6(tac)
        jsonschema.validate(instance=c6, schema=SCHEMA_C6)
        assert c6["players_2d"][0]["jersey_number"] == 10
        m3 = to_module3_tactical_payload(tac)
        assert m3["team_A"]["players"][0]["jersey_number"] == 10
        sngs = to_sngamestate_frame_dict(tac, image_id="2999000001")
        assert sngs[0]["attributes"]["jersey"] == "10" and sngs[0]["image_id"] == "2999000001"
        vis_img = TacticalVisualizer().render_broadcast_overlay(dummy_img, tac, embed_radar_pip=True)
        assert vis_img.shape == dummy_img.shape

    def test_offscreen_player_memory_persistence_closeup_hold_and_coach_dashboard(self) -> None:
        mapper = TacticalMapper2D(TacticalMapperConfig(fps=25.0, enable_offscreen_memory=True))
        # Camera views only the left half [0..50m] x [0..68m]
        _, h_left = _synthetic_broadcast_homography(0.0, 50.0, 0.0, 68.0)
        # Camera pans to right half [55..105m] x [0..68m]
        _, h_right = _synthetic_broadcast_homography(55.0, 105.0, 0.0, 68.0)

        p_left = ClusteredEntity(
            global_track_id=10, role="outfield_player", team_id="team_A", side_label="left",
            bbox_xyxy=(450.0, 400.0, 510.0, 520.0), bottom_center_pixel=(480.0, 520.0), cluster_confidence=0.95,
        )
        out0 = mapper.map_frame("m1", 0, 0.0, [p_left], h_left)
        assert len(out0.actors_2d) == 1 and out0.actors_2d[0].visibility == "visible"

        # Camera pans right -> p_left is no longer detected, MUST persist as off_screen_memory!
        out1 = mapper.map_frame("m1", 10, 400.0, [], h_right)
        assert len(out1.actors_2d) == 1
        assert out1.actors_2d[0].global_track_id == 10
        assert out1.actors_2d[0].visibility == "off_screen_memory"
        assert out1.actors_2d[0].memory_age_sec == pytest.approx(0.4, abs=0.05)

        # Off-screen memory MUST stay in C6 (tagged) & Module 3, but NEVER pollute sn-gamestate!
        c6 = to_stage5_contract_c6(out1)
        jsonschema.validate(instance=c6, schema=SCHEMA_C6)
        assert c6["players_2d"][0]["visibility"] == "off_screen_memory"
        sngs = to_sngamestate_frame_dict(out1, image_id="2999000011")
        assert all(p["category_id"] != 1 for p in sngs)

        # Sustained close-up / failed calibration (>=8 consecutive frames) MUST hold the last valid tactical board cleanly
        cal_fail = PitchCalibrationResult(
            calibration_status="failed", reprojection_error_pixels=999.0, homography_img_to_pitch=np.eye(3).tolist()
        )
        for k in range(11, 20):
            out_hold = mapper.map_frame("m1", k, k * 40.0, [], np.eye(3), calib_result=cal_fail)
        assert len(out_hold.actors_2d) == 1 and out_hold.actors_2d[0].global_track_id == 10

        # Coach Dashboard renders crisp 1920x720 split-screen without error
        vis = TacticalVisualizer()
        dash = vis.render_coach_dashboard(np.zeros((720, 1280, 3), dtype=np.uint8), out1, calib=cal_fail, fps=7.5)
        assert dash.shape == (720, 1920, 3)

    def test_option1_referee_geometry_prototype_and_conf_gating(self) -> None:
        """Verify Option 1.1 (sideline linesman + 1-ref cap), 1.2 (3rd ref prototype), and 1.3 (conf>=0.6 voting)."""
        from ai_match_module1.team_classifier import _TrackMemory
        clf = TeamAndRoleClassifier(TeamClassifierConfig(onnx_path=None, use_gpu=False))
        # Seed distinct unit centroids: team_A=[1,0,0], team_B=[0,1,0], ref=[0,0,1] (padded to 8-D)
        c_a = np.zeros(8, dtype=np.float32); c_a[0] = 1.0
        c_b = np.zeros(8, dtype=np.float32); c_b[1] = 1.0
        c_r = np.zeros(8, dtype=np.float32); c_r[2] = 1.0
        clf._centroids = np.stack([c_a, c_b], axis=0)
        for _ in range(4):
            clf._update_ref_prototype(c_r)
        assert clf._ref_centroid is not None and clf._ref_obs_count == 4

        # Dummy runner stub to exercise neural + prototype branch cleanly
        class _StubRunner:
            pass
        clf.runner = _StubRunner()  # type: ignore[assignment]

        # Option 1.3: Low-confidence (< 0.6) upstream ref votes MUST be ignored
        m_low = clf._tracks[101] = _TrackMemory(track_id=101, n_obs=3, team_emb=c_a.copy())
        assert clf._recent_role_weights(m_low) == (0.0, 0.0, 0.0)
        # Simulate classify_frame role vote gate directly
        tr_low = TrackInput(global_track_id=101, class_name="referee", bbox_xyxy=(100, 100, 140, 220), confidence=0.35)
        if float(tr_low.confidence) >= clf.cfg.role_vote_min_conf:
            m_low.recent_upstream_roles.append((tr_low.class_name, tr_low.confidence ** 2))
        assert clf._recent_role_weights(m_low)[2] == 0.0

        # Option 1.2: Brand-new post-cut track matching _ref_centroid (even with p_ref=0.0 & player label!) -> referee!
        m_new_ref = clf._tracks[202] = _TrackMemory(
            track_id=202, n_obs=1, team_emb=c_r.copy(),
            role_probs=np.array([0.99, 0.00, 0.01, 0.00], dtype=np.float32),
        )
        tr_new_ref = TrackInput(global_track_id=202, class_name="player", bbox_xyxy=(400, 300, 440, 420), confidence=0.80)
        role_nr, team_nr, _, _, off_nr = clf._classify_track_role_and_team_ext(
            tr_new_ref, m_new_ref, 50.0, 1920, pitch_xy=(50.0, 34.0)
        )
        assert role_nr == "referee" and team_nr == "neutral" and not off_nr

        # Option 1.1: Touchline linesman outside y=-1.7m -> referee/neutral, flagged off-pitch, excluded from outfield K=2!
        m_line = clf._tracks[303] = _TrackMemory(
            track_id=303, n_obs=5, team_emb=c_a.copy(),
            role_probs=np.array([0.15, 0.00, 0.85, 0.00], dtype=np.float32),
            last_pitch_xy=(25.0, -1.7),
        )
        assert not clf._is_candidate_outfield(m_line)
        tr_line = TrackInput(global_track_id=303, class_name="referee", bbox_xyxy=(200, 100, 230, 190), confidence=0.75)
        role_ln, team_ln, _, _, off_ln = clf._classify_track_role_and_team_ext(
            tr_line, m_line, 25.0, 1920, pitch_xy=(25.0, -1.7)
        )
        assert role_ln == "referee" and team_ln == "neutral" and off_ln
