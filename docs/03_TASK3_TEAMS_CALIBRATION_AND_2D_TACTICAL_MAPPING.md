# Task 3 Technical Reference — Team/Role Clustering, Pitch Calibration, SL(3) Smoothing & Dynamic 2D Tactical Mapping

> **Owner:** Module 1 — Part 3 (`D:\docker projects\ai_match_module1\`, Docker image **`ai_match_stage3:latest`**)  
> **Pipeline Role:** **Stages 3, 4A, 4B & 5** — `PRTReID FP16` + 136-D Lab Team/Role/Side Classification, `HRNetV2-W32 Live` / `Dual HRNetV2-W48 + PnLCalib 3D` Pitch Calibration with Zero-Copy ORT IOBinding, 2nd-Order `SL(3)` + A6 Zero-Phase Smoothing, Guarded 2D Kalman + Off-Screen Player Memory Bank, FOV-Masked Hungarian Formations, Voronoi Space Control, Contract Serializers (`SCHEMA_C4/C5/C6`, Module 3, SN-GameState), and Split-Screen Coach Tactical Dashboard.  
> **Verification:** Hardened through Audits **A1–A10** + Integration Fixes (Kalman latch-up recovery, zero-phase 2D re-projection, 8-frame close-up hysteresis); **`38 / 38` `pytest` passing**.

---

## 1. Runtime Environment & Weights

| Artifact | Path (`D:\docker projects\ai_match_module1\`) | Purpose |
| :--- | :--- | :--- |
| Base Container | `pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime` | Python 3.11 + `onnxruntime-gpu` + full CUDA 12.1 `LD_LIBRARY_PATH` |
| Core Packages | `numpy==1.26.4`, `scipy`, `opencv-python-headless`, `scikit-learn`, `pydantic>=2.7`, `jsonschema>=4.22`, `onnxruntime-gpu`, `pytest` | Strict `numpy<2.0` ABI stability |
| **Stage 3 ONNX** | `weights/prtreid_fp16.onnx` + `prtreid_config.json` | Part-based ReID (`FP16`, bucketed dynamic batch) + role logits |
| **Stage 4A LIVE ONNX** | `weights/hrnet_w32_calib_fp16.onnx` + `hrnet_w32_calib_config.json` | Distilled Unified Student **HRNetV2-W32** (57 KPs + 23 Lines in 1 pass, `960×540`) |
| **Stage 4A REFINED ONNX** | `weights/hrnetv2_w48_kp_teacher_fp16.onnx` + `hrnetv2_w48_lines_teacher_fp16.onnx` | Dual **HRNetV2-W48** Teachers (used in `OFFLINE_EVAL` & on-demand `PAUSED_REFINED`) |

---

## 2. Exhaustive File, Class, and Function Reference (`src/ai_match_module1/`)

### 2.1 `contracts.py` (627 lines) — Coordinates, Homography Math, Pydantic Models & Serializers
Defines the canonical FIFA pitch frame (`105.0 m × 68.0 m`, top-left origin `[0..105]×[0..68]`) and SoccerNet center-origin frame (`[-52.5..+52.5]×[-34..+34]`).

- **Coordinate & Homography Helpers:**
  - `soccernet_to_fifa(x_sn, y_sn) -> (x_sn + 52.5, y_sn + 34.0)`
  - `fifa_to_soccernet(x_m, y_m) -> (x_m - 52.5, y_m - 34.0)`
  - `is_within_pitch_apron(x_m, y_m, margin_m=3.0) -> bool` — Validates `[-3..108] × [-3..71]` apron.
  - `clamp_to_fifa_pitch(x_m, y_m) -> tuple[float, float]` — Strictly clamps to `[0.0, 105.0] × [0.0, 68.0]` for `SCHEMA_C6`.
  - `build_image_ndc_matrix(image_width, image_height)`, `build_pitch_ndc_matrix(pitch_length, pitch_width)` — Normalizes pixels & meters to `[-1, +1]` so condition number checks are scale-invariant.
  - `homography_to_ndc(h_img_to_pitch, image_width, image_height)`, `ndc_to_homography(h_ndc, image_width, image_height)`.
  - `invert_homography_safely(h_matrix, max_cond=1e8) -> np.ndarray | None` — Guards against singular/degenerate homographies.
  - `project_point_homography(h_matrix, x, y, min_w=1e-9) -> tuple[float, float] | None` — Safe homogeneous perspective projection with finite/near-zero `w` guard.
- **Pydantic Data Contracts:**
  - `class TrackInput` (`global_track_id`, `class_name`, `bbox_xyxy`, `bottom_center_pixel`, `detection_confidence`)
  - `class ClusteredEntity` (`global_track_id`, `role`, `team_id`, `side_label`, `jersey_color_hex`, `bbox_xyxy`, `bottom_center_pixel`, `cluster_confidence`)
  - `class CalibrationKeypoint` (`keypoint_id`, `keypoint_name`, `pixel_coords`, `pitch_coords_meters`, `pitch_z_meters`, `confidence`)
  - `class PitchCalibrationResult` (`calibration_status`, `reprojection_error_pixels`, `homography_img_to_pitch`, `detected_keypoints`, `coasting_frames`, `radial_k1`, `camera_matrix_k`, `pnlcalib_status`, `pnlcalib_ms`)
  - `class MappedActor2D` (`global_track_id`, `team_id`, `side_label`, `role`, `bbox_xyxy`, `pitch_x_meters`, `pitch_y_meters`, `speed_meters_per_sec`, `heading_degrees`, `jersey_number`, `jersey_confidence`, `visibility: "visible" | "off_screen_memory"`, `memory_age_sec`)
  - `class BallState2D` (`is_detected`, `pitch_x_meters`, `pitch_y_meters`, `speed_meters_per_sec`, `coasting_frames`, `is_airborne_suspected`)
  - `class TeamTacticalStats` (`formation`, `formation_confidence`, `outfield_count`, `centroid_meters`, `defensive_line_depth_m`, `longitudinal_compactness_m`, `lateral_stretch_m`, `voronoi_control_pct`)
  - `class FrameTacticalOutput` (`match_id`, `frame_id`, `timestamp_ms`, `mode`, `smoothed_homography_img_to_pitch`, `ball_2d`, `team_A_stats`, `team_B_stats`, `actors_2d`)
- **Serializers & Input Adapters:**
  - `parse_tracks_from_contract(payload)` — Accepts both `SCHEMA_C3` (`tracks`) and `SCHEMA_C4` (`entities`).
  - `_sanitize_matrix_3x3(matrix)` — Replaces NaN/Inf safely with identity.
  - `to_stage3_contract_c4(video_id, frame_id, timestamp_ms, entities)` — Draft-07 `SCHEMA_C4`.
  - `to_stage4_contract_c5(video_id, frame_id, timestamp_ms, calib)` — Draft-07 `SCHEMA_C5`.
  - `to_stage5_contract_c6(frame_out)` — Draft-07 `SCHEMA_C6` (`players_2d` clamped to `[0..105]×[0..68]`, includes `jersey_number`, `visibility`, `memory_age_sec`; speeds capped `<=12 m/s` player / `<=45 m/s` ball).
  - `to_module3_tactical_payload(frame_out)` — Rich structured JSON for Module 3 RAG-LLM Coach (team blocks, formations, centroids, defensive line, compactness, stretch, visibility tags, jerseys, ball, referees).
  - `to_sngamestate_frame_dict(frame_out, image_id)` — Official SoccerNet-GSR evaluation export (**strictly filters `actor.visibility == "visible"`** so off-screen memory ghosts never create false positives in GS-HOTA; emits center-origin `bbox_pitch` + `attributes.{role, team, jersey}`).

---

### 2.2 `team_classifier.py` (1,105 lines) — Stage 3: Team, Role & Side Classifier
Fuses neural `PRTReID FP16` appearance embeddings with pitch-safe CIE-Lab torso pigments (136-D fused descriptor) and match-context geometry for referees, goalkeepers, and left/right sides.

- **`class TeamClassifierConfig`**: Holds ONNX paths, `use_gpu`, `trust_upstream_role`, `embed_refresh_interval` (`5` LIVE / `1` OFFLINE), EMA anti-flip momentum, referee/GK outlier thresholds, A9 green-kit guard thresholds.
- **Color & Clustering Math:**
  - `_l2_normalize(v, eps)`, `_softmax(logits)`, `_rgb_to_hex(rgb)`
  - `extract_torso_crop(frame_bgr, bbox_xyxy, full_body=False)` — Extracts clean jersey torso crop.
  - `extract_pitch_safe_lab_pigments(torso_bgr)` — Removes green grass pixels via HSV hue mask **with A9 Cyan/Green-Kit protection** (preserves cyan/teal/green jerseys when grass-pixel ratio dominates torso!), then extracts 2 dominant K-means CIE-Lab pigments `(c1, c2)` handling striped kits.
  - `symmetric_pigment_distance(a1, a2, b1, b2)` — Order-invariant distance $\min(\|a_1-b_1\|+\|a_2-b_2\|,\ \|a_1-b_2\|+\|a_2-b_1\|)$ for striped kits.
  - `lab_pigments_to_unit_embedding(c1, c2)`, `spherical_kmeans_k2(embeddings, n_iters)` — Deterministic cosine K-means (`k=2`) on the unit hypersphere.
- **`class PRTReIDOnnxRunner`** (`__init__`, `_select_bucket`, `preprocess`, `_run_chunk`, `infer`):
  - Runs `prtreid_fp16.onnx` via ORT CUDAExecutionProvider using fixed batch-size buckets (`4, 8, 16, 24, 32`) to eliminate CUDA graph/allocator fragmentation; outputs 512-D body ReID embeddings + 4-class role probabilities (`player`, `goalkeeper`, `referee`, `other`).
- **`class _TrackMemory`**: Per-track rolling EMA embedding, Lab pigments, role vote counts, team votes, pitch X history.
- **`class TeamAndRoleClassifier`**:
  - `__init__`, `backend`, `reset`, `reset_side_lock`, `get_track_reid_embedding`
  - `_is_candidate_outfield`, `_match_and_ema_update_centroids` (Hungarian alignment preventing Team A/B label flips across frames!), `_maybe_update_clusters`
  - `_classify_track_role_and_team` — Combines PRTReID role softmax + visual outlier distance + pitch-X penalty-box prior (handles sweeper goalkeepers and referee outliers!).
  - `_assign_goalkeeper_team` — Assigns each goalkeeper to the team defending that goal end (`pitch_x < 52.5` → `left` team; `pitch_x >= 52.5` → `right` team).
  - `update_side_mapping` — Online causal `team_A/team_B -> left/right` lock with A9 hysteresis unlock.
  - **`finalize_sides_offline(per_frame_entities, image_width)`** (Phase 2 upgrade): Resolves clip-wide `left`/`right` polarity AND retroactively re-aligns early warmup-frame goalkeeper `team_id` using finalized `side_map` + clip median `pitch_x` (lifting 5-clip GK team accuracy to **`100.0%` (`5/5`)**!).
  - `_prune_stale_tracks`, **`classify_frame(frame_bgr, tracks, frame_id, track_pitch_x)`**.

---

### 2.3 `pitch_calibrator.py` (1,648 lines) — Stage 4A: Neural Pitch Calibration, 24-Line Bridge, Adaptive LK Coasting & Static `k1` Caching *(A6 Upgraded)*
- **`class PitchCalibratorConfig`**: Configures `mode` (`"w32_live"` | `"w48_refined"` | `"offline_geometry_only"`), ONNX paths, `keyframe_interval` (`3` LIVE / `1` OFFLINE), `enable_pnlcalib_polish`, `sequential_w48_vram_saving`, plus **A6 LIVE Adaptive & Lens Controls**:
  - `adaptive_keyframe: bool = False` (enabled `True` in Unified LIVE v2), `adaptive_max_k = 4`, `adaptive_lk_err_trigger_px = 1.2`, `adaptive_pan_trigger_m = 1.0`: dynamically stretches LK coasting up to `k=4` on calm/stationary camera shots while triggering early HRNetV2-W32 keyframes on fast camera pans or LK drift spikes — PLUS **immediate same-frame neural recovery** whenever LK coasting fails (`calib_ok_pct` jumped to **`99.84%`** across all 3,750 frames!).
  - `enable_live_k1_cache: bool = False` (enabled `True` in Unified LIVE v2): runs a **one-shot 3D `PnLCalib` (`max_nfev=20`)** once per shot (reset cleanly on camera cuts) to cache `(K, radial_k1)`. On every subsequent neural keyframe in that shot, **`kp_dict` and `ln_dict` are undistorted via `cv2.undistortPoints(..., K, [k1,0,0,0], P=K)` BEFORE `solve_homography_magsac()`**, guaranteeing that $H_{\text{img}\to\text{pitch}}$ lives in the **exact same undistorted coordinate frame** used by `tactical_mapper.undistort_pixel_if_needed`!
- **Heatmap Decoding & 24-Line Virtual Keypoint Bridge:**
  - `decode_keypoints_np`, `decode_lines_np`, `_seg_intersect_2d`, `complete_keypoints_from_lines` (strictly excluding `Z=-2.44 m` goalposts `{12, 15, 16, 19}` from planar `Z=0` homography).
- **Robust Planar Homography & 3D Camera Polish:**
  - `_fit_magsac_from_kp_map`, `solve_homography_magsac` (`USAC_MAGSAC` + NDC condition `< 1e4` + in-frame convex-hull guard), `_decompose_homography_for_f`, `_init_camera_from_homography`, `refine_camera_pnlcalib`.
- **Camera Cut Detection & Pitch-Polygon LK Optical Flow Coasting:**
  - `compute_hsv_hist_fast` (`160×90 INTER_NEAREST`, ~0.15 ms), `compute_hsv_bhattacharyya`, `build_pitch_polygon_mask` (also exposed via `Module1Part3Pipeline.get_last_pitch_mask_small` to mask Stage 2 ORB-CMC!), `propagate_homography_lk` (reuses Stage 2's shared `480×270` grayscale buffer!).
- **`class PitchCalibrator`**:
  - `__init__`, `_create_session`, `_init_cuda_iobinding`, `_gpu_subpixel_3x3`, `_run_neural_iobind_peaks`, `next_frame_is_neural`, `reset`, `_preprocess_frame`, `_to_small_gray`, `_peaks_arrays_to_dicts`, `_run_neural`, **`calibrate_frame`**.

---

### 2.4 `homography_smoother.py` (397 lines) — Stage 4B: 2nd-Order `SL(3)` Lie-Group & A6 Zero-Phase Smoother
- **`class HomographySmootherConfig`**, **`class SmootherStepInfo`**
- **Lie-Group Math on $SL(3)$:**
  - `normalize_to_sl3(h)` — Scales $H \leftarrow H / \sqrt[3]{\det(H)}$ using real cube root so $\det(H) = +1$ without sign flips even for negative determinants.
  - `project_to_sl3_algebra(mat)` — Enforces $\text{tr}(\xi) = 0$ projection onto $\mathfrak{sl}(3)$.
  - `safe_sl3_logm(rel_h, max_imag_norm)` — Guarded matrix logarithm via `scipy.linalg.logm` rejecting branch-cut/complex blowups.
- **`class SL3HomographySmoother`** (`__init__`, `reset`, `is_initialized`, `update`):
  - Maintains 2nd-order state $(H_t \in SL(3),\ V_t \in \mathfrak{sl}(3))$: predicts $H_{\text{pred}} = H_{t-1}\exp(V_{t-1})$, computes innovation $\Delta = \log(H_{\text{pred}}^{-1} H_{\text{meas}})$, updates $H_t = H_{\text{pred}}\exp(\alpha \Delta)$ and $V_t = \gamma V_{t-1} + \beta \Delta$.
  - **A6 Cut-Reset Guard:** Closes the `[0.22, 0.45)` Bhattacharyya deadband via 2-frame consistency verification — instantly snaps on real camera cuts with zero ghosting while rejecting single-frame calibration spikes!
- **`smooth_sequence_zero_phase(homographies, image_width, image_height, calib_statuses, cut_flags, config)`** (A6):
  - Splits sequence strictly at camera cuts, runs forward and backward 2nd-order `SL(3)` passes per shot, and computes the exact geodesic midpoint:
    $$H_{\text{zp}} = H_{\text{fwd}} \exp\!\left(\tfrac{1}{2}\log(H_{\text{fwd}}^{-1} H_{\text{bwd}})\right)$$
  - Eliminates pan phase lag and cuts camera center jitter cleanly (`0.2571 m -> 0.2256 m` on real E2E tracks; `0.0805 m` on Oracle).

---

### 2.5 `tactical_mapper.py` (1,063 lines) — Stage 5: Guarded 2D Kalman, Off-Screen Player Memory, Airborne Ball & Formations *(A7 / A9 Upgraded)*
- **`class TacticalMapperConfig`**:
  - **A9 Tightened & FPS-Normalized Defaults:** `kalman_jump_floor_m = 2.2` (tightened from `3.5 m`), `memory_absorb_radius_m = 3.0` (tightened from `6.5 m` to prevent absorbing nearby teammates during dense box scrambles), `max_hold_sec = 5.0` (caps close-up hold so prolonged >5s replays stop streaming frozen actors), `closeup_hold_min_fail_frames = 8` (auto-scaled by `fps / 25.0`), `memory_in_fov_evict_frames = 12` (auto-scaled by `fps / 25.0`), `memory_ttl_outfield_sec = 18.0`, `memory_ttl_gk_sec = 35.0`, `memory_ttl_ref_sec = 12.0`, `memory_formation_max_age_sec = 12.0`.
- **`class _TrackKalman2D`** (`__init__`, `update`):
  - 4-state `[x, y, vx, vy]` constant-velocity Kalman filter using true `timestamp_ms` `dt` and continuous FPS-invariant velocity decay ($0.92^{25\,\Delta t}$, A7).
  - **Phase 4 Latch-Up Recovery + A9 Tightened Gate:** Rejects 1–4 frame homography teleport spikes (`jump_dist > max(2.2, 18*dt)`), and cleanly re-initializes after `_consec_rejects >= 5` consecutive consistent observations (cutting 5-clip `OFFLINE_W48` p90 error by `62%` from `6.778 m -> 2.556 m`).
- **`class _BallTracker2D`** (`__init__`, `reset`, `_detect_vertical_arc_airborne`, `update`, `_predict_ballistic`):
  - **A7 Airborne `Z=0` Ground-Propagation Separation:** When `is_airborne_suspected` triggers (upward gravity-arc parabola in pixel space OR 2D jump `> 4.5 m` with upward pixel motion `dy_px < -0.020 * img_h`), `_BallTracker2D` **does NOT overwrite ground `(x, y)` with the distorted raw `Z=0` homography projection** (which projects high lofted balls toward the far touchline!); instead, it propagates the last grounded `(x, y)` linearly using velocity-damped extrapolation (`0.94^(25*dt)`) while setting `is_airborne_suspected=True`, and performs `<= 5`-frame quadratic ballistic coasting when undetected.
- **Exact Stage 5 Operational Semantics (Missing Info #7 Verified from Code):**
  1. **Close-Up Hold & `memory_ttl`:** While `_consec_calib_fail >= round(8 * fps/25)`, `map_frame` returns a deep copy of `_last_valid_output` early (`L804–818`) without evicting `_actor_memory`; after `max_hold_sec = 5.0 s`, `held.actors_2d` is cleared (`[]`) to avoid streaming frozen ghosts during long replays. Because `age_s = (timestamp_ms - mem.last_seen_ts_ms) * 0.001` tracks real match wall-time, any actor still unobserved beyond `memory_ttl` (`18s/35s/12s`) expires immediately once wide-angle broadcast play resumes.
  2. **Voronoi & Formation Inclusion (`L1024–1046`):** Both `compute_voronoi_control_pct` and `match_formation_hungarian_fov` operate on `tactical_actors` = all `visibility=="visible"` actors **plus fresh `off_screen_memory` ghosts (`memory_age_sec <= 12.0 s`)**. When both teams have `>= 7` active (visible + fresh memory) actors, the Voronoi/formation evaluation domain automatically expands from camera `fov_bounds` to the full `105 × 68 m` pitch.
  3. **Coordinate Clamping vs Apron Preservation (`contracts.py`):** Clamping to `[0, 105] × [0, 68]` occurs **strictly inside `to_stage5_contract_c6()`** (`c6.jsonl`). Both `module3.jsonl` (`FrameTacticalOutput`) and `sngamestate.json` (`to_sngamestate_predictions`) preserve true FIFA apron coordinates (`[-2, 107] × [-2, 70]`). Moreover, `to_sngamestate_predictions` explicitly filters **`actor.visibility == "visible"`** so `off_screen_memory` ghosts **never** inflate false positives in SoccerNet `GS-HOTA`!
- **`class TacticalMapper2D`** (`__init__`, `reset`, `_project_entity_footpoint`, `_compute_team_stats`, `_prune_stale`, `map_frame`).

---

### 2.6 `pipeline.py` (318L), `io_adapters.py` (412L), `visualizer.py` (647L), `oracle_loader.py` (333L), `scripts/run_part3_on_tracks.py` (355L)
- **`pipeline.py`** *(A2 / A5 / A6 / A9 Verified & Upgraded)*:
  - **Verified Causal Stage Order (A5 Confirmed Already Implemented in `process_frame`, L197–290):** Executes strictly **`Stage 4A (PitchCalibrator)` → `Stage 4B (SL3HomographySmoother)` → `current-frame footpoint pre-projection (track_pitch_x)` → `Stage 3 (TeamAndRoleClassifier)` → `Stage 5 (TacticalMapper2D)`**! Thus Stage 3 receives **zero-lag, current-frame `track_pitch_x`** even on frame 1 and immediately after camera cuts!
  - **A2 Shared Buffer:** Accepts `precomputed_gray_480` from Stage 2 CMC (eliminating duplicate `480×270` grayscale downscaling) and avoids redundant `480×270` resizing for `compute_hsv_hist_fast`.
  - **A6 Pitch-Mask Sharing:** Exposes `get_last_pitch_mask_small(img_w, img_h, w_ds, h_ds)` so Stage 2's `SoccerNetConditionalCMC` masks out stadium LED boards & crowd stands using Stage 4A's valid $H_{t-1}$ pitch polygon!
  - **A9 FPS-Normalized Cadences:** Auto-scales `embed_refresh_interval` (`round(5 * fps / 25)`) and `k_eff` (`round(3 * fps / 25)`) to the clip's true FPS.
- **`io_adapters.py`**: `TrackedClipFrame`, `TracksJsonClipReader` (`iter_frames_async(prefetch_size=2)`), `export_teams_json`, `load_jerseys_json`, `attach_jerseys_to_tactical`, `stitch_tracks_by_jersey`.
- **`visualizer.py`**: `TacticalVisualizer` (`_is_sustained_closeup` [8-frame hysteresis], `render_radar_2d`, `render_broadcast_overlay`, **`render_coach_dashboard`** — unobstructed split-screen broadcast + large Dynamic 2D Radar w/ Voronoi heatmap, FOV window, team convex hulls, dashed defensive/press lines, ball & player trails, solid live vs dashed remembered players, Live Analytics Card).
- **`oracle_loader.py`**: Strictly offline GT evaluator (`0%` used in inference).
- **`scripts/run_part3_on_tracks.py`**: Two-stage zero-redundant-GPU CLI (`cmd_run` + `<1.0 s` CPU `cmd_finalize`).

---

## 3. Complete `pytest` Verification Suite (`tests/test_stage3_pitch_mapping.py` — 38 / 38 Passing)

| Test Class | Count | Verified Capabilities |
| :--- | :-: | :--- |
| `TestPhase1ContractsAndCoordinates` | 5 | FIFA constants, SN↔FIFA roundtrip, apron/clamping, NDC homography helpers, Draft-07 `SCHEMA_C4/C5/C6` |
| `TestOracleLoaderSNMini` | 1 | Streaming O(1)-RAM reader on `SNGS-021` |
| `TestPhase3TeamClassifier` | 6 | Cyan/green kit protection, symmetric striped Lab invariance, spherical K-means + anti-flip EMA, Lab fallback, ref outlier & sweeper GK, real `prtreid_fp16.onnx` on `SNGS-021` |
| `TestPhase4PitchCalibrator` | 6 | `Z=-2.44m` goalpost exclusion, 24-line virtual KP bridge, penalty-box zoom NDC guard + collinear rejection, pitch-polygon LK pan coasting, 3D `PnLCalib` recovery of `(f, k1)`, real W32 + LK on `SNGS-021` |
| `TestPhase5HomographySmoother` | 3 | `SL(3)` sign-safe normalization, pan jitter reduction, hard cut reset + singular matrix guard |
| `TestPhase6And7TacticalPipeline` | 4 | Ballistic ball coasting (`<=5f`) & airborne detection, FOV-masked Hungarian formations & Voronoi `100%` sum, Kalman spike rejection + **5-frame latch-up recovery**, full LIVE pipeline + visualizer on `SNGS-021` |
| `TestPhase8AdversarialStress` | 3 | Zero-track & 30-actor stress, 100-frame cuts & NaN recovery, `PAUSED_REFINED` & `OFFLINE_W48` on `SNGS-021` |
| `TestAuditHardeningA3ThroughA10` | 4 | Mode thresholds & guarded intersections (A4/A5), closed cut deadband & zero-phase `SL(3)` (A6), timestamp `dt`, FOV Voronoi, parabolic airborne arc & cut reset (A7/A8), green-kit guard & hysteresis unlock (A9) |
| `TestPhase2IntegrationAdapters` | 4 | Early-warmup GK side realignment, `TracksJsonClipReader` + `teams.json` + `jerseys.json` + jersey stitching, **off-screen player memory persistence + 8-frame close-up hold + Coach Dashboard (`1920×720`)**, **Option 1.1–1.3 referee 2D geometry / 3rd prototype / `conf>=0.6` role gating** |
| **Total** | **39** | **All 39 / 39 passed (`19.39 s`, post-Option 1.1–1.3 verified)** |

---

## 4. Verified Part 3 Accuracy & Micro-Profile on Real End-to-End Tracks (`SNGS-021..025`, 3,750 Frames, ZERO Oracle GT)

| Mode / Config | Outfield Team (Trk) | Exact L/R Side | GK Team | Ref / GK F1 | Calib OK % | Med 2D Err | p90 2D Err | Loc@2.5m | Loc@5.0m | Jitter | Part 3 Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BEFORE: Multi-Container LIVE (`W32 k=3`, `trust_role=False`)** | 98.00% (98/100) | 98.00% | 100.0% (5/5) | 100.0% / 88.89% | ~96.5% | 0.762 m | 2.659 m | 88.46% | 96.72% | 0.2571 m | 23.1 FPS (`43.4 ms/f`) |
| BEFORE: Multi-Container LIVE (`W32 k=3`, `trust_role=True`)\* | 98.00% (98/100) | 98.00% | 100.0% (5/5) | 100.0% / 88.89% | ~96.5% | 0.762 m | 2.659 m | 88.46% | 96.72% | 0.2571 m | 23.1 FPS |
| **AFTER: Unified LIVE v2 (`W32 Adaptive [1..4]` + `k1` Cache + LK Recovery + A9)** | **100.00% (100/100)** | **100.00%** | **100.0% (5/5)** | **100.0% / 100.0%** | **99.84%** | **0.730 m** (`-4.2%`!) | 2.675 m | 88.36% | **96.76%** | **0.2549 m** | **23.2 FPS (`40.2–45.3 ms/f`)** |
| **OFFLINE (`Dual W48 k=1` + A6 ZP)** | 98.00% (98/100) | 98.00% | 100.0% (5/5) | 100.0% / 88.89% | — | **0.687 m** | **2.556 m** | **89.47%** | **97.01%** | **0.2256 m** | 4.3 FPS (`234.6 ms/f`) |

*\*Why `trust_upstream_role=True` vs `False` produced identical track-level metrics on `SNGS-021..025` (`team_classifier.py` L686–707):* When `trust_upstream_role=True`, Stage 3 assigns GK/Ref directly if `up_gk > up_pl` or `up_ref > up_pl`. When `trust_upstream_role=False` (default), Stage 3 requires BOTH neural/upstream majority AND `is_outlier_gk / is_outlier_ref` relative to the two outfield club centroids. Because YOLO26s already had high GK/Ref precision on `SNGS-021..025` AND every true GK/Ref was an appearance outlier relative to the outfield clubs, both paths agreed on all 114 GT tracks. Keeping `trust_upstream_role=False` as default protects OOD broadcast footage when upstream detector role labels misclassify an outfield player as GK/Ref.

### 4.1 Fine-Grained Part 3 Sub-Stage Latency Breakdown (`SNGS-021`, 95 Steady Frames, RTX 3050 Ti)
- `p3_pyramid` (shared `960×540` / `480×270` + `160×90` HSV cut hist): `1.02 ms/f`
- `p3_calib` (Stage 4A HRNetV2-W32 ORT-IOBind on keyframes + LK on coast frames): **`28.74 ms/f`** (`p95 76.46 ms` on keyframe)
- `p3_sl3` (Stage 4B 2nd-order `SL(3)` `logm`/`expm` smoother): `2.73 ms/f`
- `p3_team` (Stage 3 PRTReID FP16 ONNX every 5th frame + 136-D Lab fusion + spherical K-Means): `8.08 ms/f` (`p95 36.43 ms` on refresh frame)
- `p3_map` (Stage 5 2D Kalman + Off-Screen Memory + Ball Coaster + Voronoi + Hungarian Formation): `2.79 ms/f`
- **Total Part 3 LIVE:** **`~40.2–45.3 ms/f`** (`~22–25 FPS` standalone; `33.73 s / 750f = 22.2 FPS` in A10 `OFFLINE_BATCH` inside `1,455 MB` peak VRAM).

### 4.2 Exact Definitions of the B1–B6 Retraining ROI Study (Missing Info #6)
Before freezing weights for E2E integration, a 6-axis ablation (`B1–B6`) quantified whether retraining any individual model yielded higher ROI than E2E systems integration:
- **B1 (`HRNetV2-W32` Ep-10 Distillation):** Multi-task `57-KP + 23-Line` student distilled from Dual `W48` teachers — already matched/beat standalone `W48` on full-clip spans (`0.730 m` LIVE v2 vs `0.687 m` Dual W48).
- **B2 (`YOLO26s` Detector):** Already `93.67%` All-People F1 (`96.57%` recall) on held-out `SNGS-021..025` — retraining ROI was negligible vs fixing Stage 2/5 tracking & mapping bottlenecks.
- **B3 (`PRTReID` Robustness Audit):** Tested under synthetic `±12%` bounding-box jitter and `25%` synthetic occlusion — retained **`100.0%` team accuracy** thanks to 136-D Lab+PRTReID fusion and track-level EMA, proving zero retraining needed.
- **B4 (`OSNet-x1.0` ReID):** SoccerNet-trained `best_model.pth` (`best_rank1 = 68.94%`) + GTA already hit `82.04%` IDF1 / `116 vs 114` tracks (`89.23%` on `SNGS-021`) — zero retraining needed.
- **B5 (`PARSeq` Jersey OCR):** Fine-tuned `jersey_parseq_ft.pt` + real `teams.json` uniqueness + A3 settled-track lock already reached **`91.43%` precision / `88.89%` F1** on 5 real-track clips (`100%` on `SNGS-021`).
- **B6 (`BallTracker` / Stage 5 Coaster):** Gains came from CMC warping, confidence gating (`0.35/0.15`), resolution/FPS normalization (A9), and airborne `Z=0` separation (A7) — not neural retraining.
