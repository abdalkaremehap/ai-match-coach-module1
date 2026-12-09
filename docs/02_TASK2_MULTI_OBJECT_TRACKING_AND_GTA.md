# Task 2 Technical Reference — Multi-Object Tracking, ReID, CMC, GTA & Ball Tracking

> **Owner:** Teammate B (originally delivered as `gp-tracking.tar.part00..04`, 8.92 GB archive containing `~5.3 GB` of training/dataset bloat)  
> **Slim Production Deliverable:** `D:\docker projects\ai_match_module1_e2e\tracker_service\` → **`gp-tracking-slim:latest`** (stream-extracted **only the 12 clean runtime files = `25.47 MB`** without ever `docker load`-ing the 8.92 GB archive; **zero `torchreid` dependency**, **zero retraining**)  
> **Pipeline Role:** **Stage 2** — Online multi-object tracking (`OSNet-x1.0 FP16 + Deep-EIoU + ORB-CMC`), Offline Global Tracklet Association (`GTA`), and CMC-warped Kalman Ball Tracking.

---

## 1. Runtime Environment & Model Artifacts

| Component | Exact Path / Version | Notes |
| :--- | :--- | :--- |
| Base Container | `pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime` | Python 3.11 |
| Slim Dependencies (`tracker_service/requirements.txt`) | `numpy<2.0` (`1.26.4`), `Cython>=3.0.0`, `cython_bbox==0.1.5`, `lap==0.5.14`, `scipy`, `scikit-learn`, `opencv-python-headless`, `loguru`, `tqdm` | Eliminated `torchreid` + ~5.3 GB training bloat |
| **Best ReID Checkpoint** | `checkpoints/osnet_soccernet/best_model.pth` | **OSNet-x1.0**, `epoch=15`, **`best_rank1 = 68.94%`**, key `model_state_dict`, **0 missing backbone keys** |
| **A2 Exported FP16 ONNX** | `checkpoints/osnet_soccernet/osnet_x1_0_fp16.onnx` (`4.21 MB`) | **ORT-GPU FP16 Zero-Copy IOBinding** + GPU `roi_align` + bucketed batching `(4, 8, 16, 24, 32, 64)` |
| FP16 Parity & Speedup | Isolated `batch=24` (`SNGS-021` crops) | PyTorch FP32 `45.30 ms` → PyTorch FP16 `24.02 ms` (`1.000000` cos) → **ORT-GPU FP16 IOBind `18.81 ms` (`1.28×` vs PT-FP16, `2.41×` vs FP32, `0.999995` cos parity!)** |

---

## 2. The 10 Integration Bugs Found & Fixed (Zero Retraining Required)

During Phase 0 forensic audit of Teammate B's original `Tracking.py`, **10 production blockers** were identified — **none required retraining**, and all 10 were patched cleanly in `tracker_service/`:

| # | Bug in Original Code | Fix Applied | Verified Impact |
| :-: | :--- | :--- | :--- |
| 1 | No `detections.json` intake (`Tracking.py` only loaded Oracle GT `.txt` + precomputed `.npy` embeddings) | Built streaming `run_tracker.py` consuming `INTERFACES.md` `detections.json` + in-process `OSNetEmbedder` | 100% Oracle-free real-detector intake |
| 2 | `Deep_EIoU.py` threshold bug: `> 0.6` excluded exact `0.6` boundary detections | Changed to inclusive `>= track_high_thresh` (`0.6`) | Clean high/low split matching ByteTrack/Deep-EIoU spec |
| 3 | Class/role (`player`/`goalkeeper`/`referee`) lost on `STrack`, requiring fragile post-hoc IoU re-matching | Stored `cls_id` directly on `STrack` and `roles` directly on `GTA.Tracklet` | Exact role preservation through online + GTA |
| 4 | Ball track ID defaulted to `1` → collided with Player Track `1` on **`394 / 750`** frames! | Reserved **`BALL_TRACK_ID = 999999`** strictly for ball | **`0 / 750` collisions** across all clips |
| 5 | `BallTracker` had no confidence gating → accepted `0.10–0.20` false-positive ball sparks (`305 / 899` dets `< 0.35`) | Added `init_conf=0.35` (track birth) and `match_conf=0.15` (association) + real `conf`/`state` export | Clean ball tracking (`77.82%` frame recall, `90.76%` P on `SNGS-021`) |
| 6 | `BallTracker` ignored camera pans (`cmc_matrix` unused) | Exposed `tracker.last_cmc_matrix` from `Deep_EIoU` and warped ball Kalman state via affine CMC | Ball survives fast broadcast pans without losing lock |
| 7 | Linear ball interpolation fabricated fake ball boxes during occlusions (harming Stage 5 ballistic coasting) | Default `--ball-interp off`, exporting exact `state: "detected"` so Part 3's ballistic coaster owns gap handling | Clean separation of Stage 2 detection vs Stage 5 coasting |
| 8 | Hardcoded Windows paths (`C:\...`) and `pandas` dependency in `balltrack/Kalman_filter.py` & `GTA/` | Removed `pandas`, replaced hardcoded paths with portable env/CLI args | 100% Linux Docker portable |
| 9 | Empty-clip / zero-tracklet crash in `GTA/refine_tracklets.py` & `GTA/linking.py` | Added empty-dict guards (`if not tracklets: return {}`) | Safe on camera cuts / empty chunks |
| 10 | Full-clip GTA RAM explosion on 45-min matches + `best_model.pth` checkpoint key (`model_state_dict`) | Added chunked GTA (`--chunk-frames 750`, bounding RAM to O(1) per 30s chunk) + `model_state_dict` loader | Runs seamlessly on 1-min / 45-min matches within 4.2 GB WSL2 RAM |

---

## 3. Complete File, Class, and Function Reference (`tracker_service/`)

### 3.1 `run_tracker.py` (714 lines) — Production Stage 2 Wrapper (Upgraded with A1, A2, A8)
- **Constants:** `BALL_TRACK_ID = 999999`, `ID_CAPS_BY_ROLE = {0: 24, 1: 2, 2: 3}`, ImageNet `_MEAN`, `_STD`.
- **`iter_source_frames(source: str) -> Iterator[tuple[int, np.ndarray]]`** — Streaming O(1)-RAM 1-based frame generator for `.mp4` or `img1/`.
- **`class OSNetEmbedder`** *(A2 Upgraded)*
  - `BUCKETS = (4, 8, 16, 24, 32, 64)`
  - `__init__(ckpt_path, device=None, batch_size=64, use_fp16=True, onnx_path=None)`: Auto-loads `osnet_x1_0_fp16.onnx` via ORT `CUDAExecutionProvider` + Zero-Copy `io_binding` when CUDA is available (falling back cleanly to PyTorch FP16 `osnet_x1_0` with 0 missing backbone keys).
  - `_crop_gpu_tensor(frame_bgr, boxes_xyxy, frame_gpu_rgb_01=None)`: Accepts an already-uploaded GPU RGB `[0,1]` frame tensor and performs **`torchvision.ops.roi_align(..., output_size=(256, 128), aligned=True)`** + ImageNet normalization directly on GPU (eliminating CPU `cv2.resize` and per-crop H2D transfers!).
  - `extract(frame_bgr, boxes_xyxy, frame_gpu_rgb_01=None) -> np.ndarray`: Pads batch to fixed bucket `BUCKETS`, calls explicit `torch.cuda.current_stream().synchronize()` before `run_with_iobinding()` and `io_bind.synchronize_outputs()` after (preventing PyTorch↔ORT cross-stream races), applies `torch.nan_to_num` + L2 normalization (`eps=1e-6`), and returns `(N, 512)` float32 embeddings.
- **`extract_embeddings_high_conf_only(embedder, frame_bgr, dets_arr, min_conf=0.6, frame_gpu_rgb_01=None)`** *(A1)*:
  - Strictly gates OSNet GPU inference to non-ball (`cls in (0, 1, 2)`) detections with **`conf >= 0.6`**, filling `[0.1, 0.6)` rows with index-aligned zero vectors (never consumed by Pass 2).
- **`_refine_chunk_gta(...)`** — Executes GTA `split_tracklets` → `link(thres=0.7)` → optional `link(thres=0.45, caps=ID_CAPS_BY_ROLE)`.
- **`_stitch_chunk_boundaries(prev_boundary, cur_tracklets, max_gap_frames=30, min_cosine=0.75, max_px_dist=250.0)`** *(A8)*:
  - Performs Hungarian role-consistent ReID + spatial continuity stitching across consecutive 750-frame GTA chunks, preventing artificial track-ID resets at every 30-second chunk boundary on 45-minute matches!
- **`render_preview_video(...)`**, **`run_tracking_pipeline(args) -> dict`**, **`build_argparser()`**.

### 3.2 `REID/OSnet_code.py` (528 lines) — Self-Contained OSNet-x1.0 Backbone
Omni-Scale Feature Learning network (`Zhou et al., ICCV 2019`) extracted cleanly with zero `torchreid` dependency:
- **`class ConvLayer(__init__, forward)`** — Conv2d + BatchNorm2d + ReLU.
- **`class Conv1x1(__init__, forward)`**, **`class Conv1x1Linear(__init__, forward)`** — Pointwise channel projection layers.
- **`class Conv3x3(__init__, forward)`**, **`class LightConv3x3(__init__, forward)`** — Depthwise-separable lightweight convolutions.
- **`class ChannelGate(__init__, forward)`** — Unified aggregation gate (global avg pool → FC → ReLU → FC → Sigmoid) dynamically weighting multi-scale streams.
- **`class OSBlock(__init__, forward)`** — Multi-branch Omni-Scale residual bottleneck (1, 2, 3, 4 stacked `LightConv3x3` receptive-field streams fused via `ChannelGate`).
- **`class OSNet(__init__, _make_layer, _construct_fc_layer, _init_params, featuremaps, forward)`** — Full 5-stage OSNet producing 512-D L2-normalizable person ReID descriptors.
- **`osnet_x1_0(num_classes=1000, pretrained=True, loss='softmax')`**, **`init_pretrained_weights(model, key)`**.

### 3.3 `tracker/Deep_EIoU.py` (463 lines), `matching.py` (146L), `basetrack.py` (60L), `optmizations/cmc.py` (115L)
- **`tracker/basetrack.py`**:
  - `class TrackState` (`New=0`, `Tracked=1`, `Lost=2`, `Removed=3`).
  - `class BaseTrack` (`end_frame`, `next_id`, `activate`, `predict`, `update`, `mark_lost`, `mark_long_lost`, `mark_removed`, `clear_count`).
- **`tracker/Deep_EIoU.py`** *(Upgraded with A1, A2, A6, A8)*:
  - **`class STrack(BaseTrack)`**: Holds `tlwh`, `score`, `cls_id`, `smooth_feat` (EMA `alpha=0.9`), `curr_feat`, `features` deque. **`update_features(feat)`** now strictly guards `if feat is None or not np.all(np.isfinite(feat)) or norm <= 1e-8: return` so zero/NaN vectors can never corrupt galleries or cause `DBSCAN` cosine `NaN`s.
  - **`class Deep_EIoU`**:
    - `update(output_results, embedding, img_bgr=None, cls_ids=None, gray_small=None, pitch_mask_small=None)`:
      1. Computes ORB-based affine `M` (`self.last_cmc_matrix`) reusing Stage 2/4A's shared `480×270` grayscale buffer (`A2`) and Stage 4A's prior pitch-polygon mask (`A6`), warping all tracked/lost boxes via `apply_affine_tlwh`.
      2. Splits detections into high-conf (`>= 0.6`) and low-conf (`[0.1, 0.6)`).
      3. **Pass 1 (High-conf):** Joint **Expanded IoU (`e=0.7`) + Cosine ReID Appearance** Hungarian matching (`proximity_thresh=0.5`, `appearance_thresh=0.25`).
      4. **Pass 2 (Low-conf, A1 Hardened):** Initializes `detections_second` strictly with **`feat=None`** and matches purely by EIoU (`expand=0.5`), guaranteeing `[0.1, 0.6)` occluded detections and A1 zero-vectors NEVER pollute `track.smooth_feat` or `track.features`.
      5. **Pass 3 (Unconfirmed):** Matches newborn tracks (`thresh=0.7`), spawns new tracks for unmatched dets `>= 0.7`, prunes tracks lost `> track_buffer` (`60` frames = 2.4s), and exposes **`self.last_removed_stracks`** for LIVE A8 retired-track re-linking (`_RetiredTrackGallery`).
- **`tracker/matching.py`**:
  - `linear_assignment(cost_matrix, thresh)` (exact Jonker-Volgenant via `lap.lapjv`), `ious(atlbrs, btlbrs)` (Cython `bbox_overlaps`), `expand(tlbr, e)`, `eious(atlbrs, btlbrs, e)`, `iou_distance`, `eiou_distance`, `embedding_distance(tracks, detections, metric='cosine')`.
- **`optmizations/cmc.py`** *(Upgraded with A2 & A6)*:
  - **`class SoccerNetConditionalCMC`** (`__init__`, `_build_bg_mask`, `_is_reliable`, `update`, `_fallback`): Accepts precomputed `gray_small` (`480×270`), builds the downscaled background mask directly at `(h//ds, w//ds)` (avoiding full-HD `1920×1080` mask allocation + resize!), intersects Stage 4A's `pitch_mask_small` to exclude LED ad-boards and crowd stands, and automatically falls back to player-masked full-frame ORB if fewer than `40` pitch-only keypoints are detected.

### 3.4 `GTA/` — Global Tracklet Association (`Tracklet.py` 34L, `refine_tracklets.py` 376L, `linking.py` 146L)
- **`GTA/Tracklet.py`** — **`class Tracklet`** (`__init__`, `append_det`, `append_feat`, `extract`): Stores `track_id`, `times`, `scores`, `bboxes` (tlwh), `features` (512-D list), and `roles`.
- **`GTA/refine_tracklets.py`**:
  - `split_tracklets(tmp_trklets, eps, max_k, min_samples, len_thres)` + `detect_id_switch(embs, eps, min_samples, max_clusters)`: Runs **DBSCAN** over each tracklet's 512-D OSNet embeddings to detect and split contaminated ID-switch tracklets before linking.
  - `get_spatial_constraints`, `find_consecutive_segments`, `query_subtracks`, `get_distance_matrix`, `get_distance`, `check_spatial_constraints`, `merge_tracklets`, `save_results`, `main`.
- **`GTA/linking.py`**:
  - `build_box_info`, `tracklet_role`, `_merged_tc`, `_spatial_ok`, `link(tracklets, info, thres=0.7, ...)`.

### 3.5 `balltrack/Kalman_filter.py` (388 lines) — Resolution- & FPS-Normalized CMC-Warped Ball Tracker *(A7 / A9)*
- **`class BallTracker`**:
  - `__init__(gate=80, grow=15, max_miss=10, max_speed=150, init_conf=0.35, match_conf=0.15, img_w=1920, fps=25.0)`: Automatically scales pixel kinematics by `scale_px = img_w / 1920.0` and temporal horizon by `fps_scale = 25.0 / fps` (`gate_eff`, `grow_eff`, `max_speed_eff`, `max_miss_eff = round(max_miss * fps / 25.0)`), ensuring identical physical behavior across 720p/1080p/4K and 25/30/50/60 FPS broadcasts!
  - `step(cands, cmc_matrix=None)`: Warps prior `(cx, cy)` by ORB-CMC affine `M`, predicts next position, associates nearest ball candidate `>= match_conf` within gate (or spawns new track only if `conf >= init_conf=0.35`), enforces `max_speed_eff`, returns `(cx, cy, w, h, real_conf, state, miss_count)`.
- **`interpolate_ball_outputs(out, max_gap)`**: Disabled in production (`--ball-interp off`).
- Offline synthetic benchmark helpers: `load_ball_gt`, `oracle`, `corrupt`, `run_tracker`, `write_gt`, `write_tracker_interp`, `run_trackeval`, `summarise`, `per_sequence`, `main`.

*(Original reference scripts retained unmodified for provenance: `Tracking.py` (494L), `REID/osnet_extractor.py` (234L).)*

---

## 4. Verified Empirical Benchmarks & Ablations (5 Held-Out Clips: `SNGS-021..025`, 3,750 Frames)

Evaluated with exact Hungarian CLEAR MOT + global optimal ID assignment (`evaluate_module1_e2e.py`) on **100% real YOLO26s detections**:

### 4.1 Tracking Ablation & A1–A10 BEFORE vs AFTER Table (3,750 Real-Detector Frames, `SNGS-021..025`)

| Configuration | **MOTA** | **IDF1** | **IDSW** | Frag | Pred Tracks (vs 114 GT) | Ball Frame Rec / F1 | Collisions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BEFORE:** Online (`Deep-EIoU + CMC`, no GTA) | 86.71% | 70.99% | 249 | 462 | 190 (vs 114) | 77.82% / — | 0 |
| **AFTER: Unified LIVE v2 (A1 + A2 ORT-OSNet + A6 Pitch-CMC + A8 Retired Gallery)** | 86.63% | **71.70%** (`+0.71%`; `SNGS-021`: `68.92%→76.11%`) | 279 | 476 | **176** (`-14`, `82` relinks) | **77.85% / 85.40%** (`94.63%` P) | **0** |
| **BEFORE:** Offline GTA (`Deep-EIoU + CMC + GTA`, `id_cap=off`) | **86.79%** | **82.04%** (`+11.05%`) | **200** (`-49`) | 513 | **116 (vs 114)** | 77.82% | **0** |
| Offline GTA + `id_cap=on` (`{24, 2, 3}`) | 86.79% | 82.04% | 200 | 513 | 116 (vs 114) | 77.82% | 0 |
| Offline GTA + Jersey Stitching | 86.79% | 82.04% | 200 | 513 | 116 (vs 114) | 77.82% | 0 |
| **AFTER: A10 `OFFLINE_BATCH` GTA (`SNGS-021` / `SNGS-023`)** | **89.66% / —** | **89.23% / 85.38%** (`+0.04% / +0.58%` vs baseline GTA!) | **28 / —** | — | **24 (vs 23) / 24 (vs 23)** | **68.13% / —** | **0** |

- **Per-Clip Offline GTA Breakdown (Baseline 5-clip):**
  - `SNGS-021`: `89.66%` MOTA | **`89.19%` IDF1** (`89.23%` in A10 `OFFLINE_BATCH`!) | `45 -> 24` tracks
  - `SNGS-022`: `80.42%` MOTA | **`83.90%` IDF1** | `42 -> 22` tracks
  - `SNGS-023`: **`93.38%` MOTA** | **`84.80%` IDF1** (**`85.38%`** in A10 `OFFLINE_BATCH`!) | `31 -> 23` tracks
  - `SNGS-024`: `79.71%` MOTA | `71.97%` IDF1 | `42 -> 21` tracks
  - `SNGS-025`: `85.88%` MOTA | `76.87%` IDF1 | `49 -> 26` tracks
- **Ball Tracking Lift:** BallTracker + CMC raised frame recall from raw YOLO26s `75.88%` → **`77.85%`** (`94.63%` precision, **`85.40%` F1**) with **`0`** player-ball ID collisions across all 3,750 SN-GSR frames and all 15,000 OOD frames!
- **5-League OOD Stress Test (7,500 frames):** Chunked GTA compacted fragmented online tracks by **`-45%`** (`415 -> 227` tracks across ten 30s chunks).

### 4.2 Fine-Grained Stage 2 Micro-Profile & Hardware Footprint (RTX 3050 Ti 4 GB VRAM)

**Baseline Stage 2 Sub-Stage Breakdown (`SNGS-021`, 95 steady frames, pre-A1/A2):**
- CPU crop/resize (`128×256`): `1.64 ms/f`
- OSNet-x1.0 GPU forward (PyTorch FP16, unfiltered `[0.1, 1.0]`): **`37.55 ms/f`** (`p95 63.41 ms`)
- ORB-CMC + Deep-EIoU association: `17.12 ms/f`
- BallTracker Kalman step: `0.14 ms/f`

| Mode | Peak VRAM (Alloc / Reserved / `nvidia-smi`) | Speed |
| :--- | ---: | :--- |
| Standalone `gp-tracking-slim:latest` (Offline GTA, 750f) | `191.1–232.4 MB` / `420–724 MB` | `45.6–65.9 s` (`~13.5–16.5 FPS`) |
| **BEFORE:** Unified LIVE v1 (PyTorch OSNet + CPU resize + unfiltered) | Shared inside `411.7 / 668.0 MB` PyTorch peak | `51.56 ms/f` on `SNGS-021` |
| **AFTER:** Unified LIVE v2 (`A1` `conf>=0.6` + `A2` ORT-FP16 + GPU `roi_align` + `A6` Pitch-CMC) | Shared inside **`263.1 / 386.0 MB`** PyTorch peak (**`-36%` alloc / `-42%` res!**) | **`47.79 ms/f`** on `SNGS-021` (`47.79–67.03 ms/f` across 5 clips) |
| **AFTER: A10 `OFFLINE_BATCH` (ORT-FP16 + Full GTA, 750f)** | **`611.0 MB`** `nvidia-smi` peak | **`38.92 s` (`SNGS-021`, `19.3 FPS` incl. GTA!) / `48.30 s` (`SNGS-023`)** |
