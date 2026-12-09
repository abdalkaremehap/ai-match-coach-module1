# End-to-End Module 1 Integration Architecture, Merge Guide & Complete Benchmarks (Phases 0–5)

> **Workspace:** `D:\docker projects\ai_match_module1_e2e\`  
> **System Scope:** Full integration of **Teammate A** (YOLO26s + PARSeq), **Teammate B** (OSNet-x1.0 + Deep-EIoU + ORB-CMC + GTA + BallTracker), and **Part 3** (PRTReID + HRNetV2-W32/W48 + SL(3) + Dynamic 2D Tactical Mapper & Coach Dashboard) into **two production deployment modes** running cleanly on a single **4 GB RTX 3050 Ti Laptop GPU** (`WSL2 4.2 GB RAM` cap) with **ZERO Oracle GT**.

---

## 1. How We Merged All 3 Teammates' Work (System Architecture)

### 1.1 Solving the Circular Dependency Between Part 3 and PARSeq (Zero Redundant GPU Work)
A naive merge hits a circular dependency:
- **PARSeq** (Teammate A) needs **`teams.json`** (from our Part 3 Stage 3) to enforce its same-team jersey uniqueness filter (which we proved raises precision by `+2.70%` and eliminates all 6 same-team duplicate errors).
- **Part 3 Final Outputs** (`c6.jsonl`, `module3.jsonl`, `sngamestate.json`, and `#jersey` radar videos) need **`jerseys.json`** (from PARSeq).

We solved this cleanly in **two complementary architectures**:

#### Architecture A — Multi-Container Post-Match Analytics Pipeline (`docker-compose.module1.yml` + `run_module1_e2e.ps1`)
Splits Part 3 into a **single GPU pass** (`run`) followed by a **`< 1.0 s` CPU-only finalizer** (`finalize`), running containers sequentially (`docker compose run --rm`) so only ONE GPU container holds VRAM at a time:
```text
Raw Video / img1/
   │
   ▼  [Step 1] football-m1:latest (YOLO26s, 1536, FP16) ──────────────► detections.json (312 MB VRAM)
   │
   ▼  [Step 2] gp-tracking-slim:latest (OSNet FP16 + Deep-EIoU + CMC + Chunked GTA + BallTracker)
   │           ───────────────────────────────────────────────────────► tracks.json (606 MB VRAM, 0 collisions)
   │
   ▼  [Step 3] ai_match_stage3:latest (`run_part3_on_tracks.py run`) ─► teams.json + part3_raw.jsonl (+808 MB LIVE / ~1.85 GB W48)
   │
   ▼  [Step 4] football-m1:latest (PARSeq + real teams.json) ─────────► jerseys.json (920 MB VRAM, 0 same-team dups)
   │
   ▼  [Step 5] ai_match_stage3:latest (`run_part3_on_tracks.py finalize`, CPU-only <1s)
               ───────────────────────────────────────────────────────► c6.jsonl + module3.jsonl + sngamestate.json + Coach Dashboard MP4
```

#### Architecture B — Unified Single-Container Engine (`ai_match_module1_unified:latest`) — **Now Supporting BOTH `LIVE` + `PAUSED_REFINED` AND `A10 OFFLINE_BATCH`!**
Combines all 5 stages into **ONE Python 3.11 process** built cleanly on top of `ai_match_stage3:latest` (`numpy 1.26.4` + `onnxruntime-gpu`) using multi-stage Docker `COPY --from=football-m1:latest` (untouched weights + offline `/opt/torch` PARSeq cache) and `COPY --from=gp-tracking-slim:latest` (slim tracker + OSNet weights + `osnet_x1_0_fp16.onnx`):
- **`--mode LIVE` (Interactive Real-Time Streaming):**
  - **ONE shared O(1)-RAM producer-thread frame decode** (`prefetch_size=2`) + **ONE bounded background `_AsyncDashboardWriter` consumer thread (`Queue(maxsize=4)`)** (A4) removing CPU dashboard rendering & H.264 MP4 encoding from the GPU inference path!
  - **Staggered Periodic Execution (A4):** HRNetV2-W32 (`frame % 3 == 0`, adaptive `[1..4]`), PARSeq (`frame % 3 == 1`, A3 confidence-locked), PRTReID (`frame % 5`).
  - **All 4 LIVE deep models resident concurrently inside `~2.04 GB` total `nvidia-smi` VRAM (`263.1–267.0 MB` PyTorch alloc, `-36%` vs v1!):**
    1. YOLO26s (`1536`, PyTorch FP16): **`26.58–30.14 ms/f`**
    2. OSNet-x1.0 **ORT-GPU FP16 IOBinding + GPU `roi_align`** (`A1` `conf>=0.6`) + Deep-EIoU + Pitch-Masked ORB-CMC (`A6`) + `_RetiredTrackGallery` (`A8`): **`47.79–67.03 ms/f`**
    3. Part 3 LIVE (`PRTReID FP16` + `HRNetV2-W32 Adaptive` + `k1` Cache + `SL3` + Tactical Mapper + Off-Screen Memory): **`40.19–45.29 ms/f`**
    4. In-Process **FP16 PARSeq (`STRIDE=3, phase=1`, A3 settled-track lock skipping `36.3%` of crops)**: **`11.08–13.36 ms/f` amortized**
  - **On-Demand `PAUSED_REFINED` Inspection:** Sequentially loads Dual HRNetV2-W48 + 3D `PnLCalib`, exports a high-res tactical freeze PNG, and frees W48 VRAM (`1,555 MB` peak during pause).
- **`--mode OFFLINE_BATCH` (A10 — Single-Container Sequential Load/Unload with FULL GTA!):**
  - Eliminates multi-container Docker spawn overhead AND 2.0 GB concurrent residency by loading, running, and unloading (`del` + `gc.collect()` + `torch.cuda.empty_cache()`) one model at a time inside a single container:
    1. **Stage 1 YOLO26s:** `22.27 s` (`33.7 FPS`, **`479 MB`** VRAM)
    2. **Stage 2 OSNet ORT-FP16 + Deep-EIoU + Chunked GTA + A8 Boundary Stitching:** `38.92 s` (**`611 MB`** VRAM)
    3. **Stage 3–5 Part 3 LIVE (`finalize_sides_offline`):** `33.73 s` (**`1,455 MB`** max peak VRAM — **`-27.5%`** vs LIVE!)
    4. **Stage 3.5 PARSeq FP16 (with real `teams.json`):** `18.30 s` (**`431 MB`** VRAM)
    5. **Stage 5 Finalize:** `0.96 s` (`0 MB` GPU)
  - **Total 750f Wall Time (`SNGS-021`):** **`114.17 s`** (**`-40%` faster** than multi-container `~190 s`), **`1,455 MB`** max VRAM, **`89.23%` IDF1**, **`85.99%` `GS-HOTA@5m (R+T+J)`**!

---

## 2. Integration Files, Classes, and Functions (`D:\docker projects\ai_match_module1_e2e\`)

### 2.1 Multi-Container Orchestration
- **`docker-compose.module1.yml` (54 lines):** Defines 5 GPU/CPU services (`detector`, `tracker`, `part3`, `jersey`, `part3-finalize`) sharing `./io:/io`, `${DATA_ROOT}:/data:ro`, and `shm_size: 2gb`.
- **`run_module1_e2e.ps1` (147 lines):** 1-command PowerShell orchestrator supporting `-ClipName`, `-DataRoot`, `-ContainerSource`, `-Mode (LIVE|OFFLINE_EVAL|PAUSED_REFINED)`, `-TrackMode (offline|online)`, `-IdCap (off|on)`, `-KInterval`, `-RenderFrames`, `-OutSuffix`, `-SkipExisting`, and emitting `pipeline_timings.json`.

### 2.2 Unified Single-Container Engine (`unified_engine/`)
- **`unified_engine/Dockerfile` (35 lines):** Multi-stage build from `ai_match_stage3:latest` with pinned `numpy<2.0` (`1.26.4`), `ultralytics==8.4.215`, `timm==1.0.31`, `pytorch_lightning==2.6.6`, `lap==0.5.14`, `cython_bbox==0.1.5`, plus zero-copy `COPY --from=football-m1:latest` & `COPY --from=gp-tracking-slim:latest`.
- **`unified_engine/module1_unified.py` (1,336 lines, upgraded with A1–A10):**
  - `query_nvidia_vram_mb()`, `discover_image_ids(...)`, `iter_frames_prefetched(..., prefetch_size=2)`
  - **`class _AsyncDashboardWriter`** *(A4)*: Bounded background consumer thread (`Queue(maxsize=4)`) offloading `TacticalVisualizer.render_coach_dashboard` and OpenCV MP4 encoding from the GPU inference loop (`-13.24 s` wall time on `SNGS-021` with 250f render; eliminates the `20–38 s` OOD render overhead!).
  - **`class _RetiredTrackGallery`** *(A8)*: Lightweight `15 s` TTL retired-track ReID bank (`max_entries=40`, `min_cosine=0.78`, role-consistent) that re-links fragmented IDs on re-entry in causal LIVE mode (`82` relinks across 5 clips; lifted `SNGS-021` LIVE IDF1 **`68.92% -> 76.11%`**!).
  - **`class OnlineParseqJerseyReader`** *(A3 + A4)*: Phase-offset (`stride_phase=1`), settled-track confidence lock (`settle_score=5.0`, `settle_ratio=3.0`, `sanity_stride=30`), raw Stage-1 non-ball occlusion check, bounded `deque(maxlen=300)` history, and `1.15×` label hysteresis.
  - **`class UnifiedModule1Engine`** (`__init__`, `process_live_frame`, `inspect_paused_frame`): Uploads decoded frame once to GPU (`frame_gpu_rgb_01`) for OSNet `roi_align`, shares `480×270` grayscale + Stage 4A pitch polygon mask with Stage 2 CMC, runs Stages `1 -> 2 -> 4A/4B/3/5 -> 3.5` in-memory.
  - **`run_offline_batch_mode(args)`** *(A10)*: Single-container sequential stage-by-stage load/unload runner delivering FULL GTA + real `teams.json` PARSeq inside **`1,455 MB`** max VRAM and **`114–126 s`** wall clock!
  - `main()` — Supports `--mode LIVE` and `--mode OFFLINE_BATCH`.
- **`run_module1_unified.ps1` (68 lines):** 1-command launcher supporting `-Mode LIVE|OFFLINE_BATCH`, `-OutSubdir`, `-RenderFrames`, `-PauseFrames`, and live volume mounts.

### 2.3 Evaluation & Stress-Test Harnesses
- **`evaluate_module1_e2e.py` (1,061 lines):** Complete 5-clip benchmark & ablation suite:
  - `compute_iou_matrix`, `hungarian_iou_match`, `hungarian_dist_match`, `prf`, `load_clip_gt`
  - `eval_stage1_detection` — Per-class Hungarian IoU P/R/F1 + ball frame recall
  - `_load_tracks_by_f1`, `eval_stage2_tracking` — Exact CLEAR MOT (`MOTA`, `IDF1` via Hungarian on trajectory co-occurrence, `IDSW`, `Frag`) + ball coverage + collision check + optional `stitch_tracks_by_jersey`
  - `_compute_hota_2d`, `_compute_hota_2d_exact`, `eval_part3_e2e` — Stage 3 team/side/GK/role accuracy + 2D pitch error (`Med`, `Mean`, `p90`, `Loc@1m/2.5m/5m`), jitter, geometric `HOTA_2D`, and full `GS-HOTA@5m` (`Role+Team` & `Role+Team+Jersey`)
  - `eval_stage35_jerseys` — Track-level PARSeq P/R/F1 + same-team duplicate jersey audit
  - `render_markdown_report`, `main`
- **`compile_ood_report.py` (188 lines):** `analyze_run`, `main` — Validates `SCHEMA_C6` Draft-07 + FIFA bounds across all 15,000 OOD frames, aggregates Unified LIVE vs Offline GTA metrics, and stitches combined 5-minute H.264 showcase videos.

---

## 3. Phase-by-Phase Integration Log & Major Bugs Caught

| Phase | Milestone Delivered | Critical Discoveries & Fixes |
| :---: | :--- | :--- |
| **Phase 0** | Pre-flight, image load, weight verification, clean 12-file tracker extraction (`25.47 MB` vs `8.92 GB` tar) | Confirmed `best_model.pth` uses `model_state_dict` (`0` missing keys), FP16 OSNet = `1.000000` cosine parity (`1.83×` faster), PARSeq fits in `920 MB` VRAM (`0` OOM), documented `test` match 11 leakage boundary |
| **Phase 1** | Patched all 10 tracker bugs + built `gp-tracking-slim:latest` + verified on 750f `SNGS-021` | Eliminated `394/750 -> 0/750` player-ball ID collisions (`BALL_TRACK_ID=999999`), preserved `cls_id` directly on tracks, added CMC warp + `0.35/0.15` ball gating |
| **Phase 2** | Built Part 3 `io_adapters.py`, `run_part3_on_tracks.py`, `#jersey` badges & verified first 5-step real E2E run on `SNGS-021` | Added `finalize_sides_offline` GK realignment (eliminating warmup GK team flips → `100%` GK team acc); `37/37` pytest passing |
| **Phase 3** | Built `docker-compose.module1.yml` & `run_module1_e2e.ps1`; verified 1-command E2E run on unseen `SNGS-022` (`215.5 s`, `15` jerseys) | Verified full 5-step unattended orchestration on unseen footage |
| **Phase 4** | Full 5-clip (`SNGS-021..025`, 3,750f) LIVE + OFFLINE_W48 + 4 full ablations (`20` runs) | **Caught & fixed 2 high-impact bugs:** (1) `OFFLINE_EVAL` zero-phase `TacticalMapper2D` 2D re-projection; (2) **2D Kalman latch-up recovery** (`_consec_rejects >= 5`) which cut `OFFLINE_W48` p90 error by **`-62%`** (`6.778m -> 2.556m`) and jumped `GS-HOTA@5m` by **`+6.05%`** (`69.01% -> 75.06%`)! |
| **Phase 5** | Built `ai_match_module1_unified:latest` & `module1_unified.py` (LIVE + `PAUSED_REFINED` in 1 container) | Achieved **`7.48 FPS`** full 5-stage LIVE inside **`2.0 GB`** total VRAM (`411.7 MB` PyTorch alloc), `100%` `SCHEMA_C6`, `11/11` (`100%`) PARSeq precision, `0.612 m` med error on `SNGS-021` |
| **OOD + UX Polish** | 5-League 5-Min real TV broadcast stress test (`15,000` frames) + **Off-Screen Player Memory** + **Coach Dashboard** + **WhatsApp export** | Solved disappearing off-screen players (`11.3 -> 16.7` players, `99.9%` formations), fixed 1-frame `k=3` flashing via **8-frame close-up hysteresis**, exported `10.2 MB` WhatsApp Baseline 3.1 + AAC MP4; **`38 / 38` pytest passing** |
| **Phase 6 (Audit A1–A10)** | Full A1–A10 speed, accuracy & VRAM engineering pass + 5-clip Unified LIVE v2 & A10 `OFFLINE_BATCH` re-benchmark | Exported `osnet_x1_0_fp16.onnx` (`1.28×` faster, `0.999995` parity), fixed Pass-2 gallery zero-vector `NaN` bug & ORT CUDA stream sync, added consistent `(K, k1)` keypoint undistortion + LK neural fallback (**`99.84%`** calib ok, **`0.730 m`** LIVE med, **`100%`** team/side/GK/Ref acc!), added A8 retired gallery (**`+7.19%`** LIVE IDF1 on `SNGS-021`), A3 PARSeq lock (**`91.43%` P / `88.89%` F1**, **`36.3%`** crops skipped), A4 async writer (**`-13.24 s`** wall time), and A10 `OFFLINE_BATCH` (**`114.17 s`**, **`1,455 MB`** max VRAM, **`85.99%`** `GS-HOTA@5m`) |

---

## 4. Complete End-to-End Benchmarks & A1–A10 BEFORE vs AFTER Proof

### 4.1 Held-Out SoccerNet-GSR-2025 Validation Set (`SNGS-021..025`, 3,750 Frames, ZERO Oracle GT)

| Mode (Real YOLO26s → Real Tracker → Real Part 3 + PARSeq) | Team / Side (Trk) | PARSeq P / R / F1 | Calib OK % | Med 2D Err | p90 2D Err | Loc@2.5m | Loc@5.0m | Jitter | **HOTA_2D@5m** | **GS-HOTA@5m (R+T)** | **GS-HOTA@5m (R+T+J)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BEFORE: Multi-Container LIVE (`W32 k=3` + GTA)** | 98.0% / 98.0% | 90.0% / 73.0% / 80.6% | ~96.5% | 0.762 m | 2.659 m | 88.46% | 96.72% | 0.2571 m | 73.91% | 74.58% | 74.05% |
| **BEFORE: Multi-Container OFFLINE (`Dual W48 k=1` + A6 ZP + GTA)** | 98.0% / 98.0% | 90.0% / 73.0% / 80.6% | — | **0.687 m** | **2.556 m** | **89.47%** | **97.01%** | **0.2256 m** | **74.35%** | **75.06%** | **74.41%** |
| **AFTER: 5-Clip Unified Single-Container LIVE v2 (A1–A9, Causal Online)** | **100.0% / 100.0%** (`100/100`) | **91.43% / 86.49% / 88.89%** | **99.84%** | **0.730 m** (`-4.2%`!) | 2.675 m | 88.36% | **96.76%** | **0.2549 m** | 66.42%\* | 67.49%\* | 65.30%\* |
| **BEFORE: Unified LIVE v1 (`SNGS-021` 1-clip, Causal Online)** | 100.0% / 100.0% | 100.0% (11/11, 3 dups) | 96.53% | 0.612 m | 1.805 m | 93.30% | 98.44% | 0.1969 m | 74.23% | 74.72% | 74.85% |
| **AFTER: Unified LIVE v2 (`SNGS-021`, A1–A9, Causal Online)** | **100.0% / 100.0%** | **100.0% / 100.0% (9/9)** | **99.20%** | 0.626 m | 1.908 m | 92.65% | 98.23% | **0.1945 m** | **76.80%** (`+2.57%`) | **77.41%** (`+2.69%`) | **77.45%** (`+2.60%`) |
| **AFTER: A10 `OFFLINE_BATCH` v2 (`SNGS-021`, Single-Container + GTA)** | 95.0% / 95.0% | **100.0% / 88.9% (8/8, 0 dup)** | 96.53% | 0.619 m | 1.892 m | 92.71% | **98.44%** | 0.1969 m | **87.19%** (`+12.96%`) | **85.57%** (`+10.85%`) | **85.99%** (`+11.14%`) |

*\*Note:* Unified LIVE v2 runs strictly **causal online tracking** (`71.70%` IDF1 / `176` tracks, zero future frames), whereas Multi-Container LIVE/OFFLINE & A10 `OFFLINE_BATCH` run **Offline GTA** (`82.04%–89.23%` IDF1 / `116` tracks), which directly raises HOTA's `AssA` term by `+12–20%`. Comparing apples-to-apples causal online (`SNGS-021` LIVE v1 vs LIVE v2), A1–A9 lifted `GS-HOTA@5m` by **`+2.69%`** (`74.72% -> 77.41%`) and IDF1 by **`+7.19%`** (`68.92% -> 76.11%`)!

#### Per-Clip 5-Clip Unified LIVE v2 Breakdown (`SNGS-021..025`, 3,750 Frames — Missing Info #8 Filled)
| Clip | Det People F1 | LIVE v2 Med (vs Before LIVE) | LIVE v2 p90 | Loc@5m | Team / Side Acc | LIVE v2 `GS-HOTA@5m` | Wall Time | Steady `det / trk / p3 / ocr` (ms) | p95 Total (ms) | PARSeq Skipped / Eval | A8 Relinks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SNGS-021` (+250f render) | 93.86% | 0.626 m (0.614 m) | 1.908 m | 98.23% | **100% / 100%** | **77.41%** | **107.91 s** (vs `121.15 s`) | `30.1 / 47.8 / 45.3 / 13.3` | 245.9 | `1,052 / 2,147` (`32.9%`) | 19 |
| `SNGS-022` | 92.39% | **0.500 m** (0.522 m) | **1.184 m** | 99.27% | **100% / 100%** | 67.80% | **99.66 s** | `26.6 / 48.2 / 40.2 / 12.2` | 277.1 | `896 / 1,560` (`36.5%`) | 22 |
| `SNGS-023` (Hardest) | 97.04% | **1.109 m** (1.205 m, **`-8.0%`**) | 4.233 m | 91.88% | **100% / 100%** | 62.89% (`67.10%` Batch) | 114.39 s | `27.8 / 59.6 / 44.7 / 13.4` | 275.1 | `828 / 3,210` (`20.5%`) | 6 |
| `SNGS-024` | 89.61% | **0.831 m** (0.883 m, **`-5.9%`**) | 2.736 m | 97.27% | **100% / 100%** | 68.71% | **100.27 s** | `27.4 / 48.1 / 40.3 / 11.1` | 239.1 | `809 / 1,163` (`41.0%`) | 17 |
| `SNGS-025` | 93.46% | **0.779 m** (0.853 m, **`-8.7%`**) | **1.786 m** | **99.40%** | **100% / 100%** | 61.91% | 118.78 s | `27.5 / 67.0 / 44.6 / 12.2` | 299.3 | **`1,824 / 1,426` (`56.1%`!)** | 18 |
| **5-Clip Total / Mean** | **93.67%** | **0.730 m** (vs `0.762 m`) | 2.675 m | **96.76%** | **100% / 100%** | **67.49%** (Online) | **108.2 s avg** | **`27.9 / 54.2 / 43.0 / 12.4`** | 267.3 | **`5,409 / 9,506` (`36.3%`)** | **82** |

#### Root-Cause Diagnosis of `SNGS-023` (Missing Info #5 Verified)
Why did `SNGS-023` have `1.205 m` baseline LIVE error (`1.054 m` OFFLINE) despite the highest detection F1 (`97.04%`) and highest MOTA (`93.38%`)? Forensic geometry profiling across `SNGS-021..025` confirmed **two physical camera factors**:
1. **Highest / Farthest Broadcast Camera:** `SNGS-023` has the smallest median player bounding-box height (`med_bbox_h = 100.0 px`, vs `120–145 px` on `SNGS-021/022`), meaning a single `2 px` footpoint/reprojection error amplifies into `~2×` larger ground-plane meter displacement at the far touchline.
2. **Narrow Midfield-Only Field-of-View (`x_span = 42.7 m`):** Play stays concentrated in midfield lacking penalty-box corners/crossbars, weakening planar homography conditioning despite low `2.21 px` pixel reprojection error.
3. **A6 Improvement:** Enabling adaptive keyframes + consistent `(K, k1)` undistortion + immediate LK neural recovery cut `SNGS-023` LIVE median error by **`-8.0%` (`1.205 m → 1.109 m`)** at `100.0%` valid calibration rate!

---

### 4.2 Out-of-Distribution 5-League European Broadcast Stress Test (5 × 1 Min = 7,500 Frames × 2 Modes = 15,000 Frames)

Completely unseen 720p TV broadcasts (`tartotarto/soccernet-500-videos`, **all 5 clips normalized via `ffmpeg -r 25` to exact `25.0 FPS`**, `1,500` frames = `60.0 s` each — Missing Info #5 Verified) with real TV cuts, close-ups, replays, scoreboards, and night stadium lights:

#### Baseline OOD Stress Test (Pre-A1–A10: Unified LIVE v1 vs Multi-Container Offline GTA)
| Match (1 min / 1,500f) | Wide-Shot Calib % | Med Reproj | Online → GTA Tracks | Ball Det % | Jerseys (U / GTA) | Unified FPS / Peak VRAM | Wall Time (U vs GTA) | `SCHEMA_C6` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Premier League:** Man Utd vs Arsenal | 66.5% | 1.20 px | 73 → 47 | 52.5% | 35 / 28 | 7.52 FPS / `1,921 MB` | `237.8 s` vs `348.0 s` | PASS |
| **La Liga:** Real Madrid vs Malaga | 88.9% | 1.41 px | 75 → 47 | 69.9% | 42 / 32 | 7.31 FPS / `2,119 MB` | `236.8 s` vs `283.7 s` | PASS |
| **UCL:** Bayern Munich vs AS Roma | 48.9% | 1.14 px | 103 → 47 | 43.1% | 63 / 35 | 7.12 FPS / `1,919 MB` | `239.3 s` vs `280.0 s` | PASS |
| **Serie A:** Torino vs Juventus | 63.9% | 0.99 px | 84 → 43 | 57.9% | 26 / 20 | 7.56 FPS / `2,255 MB` | `227.6 s` vs `285.9 s` | PASS |
| **Ligue 1:** Marseille vs Paris SG | 35.1% | 1.18 px | 80 → 43 | 27.0% | 27 / 24 | 7.23 FPS / `1,769 MB` | `235.0 s` vs `271.1 s` | PASS |
| **5-League Total (`5.0 min / 7,500f`)** | `60.7%` avg | `0.99–1.41 px` | `415 → 227` (`-45%`) | — | — | 7.35 FPS / `2,255 MB` max | `19.6 min` vs `24.5 min` | **15,000 / 15,000** |

#### Upgraded OOD Stress Test (Post-A1–A10: Unified LIVE v2 + Full 1,500f Async Coach Dashboard + Off-Screen Memory)
| Match (1 min / 1,500f) | Wide-Shot Calib % (Δ) | Med Reproj | Online Tracks (`A8` Relinks) | Avg Players (`Live + Mem`) | PARSeq Skipped (`A3`) | Peak VRAM (`nvidia-smi` / Torch) | Wall Time (incl. 1,500f HD Dashboard) | `SCHEMA_C6` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Premier League:** Man Utd vs Arsenal | **69.9%** (`+3.4%`) | **1.17 px** | **65** (`-11%`, `50` relinks) | **15.6** (`13.3 + 2.3`) | **2,630** (`48.1%`) | **`2,025 MB`** / `267 MB` | `263.7 s` | **1,500 / 1,500** |
| **La Liga:** Real Madrid vs Malaga | **96.4%** (`+7.5%`!) | **1.38 px** | **63** (`-16%`, `39` relinks) | **17.5** (`11.1 + 6.3`) | **1,803** (`36.9%`) | **`2,027 MB`** / `267 MB` | `276.7 s` | **1,500 / 1,500** |
| **UCL:** Bayern Munich vs AS Roma | **54.7%** (`+5.8%`!) | **1.07 px** | **86** (`-16.5%`, `65` relinks) | **12.7** (`9.1 + 3.6`) | **2,605** (`57.8%`) | **`2,027 MB`** / `267 MB` | **`234.4 s`** (`-4.9 s`) | **1,500 / 1,500** |
| **Serie A:** Torino vs Juventus | **76.4%** (`+12.5%`!) | **0.89 px** | **71** (`-15.5%`, `53` relinks) | **13.0** (`9.4 + 3.6`) | **1,069** (`27.3%`) | **`2,027 MB`** / `263 MB` | **`212.7 s`** (`-14.9 s`) | **1,500 / 1,500** |
| **Ligue 1:** Marseille vs Paris SG | **36.5%** (`+1.4%`) | **1.18 px** | **65** (`-18.8%`, `21` relinks) | **8.8** (`7.2 + 1.6`) | **397** (`15.2%`) | **`2,025 MB`** / `267 MB` | **`199.6 s`** (`-35.4 s`!) | **1,500 / 1,500** |
| **5-League Total (`5.0 min / 7,500f`)** | **`66.8%` avg (`+6.1%`!)** | **`0.89–1.38 px`** | **`350` (`-15.7%`, `228` relinks!)** | **`13.5` (`10.0 + 3.5`)** | **`8,504` (`39.8%`!)** | **`2,027 MB` max (`-228 MB`!)** | **`19.8 min`** (full `1920×720` Dashboards!) | **7,500 / 7,500** |

- **Combined 5-Minute v2 Deliverables:** Stitched into both `OOD_5min_Unified_LIVE_v2_Coach_Dashboard_HD.mp4` (`1920×720` H.264) and `OOD_5min_Unified_LIVE_v2_WhatsApp_Ready.mp4` (`1280×480` H.264 Baseline 3.1 + AAC).

---

## 5. Fine-Grained Profiling, Production SLA & Hardware Footprint (Missing Info #1 & #2 Filled)

### 5.1 Baseline Sub-Stage Micro-Profile (`SNGS-021`, 95 Steady Frames, Pre-A4 Async Offload)
| Sub-Stage | Mean (ms/f) | p95 (ms/f) | Share of Inference | Root-Cause Note & A1–A10 Action |
| :--- | ---: | ---: | ---: | :--- |
| Stage 1: YOLO26s (`1536, FP16`) | `29.93` | `43.15` | `20.6%` | PyTorch FP16 beat ORT-GPU (`23.70` vs `40.34 ms`); kept PyTorch FP16 |
| Stage 2a: Crop & Resize (`128×256`) | `1.64` | — | `1.1%` | Moved on-GPU via `torchvision.ops.roi_align` (**A2**) |
| Stage 2b: OSNet-x1.0 GPU Forward | **`37.55`** | `63.41` | **`25.9%`** | Gated to `conf >= 0.6` (**A1**) + exported `osnet_x1_0_fp16.onnx` ORT-IOBind (`1.28×` faster, **A2**) |
| Stage 2c: ORB-CMC + Deep-EIoU + Ball | `17.26` | — | `11.9%` | Shared `480×270` gray (**A2**) + pitch-polygon CMC (**A6**) + res/FPS ball (**A9**) |
| Stage 4A+4B: Pyramid + HRNet-W32 + SL(3) | `32.49` | `76.46` | `22.4%` | Adaptive `k∈[1..4]` + static `(K, k1)` undistortion + LK recovery (**A6**) |
| Stage 3+5: PRTReID + 2D Tactical Mapper | `10.87` | `36.43` | `7.5%` | Current-frame `track_pitch_x` (**A5** verified) + airborne separation (**A7**) + FPS scaling (**A9**) |
| Stage 3.5: PARSeq FP16 (`STRIDE=3`) | `15.32` | `54.82` | `10.6%` | Phase-offset `%3==1` (**A4**) + settled-track skip (`36.3%` crops skipped, **A3**) |
| **Total Inference (`TOTAL_INFER`)** | **`145.07`** | — | **100%** | **`6.89 FPS`** baseline → **`7.18–7.71 FPS`** in LIVE v2 |
| Inline Coach Dashboard Render + MP4 | **`+44.14`** | `54.88` | *(was blocking GPU!)* | Explained the `20–38 s` OOD wall-time gap! Offloaded to `_AsyncDashboardWriter` (**A4**, `-13.24 s` on `SNGS-021`!) |

### 5.2 Production SLA & Target Hardware (Missing Info #1)
| Target Tier | GPU / RAM Hardware | Expected Throughput | Recommended Mode |
| :--- | :--- | :--- | :--- |
| **Dev / Laptop Demo (Measured Here)** | **RTX 3050 Ti Laptop (`4.0 GB` VRAM)**, WSL2 `4.2 GB` RAM | **`7.1–7.7 FPS` LIVE** (`~0.3×` real-time on 25 FPS video); **`~114–126 s` / 30s clip** in A10 `OFFLINE_BATCH` (`1,455 MB` peak VRAM) | `--mode LIVE` for live interactive demos & `PAUSED_REFINED`; `--mode OFFLINE_BATCH` for post-match analytics |
| **Production Real-Time SLA (`>= 25 FPS`)** | Desktop / Cloud **RTX 4070 / RTX 3080 / NVIDIA L4 (`>= 12 GB` VRAM)** + TensorRT `FP16` | Projected **`25–35 FPS` full 5-stage LIVE** (zero frame drops at 25 FPS broadcast SLA) | `--mode LIVE` + TensorRT `FP16` engines for YOLO26s, OSNet, HRNetV2-W32, PRTReID & PARSeq |

### 5.3 Deployment Mode Footprint Comparison (RTX 3050 Ti Laptop 4.0 GB VRAM)

| Deployment Mode | Peak VRAM (`nvidia-smi` / PyTorch Alloc) | Speed / Wall Clock (`750f` 1080p) | Best Use Case |
| :--- | ---: | :--- | :--- |
| **Unified Single-Container LIVE v2 (`--mode LIVE`)** | `2,043–2,051 MB` / **`263.1–267.0 MB` alloc (`-36%` vs v1)** | **`99.7–118.8 s`** (`7.1–7.7 FPS`; `107.9 s` w/ 250f async render!) | Live interactive coaching, single-command demos, on-demand `PAUSED_REFINED` (`1,555 MB`) |
| **A10 Single-Container `OFFLINE_BATCH` (`--mode OFFLINE_BATCH`)** | **`1,455 MB` max peak (`-27.5%` vs LIVE!)** | **`114.2–126.3 s` (`-40%` vs multi-container!)** | **Recommended Post-Match Default:** full GTA (`85.4%–89.2%` IDF1), `0` dup jerseys, lowest VRAM! |
| **Multi-Container Offline GTA + Dual W48 (`-Mode OFFLINE_EVAL`)** | `~1,850 MB` peak | `234.6 ms/f` (`4.3 FPS` Part 3) | Highest-accuracy offline benchmark (`0.687 m` med, `97.01%` Loc@5m, `75.06%` GS-HOTA@5m) |

---

## 6. Quick-Start Production Commands

```powershell
# 1) Single-Container Unified LIVE v2 + On-Demand PAUSED_REFINED + Async Coach Dashboard Video:
powershell -ExecutionPolicy Bypass -File .\run_module1_unified.ps1 `
  -Clip SNGS-021 -Mode LIVE -OutSubdir unified_v2 -PauseFrames "100,250" -RenderFrames 250

# 2) A10 Single-Container OFFLINE_BATCH (Full GTA + Lowest 1.45 GB VRAM + 40% Faster Wall-Clock):
powershell -ExecutionPolicy Bypass -File .\run_module1_unified.ps1 `
  -Clip SNGS-021 -Mode OFFLINE_BATCH -OutSubdir offline_batch_v2 -RenderFrames 0

# 3) Multi-Container Maximum-Accuracy Dual-W48 + A6 Zero-Phase Offline Mode:
powershell -ExecutionPolicy Bypass -File .\run_module1_e2e.ps1 `
  -ClipName SNGS-025 -Mode OFFLINE_EVAL -KInterval 1 -SkipExisting -RenderFrames 250
```
