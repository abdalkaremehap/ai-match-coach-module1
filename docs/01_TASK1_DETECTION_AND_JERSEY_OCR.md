# Task 1 Technical Reference — Object Detection (YOLO26s) & Jersey Number Recognition (PARSeq)

> **Owner:** Teammate A (`football-m1:latest`, originally delivered as `football-m1.tar`, 3.53 GB compressed / 10.6 GB loaded image)  
> **Pipeline Role:** **Stage 1** (Multi-class Actor & Ball Detection) and **Stage 3.5** (Track-Level Jersey Number OCR with Team-Uniqueness Voting)  
> **Integration Policy:** Used **100% untouched** inside its original Docker image for multi-container execution, and **copied verbatim** (weights + offline `torch.hub` PARSeq cache + inference modules) into `ai_match_module1_unified:latest` for single-container real-time execution. **Zero retraining performed.**

---

## 1. Runtime Environment & Model Artifacts

| Component | Exact Path / Version | Notes |
| :--- | :--- | :--- |
| Base Container | `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime` | Python 3.11, CUDA 12.1, cuDNN 9 |
| Core Packages (`requirements-infer.txt`) | `ultralytics==8.4.215`, `timm==1.0.31`, `pytorch_lightning==2.6.6`, `numpy==2.2.6`, `nltk==3.9.2`, `opencv-python==4.12.0.88` | Pinned inference environment |
| Environment Variables | `TORCH_HOME=/opt/torch`, `YOLO_CONFIG_DIR=/tmp/ultralytics`, `YOLO_OFFLINE=1` | 100% offline inference (cached `/opt/torch/hub/baudm_parseq_main`) |
| **Stage 1 Weights (Detector)** | `/app/models/ft_run3_s3_blur.pt` (`20.4 MB`) | Fine-tuned **YOLO26s** (`imgsz=1536`, blur-augmented Stage 3 run) |
| **Stage 3.5 Weights (Jersey OCR)** | `/app/models/jersey_parseq_ft.pt` (`95.4 MB`) | Fine-tuned **PARSeq** (`32×128` RGB torso crop -> 1–2 digit `1..99`) |
| Legibility Classifier Checkpoint | **None (verified absent)** | `/app/models/` contains strictly the 2 checkpoints above; `src/jersey/legibility.py` has no trained weights in the container. |

> **Data Leakage Boundary (Important for Evaluation):**  
> YOLO26s (`ft_run3_s3_blur.pt`) was trained on SoccerNet-GSR-2025 `train` plus `test` game 11. Therefore, **all Module 1 validation benchmarks strictly evaluate on the held-out `valid` split (`SNGS-021..025`, 3,750 frames) and unseen 5-league European broadcast videos (`OOD_01..05`, 7,500 frames) — never `test` game 11.**

---

## 2. File, Class, and Function Reference (`/app/src/`)

### 2.1 Stage 1 — Detection Modules (`src/infer/`)

#### `src/infer/frames.py` (51 lines)
Unified streaming frame reader supporting both video files (`.mp4`/`.mkv`) and sorted image folders (`img1/000001.jpg`), adhering strictly to **1-based frame numbering**.
- **`video_info(source: str) -> dict`**  
  Inspects a directory or OpenCV `VideoCapture` and returns `{"width": int, "height": int, "fps": float, "n_frames": int}`. Defaults image directories to `fps=25`.
- **`read_frames(source: str, wanted: set[int] | None = None) -> Iterator[tuple[int, np.ndarray]]`**  
  Yields `(frame_1based, frame_bgr)` streaming O(1) RAM. When `wanted` is supplied (used by PARSeq `STRIDE=3`), skips unwanted video frames with lightweight `cap.grab()` without JPEG/H.264 decode overhead.

#### `src/infer/detect.py` (85 lines)
Production CLI entrypoint for Stage 1 detection.
- **Constants:**  
  `WEIGHTS = ROOT / "models" / "ft_run3_s3_blur.pt"`  
  `CLASSES = {"0": "player", "1": "goalkeeper", "2": "referee", "3": "ball"}`
- **`detect(source: str, weights=WEIGHTS, imgsz: int = 1536, conf: float = 0.1, batch: int = 4, half: bool = True) -> dict`**  
  Loads `ultralytics.YOLO(str(weights))`, buffers frames into micro-batches (`batch=2` used on 4 GB RTX 3050 Ti), runs FP16 `model.predict(..., imgsz=1536, conf=0.1, half=half, verbose=False)`, and emits exact `INTERFACES.md` JSON:
  ```json
  {
    "video": "SNGS-021",
    "width": 1920, "height": 1080, "fps": 25,
    "classes": {"0": "player", "1": "goalkeeper", "2": "referee", "3": "ball"},
    "frames": [
      {"frame": 1, "detections": [{"bbox": [x1, y1, x2, y2], "conf": 0.874, "cls": 0}]}
    ]
  }
  ```
  *Why `conf=0.1`?* Low-confidence detections `[0.1, 0.6)` are intentionally retained for Stage 2's Deep-EIoU second-stage matching pass and BallTracker's `match_conf=0.15` re-association pass.
- **`write_mot(d: dict, path: Path) -> None`**  
  Optionally exports standard MOTChallenge `det.txt` lines (`frame,-1,x,y,w,h,conf,cls,-1,-1`).
- **`main() -> None`**  
  CLI parser (`--source`, `--out`, `--mot`, `--weights`, `--imgsz`, `--conf`, `--batch`).

#### `src/infer/gt_to_tracks.py` (57 lines)
Standalone offline utility for converting SoccerNet-GSR ground-truth annotations into `tracks.json` for isolated jersey testing (unused in E2E production).
- **`convert(seq)`**, **`main()`**

---

### 2.2 Stage 3.5 — Jersey Number Recognition Modules (`src/jersey/`)

#### `src/jersey/torso.py` (72 lines)
Pose-free anatomical torso crop extractor tuned to isolate jersey back/chest digits while excluding heads, shorts/legs, and neighboring players.
- **Constants:**  
  `MARGIN = 0.10`  
  `TOP = 0.12`, `BOTTOM = 0.55`, `SIDE = 0.12`  
  *(Extracts horizontal `[12% .. 88%]` and vertical `[12% .. 55%]` of each player/GK bounding box.)*
- **`torso_box(row: dict, crop_w: int, crop_h: int) -> tuple[int, int, int, int]`** — Computes torso rectangle inside a 10%-margin saved crop.
- **`torso(row: dict, crop=None)`** — Returns the cropped torso BGR image.
- **`preview(split, n_tracks, per_track, seed)`** — Diagnostic visual grid generator.

#### `src/jersey/parseq_baseline.py` (145 lines)
PARSeq model loader, preprocessing, number sanitizer, and offline evaluation baseline.
- **Constants:** `H = 32, W = 128` (PARSeq canonical input resolution).
- **`load_parseq(device, pretrained: bool = True)`**  
  Checks `Path(torch.hub.get_dir()) / "baudm_parseq_main"` first so Docker inference loads 100% offline via `torch.hub.load(..., source="local", pretrained=pretrained)`. Moves model to `.eval().to(device)`.
- **`to_tensor(im: np.ndarray) -> torch.Tensor`**  
  Resizes BGR crop with `cv2.INTER_CUBIC` to `128×32`, converts BGR→RGB, permutes to `(3, 32, 128)`, scales to `[0, 1]`, and normalizes `(t - 0.5) / 0.5` matching PARSeq training.
- **`as_number(text: str) -> int | None`**  
  Strict football jersey parser: returns `int(text)` if and only if `text.isdigit()` and `1 <= len(text) <= 2` and `1 <= int(text) <= 99`; otherwise `None`.
- **`read_split(split, batch, model, name)`**, **`load_reads(split)`**, **`vote(reads, c_min, s_min)`**, **`evaluate(tracks, c_min, s_min)`**, **`report(name, r)`**, **`main()`** — Offline validation & CSV caching utilities.

#### `src/jersey/voting.py` (134 lines)
Occlusion-aware track voting and **same-team uniqueness constraint** (the key hook connecting our Stage 3 `teams.json` into Teammate A's PARSeq!).
- **Tuned Validation Grids:** `C_GRID = (0.5, 0.7, 0.9)`, `S_GRID = (0.5, 1, 2, 3)`, `OCC_GRID = (1.01, 0.5, 0.3, 0.2, 0.1)`.
- **`_torso_full(r)`** — Computes full-frame torso `(x1, y1, x2, y2)` from CSV row.
- **`_covered(t, b) -> float`**  
  Computes exact fraction of torso rectangle `t` occluded by another player's bounding box `b`:
  $$\text{occ}(t, b) = \frac{\text{Area}(t \cap b)}{\max(10^{-6}, \text{Area}(t))}$$
- **`candidates(reads, c_min, occ_max) -> dict[int, float]`**  
  Accumulates confidence-weighted vote scores per candidate number across all reads passing `conf >= c_min` (`0.9`) and `occ < occ_max` (`0.5`).
- **`predict(tracks: dict, c_min: float, s_min: float, occ_max: float, unique: bool) -> dict`**  
  - When `unique=False`: picks highest-scoring candidate with score `>= s_min` (`1.0`), else `-1`.
  - When `unique=True` (**default with our real `teams.json`**): sorts all `(score, track_key, number)` pairs descending by evidence strength and greedily assigns numbers; rejects any assignment if another track on the **same team** (`team in (0, 1)`) already claimed that number on any **overlapping frame set** (`d["frames"] & f`), falling back to the track's next strongest valid candidate or `-1`.
- **`load(split, reader)`**, **`evaluate(tracks, pred)`**, **`main()`** — Offline ablation harness.

#### `src/jersey/run.py` (117 lines)
Production CLI entrypoint for Stage 3.5 Jersey OCR.
- **Production Constants:**  
  `WEIGHTS = ROOT / "models" / "jersey_parseq_ft.pt"`  
  `STRIDE = 3` (reads every 3rd frame)  
  `C_MIN = 0.9`, `S_MIN = 1.0`, `OCC_MAX = 0.5`  
  `READ_CLS = (0, 1)` (players & goalkeepers only; referees & ball excluded)  
  `MIN_H = 24` (skips tiny `<24 px` bounding boxes)
- **`torso_xyxy(b, W, H) -> tuple[int, int, int, int]`** — Clamps torso box inside `[0..W] × [0..H]`.
- **`run(source: str, tracks_json: dict, teams_json: dict | None, weights=WEIGHTS, batch: int = 256) -> dict`**  
  Streams every 3rd frame, computes pairwise occlusion against all other non-ball actors on that frame, batches torso tensors (`batch=256` in container; `batch <= 32` FP16 in unified engine), decodes PARSeq softmax probabilities (`conf = prod(char_probs)`), runs `voting.predict(..., unique=bool(teams))`, and emits `jerseys.json`:
  ```json
  {
    "video": "SNGS-022",
    "jerseys": {
      "1": {"jersey": 19, "conf": 0.971, "n_reads": 62},
      "6": {"jersey": -1, "conf": 0.0, "n_reads": 0}
    }
  }
  ```
- **`main() -> None`** — CLI parser (`--source`, `--tracks`, `--teams`, `--out`, `--weights`).

#### Training / Experimentation Modules (Archived inside image, not invoked at inference)
- `src/jersey/make_crops.py` (`crop_sequence`, `summarise`, `main`) — Offline training crop extraction.
- `src/jersey/auto_label.py` (`label`, `run`, `sheet`) — Pseudo-labeling filter for PARSeq fine-tuning.
- `src/jersey/finetune_parseq.py` (`readable_rows`, `batch_tensor`, `crop_accuracy`, `main`) — PARSeq fine-tuning script.
- `src/jersey/legibility.py` (`build_model`, `load_batch`, `augment`, `average_precision`, `predict`, `train`, `score`, `load_reads_legib`, `vote_legib`, `evaluate`, `vote`) — Auxiliary legibility classifier experiment.
- `src/jersey/own_model.py` (`class NumberNet`, `targets`, `read`, `write_reads`, `main`) — Custom CNN baseline experiment superseded by fine-tuned PARSeq.

---

## 3. Verified Empirical Benchmarks (5 Held-Out Clips: `SNGS-021..025`, 3,750 Frames)

Evaluated using exact Hungarian optimal 1-to-1 IoU matching (`evaluate_module1_e2e.py`) against `Labels-GameState.json` with **zero Oracle GT inputs**.

### 3.1 Stage 1 — YOLO26s Detection Accuracy (`imgsz=1536, conf=0.1, FP16`)

| Class / Metric | Precision | Recall | **F1** | TP | FP | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **All People (class-agnostic @IoU 0.50)** | 90.95% | 96.57% | **93.67%** | 56,066 | 5,579 | 1,993 |
| **Player (@IoU 0.50)** | 91.16% | 96.65% | **93.83%** | 49,829 | 4,833 | 1,725 |
| **Goalkeeper (@IoU 0.50)** | 87.81% | 86.87% | **87.34%** | 1,542 | 214 | 233 |
| **Referee (@IoU 0.50)** | 85.57% | 94.57% | **89.85%** | 4,473 | 754 | 257 |
| **Ball (@IoU 0.50)** | 53.36% | 60.64% | **56.77%** | 2,183 | 1,908 | 1,417 |
| **Ball (@IoU 0.25)** | 66.73% | 75.83% | **70.99%** | 2,730 | 1,361 | 870 |

- **Ball Frame Recall (@IoU 0.25):** `75.88%` across `3,598` GT ball frames.
- **Per-Clip All-People F1 (@0.50):** `SNGS-021`: `93.86%` · `SNGS-022`: `92.39%` · `SNGS-023`: `97.04%` · `SNGS-024`: `89.61%` · `SNGS-025`: `93.46%`.

### 3.2 Stage 3.5 — PARSeq Jersey OCR & `teams.json` Uniqueness Ablation (Real Tracks, 5 Clips = 3,750 Frames)

| Configuration | Precision | Recall | **F1** | Correct / Pred | Wrong Numbers | Same-Team Duplicates | Crops Skipped (A3) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standalone FP32 without `teams.json` (Uniqueness OFF) | 87.30% | 74.32% | 80.29% | 55 / 63 | 8 | 6 | 0 |
| **Standalone FP32 with Real `teams.json` (GTA Tracks)** | **90.00%** | 72.97% | **80.60%** | **54 / 60** | **6** | **0** | 0 |
| **Unified LIVE v2 FP16 (`A3` Settled-Lock + Stage-1 Occ + `A4` Phase=1)** | **91.43%** | **86.49%** | **88.89%** | **64 / 70** | **6** | 8\* | **5,409 / 14,915 (36.3%)** |
| **A10 `OFFLINE_BATCH` FP16 (`SNGS-021`, GTA Tracks)** | **100.00%** | **88.89%** | **94.12%** | **8 / 8** | **0** | **0** | — |

*\*Why `same_team_duplicate_jerseys = 8` in Online LIVE v2 vs `0` in Offline GTA:* Online LIVE tracking produces `176` fragmented track IDs across 5 clips (vs `114` GT / `116` GTA). When a player exits the camera FOV and re-enters later as a new non-overlapping track ID on the same team, `d["frames"] & f` is empty, so `voting.predict(..., unique=True)` legitimately assigns the same player's jersey to both non-overlapping fragments. With Offline GTA (`116` tracks vs `114` GT), same-team duplicates drop strictly to **`0`**.

- **Key Proof of Integration Value:** Feeding our Stage 3 `teams.json` into PARSeq lifted standalone precision by **`+2.70%`** (`87.30% -> 90.00%`), cut wrong reads by **25%** (`8 -> 6`), and reduced same-team duplicate jersey violations from **`6 -> 0`** across all 5 clips.
- **Total Actor-Frames Tagged Across 5 Clips:** `65` readable tracks covering **`32,739 / 52,784` (`62.0%`)** of all detected player-frames in multi-container GTA mode.

---

### 3.3 Post-Audit Optimizations (A2, A3, A4) Implemented in Unified Engine (`module1_unified.py`)

1. **A2 — YOLO26s ONNX vs PyTorch FP16 Empirical Benchmark (RTX 3050 Ti):**
   - Exported `ft_run3_s3_blur.pt` (`imgsz=1536`) to FP16 ONNX and benchmarked ORT `CUDAExecutionProvider` vs native PyTorch FP16 across 40 steady frames on `SNGS-021`:
     - **PyTorch FP16 (`ultralytics`):** **`23.70 ms/f`** (isolated GPU forward) / **`26.58–30.14 ms/f`** end-to-end in Unified LIVE.
     - **ONNX-ORT FP16:** `40.34 ms/f` (**`0.59×` slower** due to extra dynamic NMS/postprocess graph overhead in ORT without TensorRT `libnvinfer`).
   - **Engineering Decision:** Kept native **PyTorch FP16** for YOLO26s and deleted the temporary ONNX artifact; in A10 `OFFLINE_BATCH` mode (`batch=1` sequential, zero VRAM contention), YOLO26s runs 750 frames in **`22.27–22.48 s` (`33.5 FPS`)** inside **`479 MB`** peak VRAM (**`2.8×` faster** than standalone container disk-roundtrip `62.6 s`).
2. **A3 — Confidence-Locked PARSeq, Raw Stage-1 Occlusion & Bounded Frame History (`OnlineParseqJerseyReader`):**
   - **Settled-Track Early-Stop (`_is_settled`):** Tracks whose top vote score satisfies `top_score >= 5.0` AND `top_score / second_score >= 3.0` skip routine `STRIDE=3` OCR reads and refresh only every **`sanity_stride=30`** frames as an ID-switch sanity check. Across `SNGS-021..025`, this skipped **`5,409 / 14,915` (`36.3%`)** of candidate crops (up to **`56.1%` / `1,824` crops** on `SNGS-025`), while raising 5-clip FP16 PARSeq precision to **`91.43%`** and F1 to **`88.89%`**!
   - **Raw Stage-1 Occlusion Check:** Computes `_covered(t_full, pb)` against **all Stage 1 non-ball detections (`conf >= 0.1`)** rather than only activated tracks, catching occluders dropped by the tracker and skipping heavily occluded crops (`occ >= 0.5`) *before* GPU forward.
   - **Bounded History & Hysteresis:** Per-track `d["frames"]` is backed by `deque(maxlen=300)` to prevent $O(N)$ set growth on 45-minute matches, and live `#jersey` labels apply a `1.15×` score-margin hysteresis before flipping mid-stream.
3. **A4 — Staggered `STRIDE=3` Scheduling:**
   - Phase-offset PARSeq to `(frame_1based - 1) % 3 == 1` (`stride_phase=1`), completely decoupled from HRNetV2-W32 (`frame % 3 == 0`) so heavy OCR and calibration frames never collide on the same tick.

---

### 3.4 Hardware & Runtime Footprint (RTX 3050 Ti Laptop 4 GB VRAM)

| Stage | Execution Mode | Peak VRAM (Alloc / Reserved / `nvidia-smi`) | Speed |
| :--- | :--- | ---: | :--- |
| YOLO26s (`1536, b=2, FP16`) | Standalone `football-m1:latest` | `187.8 / 312.0 MB` | `53.8–63.0 s` / 750f (`~12.5 FPS` incl. disk I/O) |
| YOLO26s (`1536, b=1, FP16`) | Unified Single-Container LIVE v2 | Shared inside **`267.0 / 386.0 MB`** PyTorch peak | **`26.58–30.14 ms/f` (`33.2–37.6 FPS`)** |
| YOLO26s (`1536, b=1, FP16`) | **A10 `OFFLINE_BATCH` (Sequential)** | **`479.0 MB`** `nvidia-smi` peak | **`22.27–22.48 s` / 750f (`33.5 FPS`)** |
| PARSeq (`STRIDE=3`, FP32 `b=256`) | Standalone `football-m1:latest` | `687.2 / 920.0 MB` | `23.8–28.3 s` / 750f (`~30 eff FPS`) |
| PARSeq (`STRIDE=3, phase=1`, FP16 + A3 lock) | Unified Single-Container LIVE v2 | Shared inside **`267.0 / 386.0 MB`** PyTorch peak | **`11.08–13.36 ms/f`** amortized (`36.3%` crops skipped) |
| PARSeq (`STRIDE=3`, FP16) | **A10 `OFFLINE_BATCH` (Sequential)** | **`431.0 MB`** `nvidia-smi` peak | **`18.30–18.66 s` / 750f (`40.6 eff FPS`)** |
