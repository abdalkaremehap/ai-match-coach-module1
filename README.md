# AI Match Coach Assistant — Module 1 (Unified End-to-End Pipeline)

Full 5-stage broadcast football analytics pipeline (YOLO26s + OSNet-x1.0 ORT-FP16 / Deep-EIoU / ORB-CMC / GTA + PRTReID FP16 + HRNetV2-W32/W48 + SL(3) + Dynamic 2D Tactical Mapper & Off-Screen Memory + PARSeq FP16 Jersey OCR).

---

## Option B Team Architecture (Code vs Runtime vs Weights)

| Layer | Host | Purpose |
| :--- | :--- | :--- |
| **1. Editable Code & Docs** | **GitHub** (this repo, `< 1 MB`) | Edit `.py` files, branch, PR, run `pytest` — **0-second Docker rebuilds!** |
| **2. Runtime Environment** | **Docker Hub / GHCR** (`1` unified image) | Pre-built CUDA + PyTorch + ORT-GPU + Ultralytics + Cython + `lap` + PARSeq hub cache |
| **3. Heavy Weights & Sample Clips** | **Hugging Face Hub** (`~1.2 GB`) | Downloaded once into `weights/` and `data/` via `scripts/download_assets.py` (added in Step 2) |

---

## Repository Structure

```text
ai_match_module1_repo/
├── part3/                  # Stages 3, 4A, 4B, 5 (Teams, Calibration, SL(3), 2D Tactical Mapper & Visualizer)
│   ├── src/ai_match_module1/
│   ├── scripts/run_part3_on_tracks.py
│   └── tests/test_stage3_pitch_mapping.py   # 39 unit & integration tests
├── tracker_service/        # Stage 2 (OSNet-x1.0 ORT-FP16, Deep-EIoU, ORB-CMC, Chunked GTA, BallTracker)
├── unified_engine/         # Single-Container Unified Engine (LIVE + PAUSED_REFINED + OFFLINE_BATCH)
├── eval/                   # 5-clip SoccerNet-GSR & OOD evaluation harnesses
├── scripts/                # Portable Windows (.ps1) & Linux/Cloud (.sh) launchers
├── docs/                   # 4 super-detailed technical reference Markdown files
├── weights/                # Populated from Hugging Face (gitignored)
├── data/                   # Input videos / SoccerNet clips (gitignored)
└── io/                     # Pipeline outputs (gitignored)
```

---

## Quick Start (Teammate Workflow)

### 1) Edit Any Code Locally — Zero Docker Rebuilds!
Both launchers **live-mount** `part3/`, `tracker_service/`, and `unified_engine/` into the container, so any edit you make in VS Code takes effect immediately on the next run.

### 2) Run on Any `.mp4` Video
**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_unified.ps1 `
  -ClipName MyMatch `
  -SourceFile "data/MyMatch.mp4" `
  -Mode LIVE `
  -RenderFrames 1500
```

**Linux / macOS / RunPod / Vast.ai (Bash):**
```bash
bash ./scripts/run_unified.sh MyMatch data/MyMatch.mp4 LIVE 1500
```

**Post-Match Full GTA (`OFFLINE_BATCH`, Lowest `1.45 GB` Peak VRAM):**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_unified.ps1 `
  -ClipName MyMatch `
  -SourceFile "data/MyMatch.mp4" `
  -Mode OFFLINE_BATCH
```

### 3) Run the 39-Test Verification Suite
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_tests.ps1
```

---

## Technical Documentation (`docs/`)
1. `docs/01_TASK1_DETECTION_AND_JERSEY_OCR.md` — YOLO26s + PARSeq FP16 (A2/A3/A4)
2. `docs/02_TASK2_MULTI_OBJECT_TRACKING_AND_GTA.md` — OSNet ORT-FP16 + Deep-EIoU + CMC + GTA + BallTracker
3. `docs/03_TASK3_TEAMS_CALIBRATION_AND_2D_TACTICAL_MAPPING.md` — PRTReID + Option 1.1–1.3 Ref Fix + HRNetV2 + LK-Guard + SL(3) + 2D Tactical Mapper
4. `docs/04_END_TO_END_MODULE1_INTEGRATION_AND_BENCHMARKS.md` — Architecture, A1–A10 Benchmarks, OOD 5-League Report & Cloud GPU Sizing
