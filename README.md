# AI Match Coach Assistant — Module 1 (Unified End-to-End Pipeline)

> **New Teammate? Start Here:** Read the full step-by-step setup, verification tests, and collaboration workflow in **[TEAM_SETUP_GUIDE.md](TEAM_SETUP_GUIDE.md)**!

Full 5-stage broadcast football analytics pipeline (YOLO26s + OSNet-x1.0 ORT-FP16 / Deep-EIoU / ORB-CMC / GTA + PRTReID FP16 + HRNetV2-W32/W48 + LK-Guard + SL(3) + Dynamic 2D Tactical Mapper & Off-Screen Memory + PARSeq FP16 Jersey OCR).

---

## Team Setup Guide (4 Steps — Takes ~10 Minutes Once!)

> **Prerequisites:** Git + Docker Desktop (with NVIDIA GPU support). Zero host Python / Conda / CUDA installs required!

### 1) Clone the Code Repo
```powershell
git clone https://github.com/abdalkaremehap/ai-match-coach-module1.git
cd ai-match-coach-module1
```

### 2) Build the Self-Contained Docker Image (Once)
Pulls public PyTorch CUDA 12.1 + installs all dependencies & offline PARSeq cache automatically:
```powershell
docker build -t ai_match_module1_unified:latest -f unified_engine/Dockerfile .
```

### 3) Download All Model Weights & Sample Test Video from Hugging Face (Once, `532.5 MB`)
Ask the repo owner for the **Read-only Hugging Face token**, then run:

**Windows (PowerShell):**
```powershell
$env:HF_TOKEN = "<PASTE_READ_ONLY_HF_TOKEN>"
powershell -ExecutionPolicy Bypass -File .\scripts\download_assets.ps1
```

**Linux / macOS / RunPod / Vast.ai (Bash):**
```bash
export HF_TOKEN="<PASTE_READ_ONLY_HF_TOKEN>"
bash ./scripts/download_assets.sh
```
This downloads all 10 runtime weights into `weights/` (`part3/`, `tracker/`, `detector/`) and the 1-minute sample broadcast video into `data/OOD_02_LaLiga_RealMadrid_Malaga.mp4`.

### 4) Run & Test Immediately!

**Run LIVE Mode + 1-Min Coach Dashboard on the Included Sample Video (Windows):**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_unified.ps1 `
  -ClipName RealVsMalaga `
  -SourceFile "data/OOD_02_LaLiga_RealMadrid_Malaga.mp4" `
  -Mode LIVE `
  -RenderFrames 1500
```

**Run Post-Match Full GTA (`OFFLINE_BATCH`, Lowest `1.45 GB` Peak VRAM):**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_unified.ps1 `
  -ClipName RealVsMalaga `
  -SourceFile "data/OOD_02_LaLiga_RealMadrid_Malaga.mp4" `
  -Mode OFFLINE_BATCH
```

**Linux / RunPod / Vast.ai:**
```bash
bash ./scripts/run_unified.sh RealVsMalaga data/OOD_02_LaLiga_RealMadrid_Malaga.mp4 LIVE 1500
```

**Run All 39 Unit & Integration Tests:**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_tests.ps1
```

---

## Daily Teammate Editing Workflow (Zero Docker Rebuilds!)

Every launcher **live-mounts** all 4 code folders into the container:
- `detector_service/src/` → Teammate A (Stage 1 YOLO26s & Stage 3.5 PARSeq)
- `tracker_service/` → Teammate B (Stage 2 OSNet, Deep-EIoU, CMC, GTA, BallTracker)
- `part3/` → Part 3 (Stage 3 Teams/Ref, Stage 4A/4B Pitch Calibration + SL(3), Stage 5 2D Tactical Mapper & Coach Dashboard)
- `unified_engine/` → Unified single-container orchestrator

Just edit any `.py` file in VS Code, re-run `scripts/run_unified.ps1` (changes take effect immediately with **0-second rebuilds**), run `scripts/run_tests.ps1`, and commit/push your branch to GitHub!

---

## Technical Documentation (`docs/`)
1. `docs/01_TASK1_DETECTION_AND_JERSEY_OCR.md` — YOLO26s + PARSeq FP16 (A2/A3/A4)
2. `docs/02_TASK2_MULTI_OBJECT_TRACKING_AND_GTA.md` — OSNet ORT-FP16 + Deep-EIoU + CMC + GTA + BallTracker
3. `docs/03_TASK3_TEAMS_CALIBRATION_AND_2D_TACTICAL_MAPPING.md` — PRTReID + Option 1.1–1.3 Ref Fix + HRNetV2 + LK-Guard + SL(3) + 2D Tactical Mapper
4. `docs/04_END_TO_END_MODULE1_INTEGRATION_AND_BENCHMARKS.md` — Architecture, A1–A10 Benchmarks, OOD 5-League Report & Cloud GPU Sizing
