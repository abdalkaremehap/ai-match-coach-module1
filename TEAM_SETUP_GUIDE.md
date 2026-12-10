# Team Setup & Verification Guide — AI Match Coach Module 1

Welcome! This guide walks you step-by-step from a fresh PC to running, testing, and editing our **full 5-stage Module 1 pipeline** (`YOLO26s` → `OSNet-x1.0 ORT-FP16 + Deep-EIoU + CMC + GTA` → `PRTReID + HRNetV2-W32/W48 + SL(3) + 2D Tactical Mapper & Off-Screen Memory` → `PARSeq FP16 Jersey OCR`) with **zero local Python / Conda / CUDA installation pain**.

> **Important Security Note:** Never paste or commit any `hf_...` Hugging Face token into GitHub files (GitHub blocks pushes with tokens and Hugging Face auto-revokes leaked tokens). Get the team's `HF_TOKEN` from our private team chat and paste it only in your terminal session.

---

## 0. Prerequisites (Check Once)

1. **Git** installed (`git --version`)
2. **Docker Desktop** installed & running (with WSL2 backend on Windows)
3. **NVIDIA GPU** (`>= 4 GB` VRAM, e.g. RTX 3050 Ti / 3060 / 4060 / 4090) + up-to-date NVIDIA Game Ready / Studio Driver
4. **~18 GB free disk space** (for the PyTorch CUDA Docker image + `532 MB` weights)
5. **VS Code** (recommended for editing Python files)

### Quick GPU Check (Verify Docker Can See Your GPU)
Open **PowerShell** (Windows) or **Terminal** (Linux/Cloud) and run:
```powershell
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```
✅ **Expected:** You see your NVIDIA GPU name and driver version table.  
*(If this fails, make sure Docker Desktop is running and NVIDIA drivers are updated.)*

---

## 1. Step 1 — Clone the GitHub Repository

```powershell
git clone https://github.com/abdalkaremehap/ai-match-coach-module1.git
cd ai-match-coach-module1
```

---

## 2. Step 2 — Build the Self-Contained Docker Image (One-Time, ~8–12 min)

Run this **from inside the `ai-match-coach-module1` folder**:
```powershell
docker build -t ai_match_module1_unified:latest -f unified_engine/Dockerfile .
```
This pulls official `pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime`, installs all Stage 1–5 libraries (`onnxruntime-gpu`, `ultralytics`, `timm`, `lap`, `cython_bbox`, etc.), and caches `baudm/parseq` offline.  
**You only run `docker build` ONCE** — editing `.py` files later requires **0-second rebuilds**!

---

## 3. Step 3 — Download All Model Weights & Sample Video (`532.5 MB`, One-Time)

Paste the team's `HF_TOKEN` (from our team chat) and run the downloader:

### Windows (PowerShell):
```powershell
$env:HF_TOKEN = "<PASTE_HF_TOKEN_FROM_TEAM_CHAT>"
powershell -ExecutionPolicy Bypass -File .\scripts\download_assets.ps1
```

### Linux / macOS / RunPod / Vast.ai (Bash):
```bash
export HF_TOKEN="<PASTE_HF_TOKEN_FROM_TEAM_CHAT>"
bash ./scripts/download_assets.sh
```

### Confirm All 11 Files Downloaded Cleanly
**Windows (PowerShell):**
```powershell
Get-ChildItem weights, data -Recurse -File -Exclude ".gitkeep" | Select-Object FullName, @{N="MB";E={[math]::Round($_.Length/1MB,1)}}
```
✅ **Expected (`11` files = `532.5 MB` total):**
- `weights/detector/`: `ft_run3_s3_blur.pt` (`20.4 MB`), `jersey_parseq_ft.pt` (`95.4 MB`)
- `weights/tracker/`: `osnet_x1_0_fp16.onnx` (`4.2 MB`), `best_model.pth` (`25.4 MB`)
- `weights/part3/`: `hrnet_w32_calib_fp16.onnx` (`56.7 MB`), `hrnet_w32_calib_config.json`, `prtreid_fp16.onnx` (`44.4 MB`), `prtreid_config.json`, `hrnetv2_w48_kp_teacher_fp16.onnx` (`126.1 MB`), `hrnetv2_w48_lines_teacher_fp16.onnx` (`126.0 MB`)
- `data/`: `OOD_02_LaLiga_RealMadrid_Malaga.mp4` (`39.3 MB`)

---

## 4. Verification Test #1 — Automated Unit & Integration Suite (~30 sec)

Run our full 39-test suite inside Docker to prove GPU inference, ONNXRuntime-GPU, `SL(3)` smoothing, referee 2D guards, off-screen memory, and `SCHEMA_C6` contracts all work on your machine:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_tests.ps1
```

✅ **Expected Output:**
```text
.......................................                                  [100%]
39 passed in ~25-45s
```
*(Note: 1–2 tests check `SNGS-021` if SoccerNet `data_mini` is present, and automatically skip/pass cleanly if not.)*

---

## 5. Verification Test #2 — Fast End-to-End Video Smoke Test (~20–30 sec)

Run the **entire 5-stage LIVE pipeline** on the first **100 frames (4 seconds)** of the included **Real Madrid vs Malaga** clip and render a Coach Dashboard preview video:

### Windows (PowerShell):
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_unified.ps1 `
  -ClipName SmokeTest `
  -SourceFile "data/OOD_02_LaLiga_RealMadrid_Malaga.mp4" `
  -Mode LIVE `
  -MaxFrames 100 `
  -RenderFrames 100
```

### Linux / Cloud (Bash):
```bash
docker run --rm --gpus all --shm-size=2gb \
  -v "$(pwd)/part3:/workspace" \
  -v "$(pwd)/weights/part3:/workspace/weights:ro" \
  -v "$(pwd)/detector_service/src:/app/football_m1/src:ro" \
  -v "$(pwd)/tracker_service:/app/tracker_service:ro" \
  -v "$(pwd)/unified_engine:/app/unified_engine:ro" \
  -v "$(pwd)/weights/tracker:/app/tracker_service/checkpoints/osnet_soccernet:ro" \
  -v "$(pwd)/weights/detector:/app/models:ro" \
  -v "$(pwd)/io:/io" \
  -v "$(pwd)/data:/data:ro" \
  ai_match_module1_unified:latest \
  python /app/unified_engine/module1_unified.py \
  --source /data/OOD_02_LaLiga_RealMadrid_Malaga.mp4 \
  --out-dir /io/SmokeTest/unified_live \
  --mode LIVE --max-frames 100 \
  --render-video /io/SmokeTest/unified_live/unified_live_demo.mp4 --render-frames 100
```

### Confirm Your Smoke Test Passed ✅
1. **Terminal prints `[UNIFIED_DONE]` JSON** with `"frames": 100`, `"rendered_frames": 100`, and `"steady_fps" > 5.0` (higher on faster GPUs).
2. **Check outputs exist** in `io/SmokeTest/unified_live/`:
   - `unified_live_demo.mp4` — **Open this video!** You should see the split-screen Coach Dashboard:
     - **Left:** Broadcast video with tracked player ellipses, team colors, jersey tags, and the neon-green referee tagged `REF`.
     - **Right:** Dynamic 2D Tactical Radar (Voronoi space control, camera FOV box, ball trail, solid live players + dashed off-screen memory players, and live analytics card).
   - `c6.jsonl` (Stage 5 `SCHEMA_C6` contract, 100 lines)
   - `module3.jsonl` (Module 3 tactical payload, 100 lines)
   - `tracks.json`, `teams.json`, `jerseys.json`, `sngamestate.json`, `unified_profile.json`

---

## 6. Running Full 1-Minute Videos (LIVE vs Post-Match `OFFLINE_BATCH`)

### Mode A — Full 1-Min Real-Time LIVE + Coach Dashboard (`1,500` frames):
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_unified.ps1 `
  -ClipName RealVsMalaga `
  -SourceFile "data/OOD_02_LaLiga_RealMadrid_Malaga.mp4" `
  -Mode LIVE `
  -RenderFrames 1500
```

### Mode B — Post-Match `OFFLINE_BATCH` (Full GTA Tracking + Lowest `1.45 GB` Peak VRAM):
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_unified.ps1 `
  -ClipName RealVsMalaga `
  -SourceFile "data/OOD_02_LaLiga_RealMadrid_Malaga.mp4" `
  -Mode OFFLINE_BATCH `
  -OutSubdir offline_batch
```

### Running on Your Own Custom `.mp4` Match Clip:
1. Drop any `.mp4` file into the `data/` folder (e.g., `data/my_match.mp4`).
2. Run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\run_unified.ps1 `
     -ClipName MyMatch `
     -SourceFile "data/my_match.mp4" `
     -Mode LIVE `
     -RenderFrames 1500
   ```

---

## 7. How to Edit Code & Collaborate Without Breaking Anything

### Where Each Teammate's Code Lives (All Live-Mounted — 0s Docker Rebuild!)
| Folder | Owns | When You Edit a `.py` File... |
| :--- | :--- | :--- |
| `detector_service/src/` | **Teammate A:** YOLO26s (`infer/`) & PARSeq (`jersey/`) | Save in VS Code → immediately active on next `run_unified.ps1`! |
| `tracker_service/` | **Teammate B:** OSNet, Deep-EIoU, CMC, GTA, BallTracker | Save in VS Code → immediately active on next `run_unified.ps1`! |
| `part3/src/ai_match_module1/` | **Part 3:** Teams/Ref, Pitch Calib, SL(3), 2D Mapper, Visualizer | Save in VS Code → immediately active on next `run_unified.ps1`! |
| `unified_engine/module1_unified.py` | **Shared:** Unified LIVE + `OFFLINE_BATCH` orchestrator | Save in VS Code → immediately active on next `run_unified.ps1`! |

### Git Workflow (Code Changes)
```powershell
# 1) Pull latest main and create a feature branch for your change
git checkout main
git pull
git checkout -b feat/my-improvement

# 2) Edit code, run scripts/run_tests.ps1 + SmokeTest to verify!
powershell -ExecutionPolicy Bypass -File .\scripts\run_tests.ps1

# 3) Commit & push (weights/, data/, io/ are gitignored automatically)
git status
git add -A
git commit -m "Describe your change clearly"
git push -u origin feat/my-improvement
```
Then open a Pull Request on GitHub so the team can review before merging into `main`.

### Uploading New / Retrained Model Weights (Hugging Face)
If someone retrains a model (e.g., new YOLO26s or OSNet weights):
1. Replace the file inside `weights/detector/`, `weights/tracker/`, or `weights/part3/`.
2. Upload it to our shared Hugging Face repo (`kimoo933/ai-match-coach-module1-weights`) either via browser drag-and-drop OR:
   ```powershell
   $env:HF_TOKEN = "<PASTE_HF_TOKEN_FROM_TEAM_CHAT>"
   powershell -ExecutionPolicy Bypass -File .\scripts\upload_assets_hf.ps1
   ```
3. Tell the team to re-run `scripts/download_assets.ps1`!

---

## 8. Quick Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `running scripts is disabled on this system` (PowerShell) | Always include `powershell -ExecutionPolicy Bypass -File ...` |
| `could not select device driver "" with capabilities: [[gpu]]` | Make sure Docker Desktop is open + WSL2 integration is ON + latest NVIDIA driver installed |
| `401 Unauthorized` on `download_assets.ps1` | Re-set `$env:HF_TOKEN = "..."` in the **same** PowerShell window before running the script |
| Out of VRAM on a 4 GB laptop GPU | Close browsers/games using GPU, or use `-Mode OFFLINE_BATCH` (peaks at only **`1.45 GB`** VRAM!) |
| Installed a new `pip` package | Add it to `unified_engine/Dockerfile`, re-run `docker build`, and commit the updated `Dockerfile` |

---

## 9. Detailed Technical Documentation (`docs/`)
- `docs/01_TASK1_DETECTION_AND_JERSEY_OCR.md` — YOLO26s + PARSeq full breakdown
- `docs/02_TASK2_MULTI_OBJECT_TRACKING_AND_GTA.md` — OSNet + Deep-EIoU + CMC + GTA + BallTracker
- `docs/03_TASK3_TEAMS_CALIBRATION_AND_2D_TACTICAL_MAPPING.md` — Teams/Ref + HRNetV2 + SL(3) + 2D Mapper
- `docs/04_END_TO_END_MODULE1_INTEGRATION_AND_BENCHMARKS.md` — End-to-End merge guide, A1–A10 benchmarks & OOD 5-league results
