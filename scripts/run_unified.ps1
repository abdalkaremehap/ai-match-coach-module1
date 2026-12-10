<#
.SYNOPSIS
  Portable Windows Launcher for AI Match Coach Module 1 Unified Engine.
  Zero hardcoded paths — mounts local repo code live over the Docker image so teammates
  can edit Python code and test immediately without rebuilding Docker.
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$ClipName,

    [string]$SourceFile = "",
    [ValidateSet("LIVE", "OFFLINE_BATCH")]
    [string]$Mode = "LIVE",
    [string]$Image = "ai_match_module1_unified:latest",
    [string]$OutSubdir = "unified_live",
    [int]$Imgsz = 1536,
    [int]$KInterval = 3,
    [int]$JerseyStride = 3,
    [int]$MaxFrames = 0,
    [string]$PauseFrames = "",
    [int]$RenderFrames = 0,
    [switch]$OfflineW48,
    [switch]$AdaptiveKeyframe
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DataDir  = Join-Path $RepoRoot "data"
$IoDir    = Join-Path $RepoRoot "io"
$OutHost  = Join-Path $IoDir "$ClipName\$OutSubdir"
New-Item -ItemType Directory -Force $OutHost | Out-Null

# Resolve container source path relative to repo's data/ folder
if (-not $SourceFile) {
    $ContainerSource = "/data/$ClipName/img1"
} elseif ($SourceFile -match "^data[\\/](.+)$") {
    $rel = $Matches[1] -replace "\\", "/"
    $ContainerSource = "/data/$rel"
} else {
    $ContainerSource = "/data/$SourceFile"
}

$OutDirC = "/io/$ClipName/$OutSubdir"
$pyArgs = @(
    "python", "/app/unified_engine/module1_unified.py",
    "--source", $ContainerSource,
    "--out-dir", $OutDirC,
    "--mode", $Mode,
    "--imgsz", "$Imgsz",
    "--k-interval", "$KInterval",
    "--jersey-stride", "$JerseyStride"
)
if ($OfflineW48)       { $pyArgs += @("--offline-w48") }
if ($AdaptiveKeyframe) { $pyArgs += @("--adaptive-keyframe") }
if ($MaxFrames -gt 0)  { $pyArgs += @("--max-frames", "$MaxFrames") }
if ($PauseFrames)      { $pyArgs += @("--pause-frames", $PauseFrames) }
if ($RenderFrames -gt 0) {
    $pyArgs += @("--render-video", "$OutDirC/unified_live_demo.mp4", "--render-frames", "$RenderFrames")
}

# Build portable volume mounts (live code + external Hugging Face weights if present)
$vols = @(
    "-v", "$($RepoRoot)\part3:/workspace",
    "-v", "$($RepoRoot)\weights\part3:/workspace/weights:ro",
    "-v", "$($RepoRoot)\detector_service\src:/app/football_m1/src:ro",
    "-v", "$($RepoRoot)\tracker_service:/app/tracker_service:ro",
    "-v", "$($RepoRoot)\unified_engine:/app/unified_engine:ro",
    "-v", "$($IoDir):/io",
    "-v", "$($DataDir):/data:ro"
)
$trackerCkptHost = Join-Path $RepoRoot "weights\tracker"
if ((Get-ChildItem $trackerCkptHost -File -Exclude ".gitkeep" -ErrorAction SilentlyContinue).Count -gt 0) {
    $vols += @("-v", "$($trackerCkptHost):/app/tracker_service/checkpoints/osnet_soccernet:ro")
}
$detWeightsHost = Join-Path $RepoRoot "weights\detector"
if ((Get-ChildItem $detWeightsHost -File -Exclude ".gitkeep" -ErrorAction SilentlyContinue).Count -gt 0) {
    $vols += @("-v", "$($detWeightsHost):/app/models:ro")
}

Write-Host "=== UNIFIED MODULE 1 ($Mode): $ClipName -> $OutHost ===" -ForegroundColor Cyan
docker run --rm --gpus all --shm-size=2gb @vols $Image @pyArgs
if ($LASTEXITCODE -ne 0) {
    throw "Unified Module 1 run failed with exit code $LASTEXITCODE"
}
