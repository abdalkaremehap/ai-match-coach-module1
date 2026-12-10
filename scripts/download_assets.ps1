<#
.SYNOPSIS
  1-Command Teammate Weight & Sample Clip Downloader (runs inside Docker — zero host Python packages needed!).
.EXAMPLE
  $env:HF_TOKEN="hf_your_read_token"
  powershell -ExecutionPolicy Bypass -File .\scripts\download_assets.ps1
#>

param(
    [string]$RepoId = "kimoo933/ai-match-coach-module1-weights",
    [string]$Image = "ai_match_module1_unified:latest"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$envArgs = @("-e", "HF_HUB_DISABLE_XET=1")
if ($env:HF_TOKEN) {
    $envArgs += @("-e", "HF_TOKEN=$($env:HF_TOKEN)")
}

docker run --rm @envArgs `
    -v "$($RepoRoot):/repo" `
    $Image python /repo/scripts/download_assets.py --repo-id $RepoId --repo-root /repo
if ($LASTEXITCODE -ne 0) {
    throw "Hugging Face download failed with exit code $LASTEXITCODE"
}
