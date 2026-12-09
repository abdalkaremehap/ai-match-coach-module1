param(
    [string]$Image = "ai_match_module1_unified:latest"
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
docker run --rm --gpus all `
    -v "$($RepoRoot)\part3:/workspace" `
    -v "$($RepoRoot)\weights\part3:/workspace/weights:ro" `
    -v "$($RepoRoot)\data:/workspace/data_mini/valid:ro" `
    -w /workspace -e PYTHONPATH=/workspace/src `
    $Image pytest -q tests/test_stage3_pitch_mapping.py
