param(
    [string]$RepoId = "",
    [switch]$SkipW48,
    [switch]$SkipVideo,
    [string]$Image = "ai_match_module1_unified:latest"
)
$ErrorActionPreference = "Stop"
if (-not $env:HF_TOKEN) {
    throw "Set `$env:HF_TOKEN first before running this script."
}
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$extra = @()
if ($RepoId)    { $extra += @("--repo-id", $RepoId) }
if ($SkipW48)   { $extra += @("--skip-w48") }
if ($SkipVideo) { $extra += @("--skip-video") }
docker run --rm -e HF_TOKEN=$env:HF_TOKEN -e HF_HUB_DISABLE_XET=1 -v "$($RepoRoot):/repo" $Image python /repo/scripts/upload_assets_hf.py --repo-root /repo @extra
