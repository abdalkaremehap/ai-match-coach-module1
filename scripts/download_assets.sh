#!/usr/bin/env bash
# 1-Command Linux / macOS / RunPod / Vast.ai Weight & Sample Clip Downloader
set -euo pipefail

REPO_ID="${1:-kimoo933/ai-match-coach-module1-weights}"
IMAGE="${2:-ai_match_module1_unified:latest}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENV_ARGS=(-e HF_HUB_DISABLE_XET=1)
if [[ -n "${HF_TOKEN:-}" ]]; then
  ENV_ARGS+=(-e "HF_TOKEN=${HF_TOKEN}")
fi

docker run --rm "${ENV_ARGS[@]}" \
  -v "${REPO_ROOT}:/repo" \
  "${IMAGE}" python /repo/scripts/download_assets.py --repo-id "${REPO_ID}" --repo-root /repo
