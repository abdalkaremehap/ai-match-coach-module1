#!/usr/bin/env bash
# Portable Linux / macOS / RunPod / Vast.ai Launcher for AI Match Coach Module 1
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <clip_name> [source_rel_under_data] [LIVE|OFFLINE_BATCH] [render_frames] [image]"
  echo "Example: $0 MyMatch MyMatch.mp4 LIVE 1500"
  exit 1
fi

CLIP_NAME="$1"
SOURCE_REL="${2:-${CLIP_NAME}/img1}"
MODE="${3:-LIVE}"
RENDER_FRAMES="${4:-0}"
IMAGE="${5:-ai_match_module1_unified:latest}"
OUT_SUBDIR="${OUT_SUBDIR:-unified_live}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SOURCE_REL="${SOURCE_REL#data/}"

OUT_HOST="${REPO_ROOT}/io/${CLIP_NAME}/${OUT_SUBDIR}"
mkdir -p "${OUT_HOST}"

VOLS=(
  -v "${REPO_ROOT}/part3:/workspace"
  -v "${REPO_ROOT}/weights/part3:/workspace/weights:ro"
  -v "${REPO_ROOT}/detector_service/src:/app/football_m1/src:ro"
  -v "${REPO_ROOT}/tracker_service:/app/tracker_service:ro"
  -v "${REPO_ROOT}/unified_engine:/app/unified_engine:ro"
  -v "${REPO_ROOT}/io:/io"
  -v "${REPO_ROOT}/data:/data:ro"
)

if compgen -G "${REPO_ROOT}/weights/tracker/*.pth" >/dev/null || compgen -G "${REPO_ROOT}/weights/tracker/*.onnx" >/dev/null; then
  VOLS+=(-v "${REPO_ROOT}/weights/tracker:/app/tracker_service/checkpoints/osnet_soccernet:ro")
fi
if compgen -G "${REPO_ROOT}/weights/detector/*.pt" >/dev/null; then
  VOLS+=(-v "${REPO_ROOT}/weights/detector:/app/models:ro")
fi

EXTRA_ARGS=()
if [[ "${RENDER_FRAMES}" -gt 0 ]]; then
  EXTRA_ARGS+=(--render-video "/io/${CLIP_NAME}/${OUT_SUBDIR}/unified_live_demo.mp4" --render-frames "${RENDER_FRAMES}")
fi

echo "=== UNIFIED MODULE 1 (${MODE}): ${CLIP_NAME} -> ${OUT_HOST} ==="
docker run --rm --gpus all --shm-size=2gb "${VOLS[@]}" "${IMAGE}" \
  python /app/unified_engine/module1_unified.py \
  --source "/data/${SOURCE_REL}" \
  --out-dir "/io/${CLIP_NAME}/${OUT_SUBDIR}" \
  --mode "${MODE}" \
  "${EXTRA_ARGS[@]}"
