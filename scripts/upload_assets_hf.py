"""Upload Module 1 runtime weights (~499 MB) & 1-min sample clip (~39 MB) to Hugging Face Hub.

Usage (inside Docker — zero host pip installs needed):
    docker run --rm -e HF_TOKEN=<your_write_token> \
      -v "<repo>:/repo" ai_match_module1_unified:latest \
      python /repo/scripts/upload_assets_hf.py --repo-id <hf_user>/ai-match-coach-module1-weights
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    p = argparse.ArgumentParser(description="Upload Module 1 weights and sample clip to Hugging Face Hub.")
    p.add_argument("--repo-id", required=True, help="HF repo id, e.g. username/ai-match-coach-module1-weights")
    p.add_argument("--repo-root", default="/repo", help="Path to repo root containing weights/ and data/")
    p.add_argument("--public", action="store_true", help="Make repo public (default: private)")
    args = p.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("ERROR: Set HF_TOKEN environment variable with a Hugging Face Write token.")

    root = Path(args.repo_root)
    weights_dir = root / "weights"
    sample_mp4 = root / "data" / "OOD_02_LaLiga_RealMadrid_Malaga.mp4"

    api = HfApi(token=token)
    print(f"[HF] Ensuring model repo '{args.repo_id}' (private={not args.public}) ...", flush=True)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)

    print(f"[HF] Uploading weights/ from {weights_dir} ...", flush=True)
    api.upload_folder(
        folder_path=str(weights_dir),
        path_in_repo="weights",
        repo_id=args.repo_id,
        repo_type="model",
        ignore_patterns=[".gitkeep", "**/__pycache__/**"],
        commit_message="Upload Module 1 runtime weights (YOLO26s, PARSeq, OSNet, PRTReID, HRNetV2 W32/W48)",
    )

    if sample_mp4.is_file():
        print(f"[HF] Uploading sample clip {sample_mp4.name} ...", flush=True)
        api.upload_file(
            path_or_fileobj=str(sample_mp4),
            path_in_repo=f"data/{sample_mp4.name}",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload 1-min OOD_02 Real Madrid vs Malaga sample test clip",
        )

    print(f"[HF] DONE! View at: https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
