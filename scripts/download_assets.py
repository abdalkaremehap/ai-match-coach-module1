"""Download Module 1 runtime weights & sample clip from Hugging Face Hub into weights/ and data/.

Usage:
    python scripts/download_assets.py --repo-id <hf_user>/ai-match-coach-module1-weights
    (Set HF_TOKEN env var for private repos.)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download


def main() -> None:
    p = argparse.ArgumentParser(description="Download Module 1 weights & sample clip from Hugging Face Hub.")
    p.add_argument("--repo-id", default="kimoo933/ai-match-coach-module1-weights", help="HF repo id")
    p.add_argument("--repo-root", default="", help="Target repo root (defaults to parent of scripts/)")
    args = p.parse_args()

    repo_root = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent
    token = os.environ.get("HF_TOKEN") or True  # Uses HF_TOKEN if set, else cached HF login

    print(f"[HF] Downloading '{args.repo_id}' -> {repo_root} ...", flush=True)
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="model",
        local_dir=str(repo_root),
        token=token,
        allow_patterns=["weights/**", "data/**"],
    )
    print("[HF] DONE! Weights & sample clip are ready in weights/ and data/.", flush=True)


if __name__ == "__main__":
    main()
