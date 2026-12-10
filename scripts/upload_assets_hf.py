"""Resumable single-file-at-a-time uploader for slow Wi-Fi -> Hugging Face Hub.

Uploads smallest files first (1 file at a time, 1 thread -> never starves slow Wi-Fi),
skips files already present on Hugging Face, and prints live MB progress after every file.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "1800")

from huggingface_hub import HfApi


def main() -> None:
    p = argparse.ArgumentParser(description="Upload Module 1 weights & sample clip file-by-file to Hugging Face Hub.")
    p.add_argument("--repo-id", default="", help="HF repo id (auto-detects <username>/ai-match-coach-module1-weights)")
    p.add_argument("--repo-root", default="/repo", help="Path to repo root containing weights/ and data/")
    p.add_argument("--public", action="store_true", help="Make repo public (default: private)")
    p.add_argument("--skip-w48", action="store_true", help="Skip the two 126 MB Dual-W48 teacher ONNX files (saves 252 MB)")
    p.add_argument("--skip-video", action="store_true", help="Skip the 39 MB sample MP4 video")
    args = p.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("ERROR: Set HF_TOKEN environment variable with a Hugging Face Write token.")

    root = Path(args.repo_root)
    api = HfApi(token=token)
    repo_id = args.repo_id.strip() or f"{api.whoami()['name']}/ai-match-coach-module1-weights"

    print(f"[HF] Repo: '{repo_id}' (private={not args.public})", flush=True)
    api.create_repo(repo_id=repo_id, repo_type="model", private=not args.public, exist_ok=True)
    existing = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))

    # Collect all candidate files (weights/ + sample clip), sorted SMALLEST -> LARGEST
    files: list[tuple[Path, str, int]] = []
    for f in sorted((root / "weights").rglob("*")):
        if not f.is_file() or f.name == ".gitkeep" or "__pycache__" in f.parts:
            continue
        if args.skip_w48 and "w48" in f.name.lower():
            continue
        rel = f.relative_to(root).as_posix()
        files.append((f, rel, f.stat().st_size))

    sample_mp4 = root / "data" / "OOD_02_LaLiga_RealMadrid_Malaga.mp4"
    if sample_mp4.is_file() and not args.skip_video:
        files.append((sample_mp4, f"data/{sample_mp4.name}", sample_mp4.stat().st_size))

    files.sort(key=lambda x: x[2])
    tot_mb = sum(sz for _, _, sz in files) / (1024 * 1024)
    done_mb = 0.0

    print(f"[HF] {len(files)} files queued ({tot_mb:.1f} MB total). Uploading 1 file at a time (resumable):", flush=True)
    for idx, (local_p, rel_p, sz) in enumerate(files, 1):
        mb = sz / (1024 * 1024)
        if rel_p in existing:
            done_mb += mb
            print(f"  [{idx:2d}/{len(files)}] SKIP (already on HF): {rel_p} ({mb:.1f} MB) | {done_mb:.1f}/{tot_mb:.1f} MB", flush=True)
            continue
        print(f"  [{idx:2d}/{len(files)}] Uploading {rel_p} ({mb:.1f} MB) ...", flush=True)
        t0 = time.perf_counter()
        max_retries = 12
        for attempt in range(1, max_retries + 1):
            try:
                api.upload_file(
                    path_or_fileobj=str(local_p),
                    path_in_repo=rel_p,
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message=f"Upload {rel_p}",
                )
                break
            except Exception as exc:
                if attempt == max_retries:
                    raise
                wait_s = min(60, 10 * attempt)
                print(
                    f"    [WARN] Wi-Fi drop on attempt {attempt}/{max_retries} ({type(exc).__name__}). Retrying in {wait_s}s ...",
                    flush=True,
                )
                time.sleep(wait_s)
        dt = time.perf_counter() - t0
        done_mb += mb
        spd = (sz / 1024.0) / max(dt, 0.1)
        print(f"  -> DONE {rel_p} in {dt:.0f}s ({spd:.0f} KB/s) | Total: {done_mb:.1f}/{tot_mb:.1f} MB ({100*done_mb/max(tot_mb,0.1):.0f}%)", flush=True)

    print(f"\n[HF] ALL DONE! View at: https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
