"""Phase 2 Production CLI: Two-Stage Zero-Redundant-GPU Part 3 Runner on INTERFACES.md tracks.json.

Subcommands:
  1) run      : Single GPU pass over (source + tracks.json) -> teams.json + part3_raw.jsonl
  2) finalize : CPU-only (<0.5s) attaches jerseys.json -> c6.jsonl, module3.jsonl,
                sngamestate.json (w/ exact Labels-GameState image_id), and optional tactical MP4.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ai_match_module1.contracts import (
    ClusteredEntity,
    FrameTacticalOutput,
    PitchCalibrationResult,
    to_module3_tactical_payload,
    to_sngamestate_frame_dict,
    to_stage5_contract_c6,
)
from ai_match_module1.homography_smoother import smooth_sequence_zero_phase
from ai_match_module1.io_adapters import (
    TracksJsonClipReader,
    attach_jerseys_to_tactical,
    export_teams_json,
    load_jerseys_json,
)
from ai_match_module1.pipeline import Module1Part3Pipeline, PipelineConfig
from ai_match_module1.tactical_mapper import TacticalMapper2D, TacticalMapperConfig
from ai_match_module1.visualizer import TacticalVisualizer


def cmd_run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reader = TracksJsonClipReader(
        source_path=args.source,
        tracks_json_path=args.tracks,
        labels_json_path=args.labels_json or None,
        accept_interpolated_ball=args.accept_interpolated_ball,
    )
    pipe = Module1Part3Pipeline(
        PipelineConfig(
            mode=args.mode,
            weights_dir=args.weights_dir,
            use_gpu=not args.cpu,
            fps=reader.fps,
            trust_upstream_role=args.trust_upstream_role,
            live_keyframe_interval=args.k_interval,
            offline_use_w48=not args.offline_w32,
            # NEVER enable sequential W48 reloading across multi-frame clips!
            sequential_w48_vram_saving=False,
        )
    )

    per_frame_entities: list[list[ClusteredEntity]] = []
    per_frame_records: list[dict[str, Any]] = []
    track_pitch_x: dict[int, list[float]] = defaultdict(list)

    # For optional OFFLINE_EVAL A6 zero-phase SL(3) pass
    raw_hs: list[np.ndarray] = []
    calib_results: list[PitchCalibrationResult] = []
    calib_statuses: list[Any] = []
    cut_flags: list[bool] = []

    latencies_ms: list[float] = []
    t0_wall = time.perf_counter()

    max_f = args.max_frames if args.max_frames > 0 else None
    for fr in reader.iter_frames_async(start_idx=0, max_frames=max_f, load_images=True, prefetch_size=2):
        assert fr.frame_bgr is not None
        art = pipe.process_frame(
            frame_bgr=fr.frame_bgr,
            tracks=fr.tracks,
            match_id=fr.clip_name,
            frame_id=fr.frame_idx,
            timestamp_ms=fr.timestamp_ms,
        )
        latencies_ms.append(art.latency_ms)
        per_frame_entities.append(art.entities)
        for a in art.tactical.actors_2d:
            track_pitch_x[int(a.global_track_id)].append(float(a.pitch_x_meters))

        raw_hs.append(np.asarray(art.calibration.homography_img_to_pitch, dtype=np.float64))
        calib_results.append(art.calibration)
        calib_statuses.append(art.calibration.calibration_status)
        cut_flags.append(art.smoother_info.cut_detected)

        per_frame_records.append(
            {
                "frame_1based": fr.frame_1based,
                "image_id": fr.image_id,
                "tactical": art.tactical,
                "calib_status": art.calibration.calibration_status,
                "reproj_px": float(art.calibration.reprojection_error_pixels),
                "coasting_frames": int(art.calibration.coasting_frames),
                "latency_ms": round(float(art.latency_ms), 2),
            }
        )

    # Clip-wide side & GK team finalization (eliminates warmup-frame GK team flips in teams.json!)
    final_side_map = pipe.team_classifier.finalize_sides_offline(per_frame_entities, image_width=reader.width)

    # Propagate finalized side_label & GK team_id onto cached tactical actors
    for ents, rec in zip(per_frame_entities, per_frame_records):
        ent_by_tid = {e.global_track_id: e for e in ents if e.role != "ball"}
        tac: FrameTacticalOutput = rec["tactical"]
        for actor in tac.actors_2d:
            e = ent_by_tid.get(actor.global_track_id)
            if e is not None:
                if e.team_id in ("team_A", "team_B", "neutral"):
                    actor.team_id = e.team_id  # type: ignore[assignment]
                actor.side_label = e.side_label

    # In OFFLINE_EVAL, apply A6 non-causal zero-phase forward-backward SL(3) smoothing
    # AND re-project all 2D actors/ball/formations cleanly onto H_zp.
    if args.mode == "OFFLINE_EVAL" and len(raw_hs) > 1:
        zp_hs = smooth_sequence_zero_phase(
            raw_hs,
            image_width=reader.width,
            image_height=reader.height,
            calib_statuses=calib_statuses,
            cut_flags=cut_flags,
        )
        zp_mapper = TacticalMapper2D(TacticalMapperConfig(fps=reader.fps))
        for ents, h_zp, c_res, is_cut, rec in zip(
            per_frame_entities, zp_hs, calib_results, cut_flags, per_frame_records
        ):
            old_tac: FrameTacticalOutput = rec["tactical"]
            rec["tactical"] = zp_mapper.map_frame(
                match_id=old_tac.match_id,
                frame_id=old_tac.frame_id,
                timestamp_ms=old_tac.timestamp_ms,
                entities=ents,
                smoothed_h_img_to_pitch=h_zp,
                calib_result=c_res,
                image_width=reader.width,
                image_height=reader.height,
                mode="OFFLINE_EVAL",
                cut_detected=is_cut,
            )

    teams_path = out_dir / "teams.json"
    teams_payload = export_teams_json(
        video_name=reader.clip_name,
        per_frame_entities=per_frame_entities,
        out_path=teams_path,
        final_side_map=final_side_map,
        track_pitch_x=track_pitch_x,
    )

    raw_path = out_dir / "part3_raw.jsonl"
    with raw_path.open("w", encoding="utf-8") as fh:
        for rec in per_frame_records:
            line_obj = {
                "frame_1based": rec["frame_1based"],
                "image_id": rec["image_id"],
                "calib_status": rec["calib_status"],
                "reproj_px": rec["reproj_px"],
                "coasting_frames": rec["coasting_frames"],
                "latency_ms": rec["latency_ms"],
                "tactical": rec["tactical"].model_dump(),
            }
            fh.write(json.dumps(line_obj) + "\n")

    dt_wall = time.perf_counter() - t0_wall
    steady = latencies_ms[1:] if len(latencies_ms) > 1 else latencies_ms
    avg_ms = float(np.mean(steady)) if steady else 0.0
    t_counts = {0: 0, 1: 0, -1: 0}
    for v in teams_payload["teams"].values():
        t_counts[int(v["team"])] = t_counts.get(int(v["team"]), 0) + 1

    print(
        f"[PART3_RUN] mode={args.mode} frames={len(per_frame_records)} | "
        f"proc={avg_ms:.1f} ms/f ({1000.0/max(avg_ms,1e-3):.1f} FPS) | wall={dt_wall:.1f}s | "
        f"teams(0/1/-1)={t_counts[0]}/{t_counts[1]}/{t_counts[-1]} | side_map={final_side_map} | "
        f"wrote {teams_path.name} & {raw_path.name}",
        flush=True,
    )


def cmd_finalize(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jerseys_map: dict[int, tuple[int, float]] = {}
    if args.jerseys and Path(args.jerseys).is_file():
        jerseys_map = load_jerseys_json(args.jerseys)

    c6_path = out_dir / "c6.jsonl"
    m3_path = out_dir / "module3.jsonl"
    sngs_path = out_dir / "sngamestate.json"

    records: list[dict[str, Any]] = []
    sngs_predictions: list[dict[str, Any]] = []
    jersey_attached_actors = 0
    total_actors = 0

    with (
        Path(args.raw).open("r", encoding="utf-8") as fin,
        c6_path.open("w", encoding="utf-8") as f_c6,
        m3_path.open("w", encoding="utf-8") as f_m3,
    ):
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            tac = FrameTacticalOutput.model_validate(rec["tactical"])
            attach_jerseys_to_tactical(tac, jerseys_map)
            for a in tac.actors_2d:
                total_actors += 1
                if a.jersey_number is not None:
                    jersey_attached_actors += 1

            f_c6.write(json.dumps(to_stage5_contract_c6(tac)) + "\n")
            f_m3.write(json.dumps(to_module3_tactical_payload(tac)) + "\n")
            sngs_predictions.extend(to_sngamestate_frame_dict(tac, image_id=str(rec["image_id"])))
            records.append(
                {
                    "frame_1based": int(rec["frame_1based"]),
                    "tactical": tac,
                    "calib_status": rec["calib_status"],
                    "reproj_px": float(rec["reproj_px"]),
                    "coasting_frames": int(rec["coasting_frames"]),
                    "latency_ms": float(rec["latency_ms"]),
                }
            )

    sngs_path.write_text(json.dumps({"predictions": sngs_predictions}), encoding="utf-8")
    dt_json = time.perf_counter() - t0
    print(
        f"[PART3_FINALIZE] frames={len(records)} | jerseys_loaded={len(jerseys_map)} tracks "
        f"({jersey_attached_actors}/{total_actors} actor-frames tagged) | "
        f"sngamestate_preds={len(sngs_predictions)} | json_time={dt_json:.2f}s",
        flush=True,
    )

    # Optional full broadcast + FIFA wireframe + #10 jersey badges + 2D radar video render
    if args.render_video and args.source:
        t_v0 = time.perf_counter()
        src = Path(args.source)
        vis = TacticalVisualizer()
        rec_by_f1 = {r["frame_1based"]: r for r in records}
        max_render = args.render_frames if args.render_frames > 0 else len(records)

        out_mp4 = Path(args.render_video)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        writer: cv2.VideoWriter | None = None
        rendered = 0

        def _frame_iter():
            if src.is_dir():
                exts = {".jpg", ".jpeg", ".png", ".bmp"}
                for i, fp in enumerate(sorted(f for f in src.iterdir() if f.suffix.lower() in exts), start=1):
                    if i > max_render:
                        break
                    yield i, cv2.imread(str(fp), cv2.IMREAD_COLOR)
            else:
                cap = cv2.VideoCapture(str(src))
                try:
                    i = 0
                    while i < max_render:
                        ok, fr = cap.read()
                        if not ok:
                            break
                        i += 1
                        yield i, fr
                finally:
                    cap.release()

        try:
            for f1, frame_bgr in _frame_iter():
                if frame_bgr is None or f1 not in rec_by_f1:
                    continue
                r = rec_by_f1[f1]
                calib_stub = PitchCalibrationResult(
                    calibration_status=r["calib_status"],
                    reprojection_error_pixels=r["reproj_px"],
                    homography_img_to_pitch=r["tactical"].smoothed_homography_img_to_pitch,
                    coasting_frames=r["coasting_frames"],
                )
                fps_est = 1000.0 / max(r["latency_ms"], 1.0)
                if args.render_layout == "dashboard":
                    out_frame = vis.render_coach_dashboard(
                        frame_bgr, r["tactical"], calib=calib_stub, fps=fps_est, out_w=1920, out_h=720
                    )
                else:
                    out_frame = vis.render_broadcast_overlay(
                        frame_bgr, r["tactical"], calib=calib_stub, fps=fps_est, embed_radar_pip=True
                    )
                if writer is None:
                    oh, ow = out_frame.shape[:2]
                    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (ow, oh))
                writer.write(out_frame)
                rendered += 1
        finally:
            if writer is not None:
                writer.release()
        print(
            f"[PART3_RENDER] rendered {rendered} frames -> {out_mp4} ({out_mp4.stat().st_size/1048576:.2f} MB) in {time.perf_counter()-t_v0:.1f}s",
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Two-stage zero-redundant-GPU Part 3 runner on tracks.json.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Single GPU pass: tracks.json -> teams.json + part3_raw.jsonl.")
    p_run.add_argument("--source", required=True, help="Video file (.mp4) or image directory (img1/).")
    p_run.add_argument("--tracks", required=True, help="INTERFACES.md tracks.json path.")
    p_run.add_argument("--out-dir", required=True, help="Output directory for teams.json & part3_raw.jsonl.")
    p_run.add_argument("--labels-json", default="", help="Optional Labels-GameState.json for exact SN-GSR image_id.")
    p_run.add_argument("--weights-dir", default="/workspace/weights")
    p_run.add_argument("--mode", choices=("LIVE", "OFFLINE_EVAL", "PAUSED_REFINED"), default="LIVE")
    p_run.add_argument("--k-interval", type=int, default=3)
    p_run.add_argument("--trust-upstream-role", action="store_true", default=False)
    p_run.add_argument("--offline-w32", action="store_true", default=False)
    p_run.add_argument("--accept-interpolated-ball", action="store_true", default=False)
    p_run.add_argument("--cpu", action="store_true", default=False)
    p_run.add_argument("--max-frames", type=int, default=0)

    p_fin = sub.add_parser("finalize", help="CPU-only: attach jerseys.json -> c6/module3/sngamestate + optional MP4.")
    p_fin.add_argument("--raw", required=True, help="Path to part3_raw.jsonl from `run`.")
    p_fin.add_argument("--jerseys", default="", help="Optional path to PARSeq jerseys.json.")
    p_fin.add_argument("--out-dir", required=True, help="Output directory for c6.jsonl, module3.jsonl, sngamestate.json.")
    p_fin.add_argument("--source", default="", help="Video or img1/ dir (required only with --render-video).")
    p_fin.add_argument("--render-video", default="", help="Optional MP4 path to render full broadcast + 2D radar video.")
    p_fin.add_argument("--render-frames", type=int, default=250)
    p_fin.add_argument("--render-layout", choices=("dashboard", "pip"), default="dashboard")
    p_fin.add_argument("--fps", type=float, default=25.0)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "run":
        cmd_run(args)
    else:
        cmd_finalize(args)


if __name__ == "__main__":
    main()
