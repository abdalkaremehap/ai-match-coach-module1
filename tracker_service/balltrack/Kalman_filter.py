import os, re, shutil, sys, zlib
from pathlib import Path
import cv2
import numpy as np

# =====================  CONFIG  (portable env defaults)  =====================
DATASET_DIR = os.environ.get("DATA_DIR", "/data/soccernet")
TRACKEVAL_DIR = os.environ.get("TRACKEVAL_DIR", "/opt/TrackEval")
WORK_DIR = os.environ.get("BALL_WORK_DIR", "ball_eval_work")

SINGLE_BALL_ID = True  # True: single ID; False: new ID after each re-acquire
SEQ_LIMIT = None
JITTER_PX = 2.0
MAX_INTERP_GAP = 15
# ============================================================================

SETTINGS = [  # (name, miss rate, false-positive rate)
    ("oracle", 0.0, 0.0),
    ("miss20", 0.2, 0.0),
    ("miss40", 0.4, 0.0),
    ("miss60", 0.6, 0.0),
    ("miss30_fp30", 0.3, 0.3),
]


# ---------- 1. Load ball GT ----------
def load_ball_gt(seq_dir):
  seq_dir = Path(seq_dir)
  ini = (seq_dir / "gameinfo.ini").read_text()
  m = re.search(r"trackletID_(\d+)\s*=\s*ball", ini)
  if m is None:
    raise ValueError("no ball tracklet in gameinfo.ini")
  ball_id = int(m.group(1))
  cols = ["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]
  df = pd.read_csv(seq_dir / "gt" / "gt.txt", header=None, names=cols)
  n_frames = int(df.frame.max())
  b = df[(df.id == ball_id) & (df.conf != 0)]
  gt = {int(r.frame): (r.x + r.w / 2, r.y + r.h / 2) for r in b.itertuples()}
  gt_wh = {int(r.frame): (r.w, r.h) for r in b.itertuples()}
  return gt, n_frames, gt_wh


# ---------- 2. Candidate sources ----------
rng = np.random.default_rng(0)


def oracle(gt, gt_wh, n_frames):
  return {
      f: ([(*gt[f], 1.0, *gt_wh[f])] if f in gt else [])
      for f in range(1, n_frames + 1)
  }


def corrupt(
    gt,
    gt_wh,
    n_frames,
    miss=0.3,
    jitter=2.0,
    fp=0.2,
    wh=(1920, 1080),
    blackouts=True,
):
  mw = float(np.mean([w for w, _ in gt_wh.values()]))
  mh = float(np.mean([h for _, h in gt_wh.values()]))
  out, black = {}, 0
  for f in range(1, n_frames + 1):
    c = []
    if blackouts and black == 0 and rng.random() < 0.01:
      black = int(rng.integers(5, 25))
    if black > 0:
      black -= 1
    elif f in gt and rng.random() > miss:
      x, y = np.array(gt[f]) + rng.normal(0, jitter, 2)
      c.append((x, y, rng.uniform(0.3, 0.9), *gt_wh[f]))
    if rng.random() < fp:
      c.append((
          rng.uniform(0, wh[0]),
          rng.uniform(0, wh[1]),
          rng.uniform(0.1, 0.5),
          mw,
          mh,
      ))
    out[f] = c
  return out


# ---------- 3. Ball tracker (Hardened Phase 1: conf gates + CMC + real conf preserved) ----------
class BallTracker:

  def __init__(
      self,
      gate=80,
      grow=15,
      max_miss=10,
      max_speed=150,
      init_conf=0.35,
      match_conf=0.15,
      img_w=1920,
      fps=25.0,
      max_miss_sec=None,
  ):
    self.kf = cv2.KalmanFilter(4, 2)
    self.kf.transitionMatrix = np.array(
        [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
    )
    self.kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
    self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
    self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
    # A7/A9: Resolution- and FPS-normalize pixel gates relative to canonical 1920px @ 25fps
    res_scale = max(0.35, float(img_w) / 1920.0)
    fps_scale = 25.0 / max(float(fps), 1.0)
    self.gate = float(gate) * res_scale * fps_scale
    self.grow = float(grow) * res_scale * fps_scale
    self.max_speed = float(max_speed) * res_scale * fps_scale
    self.max_miss = (
        max(1, int(round(float(max_miss_sec) * float(fps))))
        if max_miss_sec is not None
        else max(1, int(round(float(max_miss) * (float(fps) / 25.0))))
    )
    self.init_conf = float(init_conf)
    self.match_conf = float(match_conf)
    self.init, self.missed = False, 0
    self.track_id = 0
    self.w = self.h = 10.0 * res_scale

  def step(self, cands, cmc_matrix=None):
    """Step ball Kalman filter. Returns (x, y, w, h, conf, state, track_id)."""
    if not self.init:
      valid_init = [c for c in cands if c[2] >= self.init_conf]
      if not valid_init:
        return None, None, None, None, 0.0, "lost", self.track_id
      x, y, conf, w, h = max(valid_init, key=lambda c: c[2])
      self.kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
      self.init, self.w, self.h = True, float(w), float(h)
      self.missed = 0
      self.track_id += 1
      return float(x), float(y), float(w), float(h), float(conf), "detected", self.track_id

    # Apply camera motion compensation (2x3 affine M from Deep_EIoU) before prediction
    if cmc_matrix is not None:
      M = np.asarray(cmc_matrix, dtype=np.float32)
      if M.shape == (2, 3) and not np.allclose(M, np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)):
        sx = float(self.kf.statePost[0, 0])
        sy = float(self.kf.statePost[1, 0])
        self.kf.statePost[0, 0] = M[0, 0] * sx + M[0, 1] * sy + M[0, 2]
        self.kf.statePost[1, 0] = M[1, 0] * sx + M[1, 1] * sy + M[1, 2]

    px, py = self.kf.predict()[:2].ravel()
    px, py = float(px), float(py)
    gate = min(self.gate + self.grow * self.missed, self.max_speed * 3)
    best = None
    for x, y, conf, w, h in cands:
      if conf < self.match_conf:
        continue
      d = float(np.hypot(x - px, y - py))
      if d < gate:
        s = float(conf) - 0.005 * d
        if best is None or s > best[0]:
          best = (s, float(x), float(y), float(conf), float(w), float(h))
    if best:
      _, x, y, conf, w, h = best
      self.kf.correct(np.array([[x], [y]], np.float32))
      self.missed, self.w, self.h = 0, w, h
      return x, y, w, h, conf, "detected", self.track_id
    self.missed += 1
    if self.missed > self.max_miss:
      self.init = False
      return None, None, None, None, 0.0, "lost", self.track_id
    return px, py, self.w, self.h, 0.0, "predicted", self.track_id


def run_tracker(cands, n_frames, **kw):
  t = BallTracker(**kw)
  return {f: t.step(cands[f]) for f in range(1, n_frames + 1)}


# ---------- 3b. Ball interpolation across short detection gaps ----------
def interpolate_ball_outputs(out, max_gap=15):
  """
    Linearly interpolate missing frames between consecutive "detected" outputs
    when the gap is <= `max_gap` frames.
    Returns a dict {frame: (x, y, w, h, conf, state, tid)}.
    """
  anchors = [
      (f, out[f]) for f in sorted(out) if out[f][5] == "detected"
  ]
  if not anchors:
    return {}

  filled = {}
  for f0, v0 in anchors:
    filled[f0] = v0

  for i in range(len(anchors) - 1):
    f0, (x0, y0, w0, h0, c0, _, tid0) = anchors[i]
    f1, (x1, y1, w1, h1, c1, _, tid1) = anchors[i + 1]
    gap = f1 - f0 - 1
    if 0 < gap <= max_gap:
      tid_interp = tid0 if SINGLE_BALL_ID or tid0 == tid1 else tid1
      for mf in range(f0 + 1, f1):
        alpha = (mf - f0) / float(f1 - f0)
        ix = (1.0 - alpha) * x0 + alpha * x1
        iy = (1.0 - alpha) * y0 + alpha * y1
        iw = (1.0 - alpha) * w0 + alpha * w1
        ih = (1.0 - alpha) * h0 + alpha * h1
        ic = (1.0 - alpha) * c0 + alpha * c1
        filled[mf] = (ix, iy, iw, ih, ic, "interpolated", tid_interp)

  return dict(sorted(filled.items()))


# ---------- 4. MOT-format writers ----------
def write_gt(path, gt, gt_wh):
  path.parent.mkdir(parents=True, exist_ok=True)
  with open(path, "w") as fh:
    for f in sorted(gt):
      (cx, cy), (w, h) = gt[f], gt_wh[f]
      fh.write(
          f"{f},1,{cx - w/2:.2f},{cy - h/2:.2f},{w:.2f},{h:.2f},1,1,1\n"
      )


def write_tracker_interp(path, out, max_gap=15):
  path.parent.mkdir(parents=True, exist_ok=True)
  rows_src = interpolate_ball_outputs(out, max_gap=max_gap)
  with open(path, "w") as fh:
    for f in sorted(rows_src):
      x, y, w, h, state, tid = rows_src[f]
      if state in ("detected", "interpolated"):
        oid = 1 if SINGLE_BALL_ID else tid
        fh.write(
            f"{f},{oid},{x - w/2:.2f},{y - h/2:.2f},{w:.2f},{h:.2f},1,-1,-1,-1\n"
        )


# ---------- 5. Official TrackEval ----------
def run_trackeval(gt_root, trk_root, out_root, seq_info, tracker_names):
  for alias, real in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, alias):
      setattr(np, alias, real)
  sys.path.insert(0, str(Path(TRACKEVAL_DIR)))
  import trackeval

  eval_cfg = trackeval.Evaluator.get_default_eval_config()
  eval_cfg.update(
      USE_PARALLEL=False,
      PRINT_CONFIG=False,
      TIME_PROGRESS=False,
      PRINT_RESULTS=True,
      PRINT_ONLY_COMBINED=True,
      OUTPUT_SUMMARY=True,
      OUTPUT_DETAILED=False,
      PLOT_CURVES=False,
  )
  ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
  ds_cfg.update(
      GT_FOLDER=str(gt_root),
      TRACKERS_FOLDER=str(trk_root),
      OUTPUT_FOLDER=str(out_root),
      TRACKERS_TO_EVAL=tracker_names,
      SEQ_INFO=seq_info,
      SKIP_SPLIT_FOL=True,
      GT_LOC_FORMAT="{gt_folder}/{seq}/gt/gt.txt",
      DO_PREPROC=False,
      PRINT_CONFIG=False,
      CLASSES_TO_EVAL=["pedestrian"],
  )
  metrics_list = [
      trackeval.metrics.HOTA({"PRINT_CONFIG": False}),
      trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
      trackeval.metrics.Identity({"PRINT_CONFIG": False}),
  ]
  evaluator = trackeval.Evaluator(eval_cfg)
  dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
  res, _ = evaluator.evaluate([dataset], metrics_list)
  return res["MotChallenge2DBox"]


def summarise(res, tracker_names):
  rows = []
  for t in tracker_names:
    c = res[t]["COMBINED_SEQ"]["pedestrian"]
    rows.append({
        "setting": t,
        "HOTA": 100 * np.mean(c["HOTA"]["HOTA"]),
        "DetA": 100 * np.mean(c["HOTA"]["DetA"]),
        "AssA": 100 * np.mean(c["HOTA"]["AssA"]),
        "LocA": 100 * np.mean(c["HOTA"]["LocA"]),
        "MOTA": 100 * c["CLEAR"]["MOTA"],
        "MOTP": 100 * c["CLEAR"]["MOTP"],
        "IDF1": 100 * c["Identity"]["IDF1"],
        "IDSW": c["CLEAR"]["IDSW"],
        "Frag": c["CLEAR"]["Frag"],
    })
  return pd.DataFrame(rows).set_index("setting")


def per_sequence(res, tracker_names, seqs):
  rows = []
  for t in tracker_names:
    for s in seqs:
      c = res[t][s]["pedestrian"]
      rows.append({
          "setting": t,
          "seq": s,
          "HOTA": 100 * np.mean(c["HOTA"]["HOTA"]),
          "DetA": 100 * np.mean(c["HOTA"]["DetA"]),
          "AssA": 100 * np.mean(c["HOTA"]["AssA"]),
          "MOTA": 100 * c["CLEAR"]["MOTA"],
          "IDF1": 100 * c["Identity"]["IDF1"],
      })
  return pd.DataFrame(rows)


# ---------- 6. Main ----------
def main():
  global rng
  dataset_dir = Path(DATASET_DIR)
  seq_dirs = sorted(
      p for p in dataset_dir.iterdir() if (p / "gameinfo.ini").exists()
  )
  if SEQ_LIMIT:
    seq_dirs = seq_dirs[:SEQ_LIMIT]
  print(f"{len(seq_dirs)} sequences in {dataset_dir}")

  work = Path(WORK_DIR)
  if work.exists():
    shutil.rmtree(work)
  gt_root, trk_root, out_root = (
      work / "gt",
      work / "trackers",
      work / "results",
  )

  names = [s[0] for s in SETTINGS]
  seq_info, skipped = {}, []
  for sd in seq_dirs:
    try:
      gt, n, gt_wh = load_ball_gt(sd)
    except Exception as e:
      skipped.append((sd.name, str(e)))
      continue
    if not gt:
      skipped.append((sd.name, "no ball frames"))
      continue
    seq_info[sd.name] = n
    write_gt(gt_root / sd.name / "gt" / "gt.txt", gt, gt_wh)
    for name, miss, fp in SETTINGS:
      rng = np.random.default_rng(zlib.crc32(f"{sd.name}/{name}".encode()))
      c = (
          oracle(gt, gt_wh, n)
          if (miss == 0 and fp == 0)
          else corrupt(gt, gt_wh, n, miss=miss, fp=fp, jitter=JITTER_PX)
      )
      tracked_out = run_tracker(c, n)
      write_tracker_interp(
          trk_root / name / "data" / f"{sd.name}.txt",
          tracked_out,
          max_gap=MAX_INTERP_GAP,
      )

  print(f"evaluating {len(seq_info)} sequences, skipped {len(skipped)}")
  for s, why in skipped[:10]:
    print(f"  skipped {s}: {why}")

  res = run_trackeval(gt_root, trk_root, out_root, seq_info, names)

  summary = summarise(res, names)
  print(
      "\n=========== Ball tracker + interpolation (TrackEval, x100) ==========="
  )
  print(summary.round(2).to_string())
  summary.round(3).to_csv(work / "summary.csv")
  per_sequence(res, names, list(seq_info)).round(3).to_csv(
      work / "per_sequence.csv", index=False
  )
  print(f"\nsaved {work / 'summary.csv'} and {work / 'per_sequence.csv'}")


if __name__ == "__main__":
  main()