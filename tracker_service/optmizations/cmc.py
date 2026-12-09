import cv2
import numpy as np


class SoccerNetConditionalCMC:

  def __init__(
      self,
      downscale=4,
      max_trans_ratio=0.15,
      scale_bounds=(0.90, 1.10),
      max_fallback_frames=3,
  ):
    self.ds = downscale
    self.max_trans_ratio = max_trans_ratio
    self.scale_bounds = scale_bounds
    self.max_fallback_frames = max_fallback_frames

    self.orb = cv2.ORB_create(nfeatures=1500)
    self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    self.prev_kp = None
    self.prev_des = None
    self.last_valid_M = np.eye(2, 3, dtype=np.float32)
    self.unreliable_streak = 0

  def _build_bg_mask(self, h, w, oracle_boxes_tlbr, pad=8, pitch_mask_small=None):
    """Build downscaled background mask directly at (h//ds, w//ds), intersecting optional pitch polygon."""
    w_ds, h_ds = w // self.ds, h // self.ds
    if pitch_mask_small is not None and pitch_mask_small.shape[:2] == (h_ds, w_ds):
      mask = pitch_mask_small.copy()
    else:
      mask = np.full((h_ds, w_ds), 255, dtype=np.uint8)
    inv_ds = 1.0 / float(self.ds)
    pad_ds = max(1, int(round(pad * inv_ds)))
    if oracle_boxes_tlbr is not None and len(oracle_boxes_tlbr) > 0:
      for l, t, r, b in oracle_boxes_tlbr:
        y1 = max(0, int(t * inv_ds) - pad_ds)
        x1 = max(0, int(l * inv_ds) - pad_ds)
        y2 = min(h_ds, int(b * inv_ds) + pad_ds + 1)
        x2 = min(w_ds, int(r * inv_ds) + pad_ds + 1)
        mask[y1:y2, x1:x2] = 0
    return mask

  def _is_reliable(self, M, w_ds, h_ds):
    if M is None:
      return False
    sx = np.hypot(M[0, 0], M[1, 0])
    sy = np.hypot(M[0, 1], M[1, 1])
    if not (
        self.scale_bounds[0] <= sx <= self.scale_bounds[1]
        and self.scale_bounds[0] <= sy <= self.scale_bounds[1]
    ):
      return False
    if (
        abs(M[0, 2]) > self.max_trans_ratio * w_ds
        or abs(M[1, 2]) > self.max_trans_ratio * h_ds
    ):
      return False
    return True

  def update(self, frame_bgr, oracle_boxes_tlbr=None, gray_small=None, pitch_mask_small=None):
    h, w = frame_bgr.shape[:2]
    w_ds, h_ds = w // self.ds, h // self.ds

    if gray_small is not None and gray_small.shape[:2] == (h_ds, w_ds):
      gray = gray_small
    else:
      small = cv2.resize(frame_bgr, (w_ds, h_ds), interpolation=cv2.INTER_AREA)
      gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bg_mask = self._build_bg_mask(h, w, oracle_boxes_tlbr, pitch_mask_small=pitch_mask_small)

    kp, des = self.orb.detectAndCompute(gray, bg_mask)
    if pitch_mask_small is not None and (des is None or len(kp) < 40):
      bg_mask = self._build_bg_mask(h, w, oracle_boxes_tlbr, pitch_mask_small=None)
      kp, des = self.orb.detectAndCompute(gray, bg_mask)

    if self.prev_des is None or des is None or len(kp) < 12 or len(self.prev_kp) < 12:
      self.prev_kp, self.prev_des = kp, des
      return self._fallback()

    matches = self.matcher.match(self.prev_des, des)
    if len(matches) < 12:
      self.prev_kp, self.prev_des = kp, des
      return self._fallback()

    matches = sorted(matches, key=lambda m: m.distance)[:250]
    src_pts = np.float32([self.prev_kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    M, inliers = cv2.estimateAffinePartial2D(
        src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=2.5
    )

    # Require reasonable RANSAC inlier ratio to reject scene cuts
    inlier_ratio = (np.sum(inliers) / len(matches)) if inliers is not None else 0.0

    if inlier_ratio >= 0.35 and self._is_reliable(M, w_ds, h_ds):
      M_full = M.copy().astype(np.float32)
      M_full[0, 2] *= self.ds
      M_full[1, 2] *= self.ds
      self.last_valid_M = M_full
      self.unreliable_streak = 0
    else:
      self._fallback()

    self.prev_kp, self.prev_des = kp, des
    return self.last_valid_M

  def _fallback(self):
    self.unreliable_streak += 1
    if self.unreliable_streak > self.max_fallback_frames:
      # Reset to identity on prolonged failure / hard camera cut
      self.last_valid_M = np.eye(2, 3, dtype=np.float32)
    return self.last_valid_M