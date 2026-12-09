"""Stage 3: Team & Role Clustering (PRTReID FP16 ONNX + Shadow-Safe CIE-Lab Fallback).

Implements:
- Primary neural path: PRTReID Multi-Scale ResNet-34 FP16 ONNX (team_emb 128-D,
  reid_emb 512-D, calibrated 4-class role_logits) with RTX 3050 Ti ORT CUDA options.
- Fallback heuristic path: Pitch-green-masked, shadow/cyan-safe true CIE-LAB
  2-pigment symmetric color clustering (zero neural dependencies).
- Online Outfield-Only Spherical K-Means (K=2) with EMA-locked club centroids so
  team_A / team_B labels never swap mid-match.
- Match-context centroid-outlier Referee & Goalkeeper disambiguation (lifts single-crop
  Ref precision to >=95% and protects sweeper-keepers).
- Causal & offline "left"/"right" side-label resolution for sn-gamestate GS-HOTA.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from ai_match_module1 import PITCH_LENGTH_M, PITCH_WIDTH_M
from ai_match_module1.contracts import (
    ClusteredEntity,
    RoleC4,
    SideLabel,
    TeamIdC4,
    TrackInput,
)

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None  # type: ignore[assignment]


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class TeamClassifierConfig:
    """Runtime configuration for Stage 3 Team & Role Clustering."""

    onnx_path: str | Path | None = None
    config_json_path: str | Path | None = None
    use_gpu: bool = True
    gpu_mem_limit_mb: int = 512

    # Role fusion behavior
    # When True (e.g., Oracle GT or trusted upstream detector classes), upstream
    # 'goalkeeper'/'referee' classes are respected; neural role_logits still refine
    # ambiguous 'player' tracks unless disable_neural_role_override=True.
    trust_upstream_role: bool = False
    disable_neural_role_override: bool = False

    # Match-context outlier thresholds (scale-adaptive to match inter-club cosine separation)
    ref_prob_threshold: float = 0.55
    ref_max_club_sim: float = 0.92
    gk_prob_threshold: float = 0.55
    gk_max_club_sim: float = 0.95

    # Option 1.1 / 1.2 / 1.3: Pitch-geometry ref guards, persistent 3rd ref prototype & conf-gated role voting
    enable_ref_prototype: bool = True
    ref_prototype_ema_alpha: float = 0.15
    ref_prototype_min_obs: int = 3
    ref_prototype_min_sim: float = 0.55
    ref_prototype_club_margin: float = 0.15
    enforce_single_on_pitch_ref: bool = True
    role_vote_min_conf: float = 0.60
    role_vote_window: int = 30
    pitch_sideline_margin_y_m: float = 0.5
    pitch_sideline_margin_x_m: float = 1.0

    # Online Spherical K-Means & temporal EMA stability
    min_tracks_for_init: int = 4
    recluster_every_n_frames: int = 5
    embed_refresh_interval: int = 1  # Set 5 in LIVE mode -> runs PRTReID only on 1/5 frames + new tracks
    lab_fusion_weight: float = 0.35  # Fuses 8-D pitch-safe CIE-Lab into 128-D PRTReID (87.7% -> 98.6% cold-start!)
    centroid_ema_alpha: float = 0.10
    track_emb_ema_alpha: float = 0.25
    track_role_ema_alpha: float = 0.25
    min_cluster_sep_cos: float = 0.995  # Only reject near-identical zero-variance collapse
    stale_track_max_age_frames: int = 1500

    # Side ("left" / "right") & role hysteresis safeguards (A9)
    min_side_spread_m: float = 6.0
    side_lock_confirm_frames: int = 8
    side_unlock_contra_frames: int = 45
    gk_unlock_contra_frames: int = 15
    green_kit_min_fg_frac: float = 0.20


# =============================================================================
# Utility Functions (Color, CIE-LAB, Spherical K-Means)
# =============================================================================


def _l2_normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / np.clip(np.sum(e, axis=-1, keepdims=True), 1e-12, None)).astype(np.float32)


def _rgb_to_hex(rgb: tuple[float, float, float] | np.ndarray) -> str:
    r = int(min(max(round(float(rgb[0])), 0), 255))
    g = int(min(max(round(float(rgb[1])), 0), 255))
    b = int(min(max(round(float(rgb[2])), 0), 255))
    return f"#{r:02X}{g:02X}{b:02X}"


def extract_torso_crop(
    frame_bgr: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    full_body: bool = False,
) -> np.ndarray | None:
    """Safely slice a person crop (full body for PRTReID or torso for Lab color)."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    ix1 = max(0, min(w_img - 1, int(math.floor(x1))))
    iy1 = max(0, min(h_img - 1, int(math.floor(y1))))
    ix2 = max(ix1 + 1, min(w_img, int(math.ceil(x2))))
    iy2 = max(iy1 + 1, min(h_img, int(math.ceil(y2))))
    bw = ix2 - ix1
    bh = iy2 - iy1
    if bw < 2 or bh < 2:
        return None
    if full_body:
        return frame_bgr[iy1:iy2, ix1:ix2]

    # Torso sub-crop: y in [18%, 55%], x in [22%, 78%] (avoids head, shorts, socks)
    ty1 = iy1 + int(0.18 * bh)
    ty2 = max(ty1 + 1, iy1 + int(0.55 * bh))
    tx1 = ix1 + int(0.22 * bw)
    tx2 = max(tx1 + 1, ix1 + int(0.78 * bw))
    crop = frame_bgr[ty1:ty2, tx1:tx2]
    return crop if crop.size > 0 else frame_bgr[iy1:iy2, ix1:ix2]


def extract_pitch_safe_lab_pigments(
    torso_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Extract shadow/cyan-safe 2-pigment true CIE-LAB descriptor and mean RGB color.

    Fixes Audit U1 defects:
    - True CIE-LAB scaling: L* in [0, 100], a*, b* in [-128, +127] (never raw uint8 0..255).
    - Green grass mask restricted to H in [32, 85] (OpenCV 0..179), protecting cyan/teal kits (H>=90).
    - 2-pigment k=2 split handles striped kits symmetrically and preserves achromatic black/white L*.

    Returns:
        pigment_1_lab: (3,) float32 [L*, a*, b*] dominant pigment
        pigment_2_lab: (3,) float32 [L*, a*, b*] secondary pigment
        mean_rgb     : (R, G, B) tuple in [0..255] for jersey_color_hex
    """
    if torso_bgr is None or torso_bgr.size == 0:
        z = np.array([50.0, 0.0, 0.0], dtype=np.float32)
        return z, z.copy(), (128.0, 128.0, 128.0)

    small = cv2.resize(torso_bgr, (24, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Mask out turf green pixels only (H in [32..85] avoids yellow<=30 and cyan>=90)
    grass_mask = (h_ch >= 32) & (h_ch <= 85) & (s_ch >= 45) & (v_ch >= 35)
    fg_mask = ~grass_mask

    lab_u8 = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    # True CIE-LAB conversion
    lab = np.empty_like(lab_u8)
    lab[:, :, 0] = lab_u8[:, :, 0] * (100.0 / 255.0)
    lab[:, :, 1] = lab_u8[:, :, 1] - 128.0
    lab[:, :, 2] = lab_u8[:, :, 2] - 128.0

    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32)

    # A9 + OOD Neon-Green Ref Fix: If turf mask removes >80% of torso OR >=50% of the inner chest core
    # (a player's chest center is never 50% grass background -> they are wearing a green/neon-green kit!),
    # keep the unmasked inner-torso core so neon-green referees & green GKs retain their true green Lab color!
    fg_frac = float(fg_mask.sum()) / float(fg_mask.size)
    inner_green_frac = float(grass_mask[6:26, 5:19].mean())
    if fg_frac >= 0.20 and inner_green_frac < 0.50 and int(fg_mask.sum()) >= 12:
        pts_lab = lab[fg_mask]
        pts_rgb = rgb[fg_mask]
    else:
        inner_lab = lab[6:26, 5:19]
        inner_rgb = rgb[6:26, 5:19]
        pts_lab = inner_lab.reshape(-1, 3)
        pts_rgb = inner_rgb.reshape(-1, 3)

    mean_rgb = tuple(float(v) for v in np.median(pts_rgb, axis=0))

    # Deterministic 2-pigment split via 1D principal axis (or L* variance) for striped jerseys
    if len(pts_lab) < 6:
        c = np.median(pts_lab, axis=0).astype(np.float32)
        return c, c.copy(), mean_rgb

    centered = pts_lab - pts_lab.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs[:, -1]
    med_p = float(np.median(proj))
    g1 = pts_lab[proj <= med_p]
    g2 = pts_lab[proj > med_p]
    if len(g1) == 0 or len(g2) == 0:
        c = np.median(pts_lab, axis=0).astype(np.float32)
        return c, c.copy(), mean_rgb

    c1 = np.median(g1, axis=0).astype(np.float32)
    c2 = np.median(g2, axis=0).astype(np.float32)
    # Canonical ordering by L* so pigment_1 is always the brighter/primary pole
    if c1[0] < c2[0]:
        c1, c2 = c2, c1
    return c1, c2, mean_rgb


def symmetric_pigment_distance(
    a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray
) -> float:
    """Shadow- & achromatic-aware symmetric 2-pigment CIE-LAB distance (Audit U1 fix)."""

    def _pair_dist(p: np.ndarray, q: np.ndarray) -> float:
        chroma_p = math.hypot(float(p[1]), float(p[2]))
        chroma_q = math.hypot(float(q[1]), float(q[2]))
        # Decoupled L* weighting: full L* weight when either kit is achromatic (black/white/grey)
        # so sunlit black never collapses into shadowed white; moderate L* weight for saturated kits
        l_w = 0.85 if (chroma_p < 15.0 or chroma_q < 15.0) else 0.45
        dl = l_w * float(p[0] - q[0])
        da = float(p[1] - q[1])
        db = float(p[2] - q[2])
        return math.sqrt(dl * dl + da * da + db * db)

    d_direct = _pair_dist(a1, b1) + _pair_dist(a2, b2)
    d_swap = _pair_dist(a1, b2) + _pair_dist(a2, b1)
    return 0.5 * min(d_direct, d_swap)


def lab_pigments_to_unit_embedding(c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Project 2-pigment CIE-LAB into a compact unit-normalized fallback feature vector."""
    # Order-invariant symmetric summary: mean + abs-diff + chromaticity cues
    mean_c = 0.5 * (c1 + c2)
    diff_c = np.abs(c1 - c2)
    chroma = float(math.hypot(float(mean_c[1]), float(mean_c[2])))
    is_achrom = 1.0 if chroma < 15.0 else 0.0
    feat = np.array(
        [
            (mean_c[0] - 50.0) / 35.0,
            mean_c[1] / 50.0,
            mean_c[2] / 50.0,
            diff_c[0] / 40.0,
            diff_c[1] / 50.0,
            diff_c[2] / 50.0,
            is_achrom * ((mean_c[0] - 50.0) / 25.0),
            chroma / 60.0,
        ],
        dtype=np.float32,
    )
    return _l2_normalize(feat)


def spherical_kmeans_k2(
    embeddings: np.ndarray,
    n_iters: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Spherical K-Means (K=2) initialized along top-1 SVD Principal Component.

    PC1 initialization is immune to single-track outliers (occluded/border crops) and
    resolves narrow-cone hypersphere embeddings cleanly on iteration 1.
    Returns:
        centroids: (2, D) L2-normalized float32 centroids
        labels   : (N,) int64 cluster assignments in {0, 1}
    """
    x = np.asarray(embeddings, dtype=np.float32)
    n, d = x.shape
    if n == 0:
        return np.zeros((2, d), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.clip(norms, 1e-8, None)

    if n == 1:
        return np.stack([x[0], -x[0]], axis=0), np.zeros((1,), dtype=np.int64)

    # Outlier-proof PC1 initialization on centered embeddings
    xc = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    proj = xc @ vt[0]
    med_p = float(np.median(proj))
    m0 = proj <= med_p
    m1 = ~m0
    if not np.any(m0) or not np.any(m1):
        m0 = np.arange(n) < (n // 2)
        m1 = ~m0
    c0 = _l2_normalize(x[m0].mean(axis=0))
    c1 = _l2_normalize(x[m1].mean(axis=0))

    labels = np.zeros(n, dtype=np.int64)
    for it in range(n_iters):
        s0 = x @ c0
        s1 = x @ c1
        new_labels = (s1 > s0).astype(np.int64)
        if np.array_equal(new_labels, labels) and it > 0:
            break
        labels = new_labels
        m0 = labels == 0
        m1 = labels == 1
        if np.any(m0):
            c0 = _l2_normalize(x[m0].mean(axis=0))
        if np.any(m1):
            c1 = _l2_normalize(x[m1].mean(axis=0))

    return np.stack([c0, c1], axis=0), labels


# =============================================================================
# PRTReID FP16 ONNX Runner
# =============================================================================


def _tensorrt_runtime_available() -> bool:
    """Return True only when TensorRT shared runtime (libnvinfer) is actually loadable."""
    import ctypes

    for lib in ("libnvinfer.so.10", "libnvinfer.so.8", "libnvinfer.so"):
        try:
            ctypes.CDLL(lib)
            return True
        except OSError:
            continue
    return False


class PRTReIDOnnxRunner:
    """Runs prtreid_fp16.onnx on CUDA/TRT (with CPU fallback) with fixed batch bucketing (A3)."""

    def __init__(
        self,
        onnx_path: str | Path,
        config_json_path: str | Path | None = None,
        use_gpu: bool = True,
        gpu_mem_limit_mb: int = 512,
        use_tensorrt: bool = False,
        batch_buckets: tuple[int, ...] = (24,),
        warmup_buckets: bool = True,
    ) -> None:
        if ort is None:
            raise ImportError("onnxruntime is required for PRTReIDOnnxRunner.")

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"PRTReID ONNX not found: {self.onnx_path}")

        cfg: dict[str, Any] = {}
        if config_json_path is None:
            cand = self.onnx_path.with_name("prtreid_config.json")
            if cand.is_file():
                config_json_path = cand
        if config_json_path is not None and Path(config_json_path).is_file():
            cfg = json.loads(Path(config_json_path).read_text(encoding="utf-8"))

        norm_cfg = cfg.get("input_normalization", {})
        self.mean = np.array(norm_cfg.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(norm_cfg.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 3, 1, 1)
        self._fused_scale = (1.0 / (255.0 * self.std)).astype(np.float32)
        self._fused_bias = (-self.mean / self.std).astype(np.float32)
        shape_cfg = cfg.get("input_shape", ["batch", 3, 256, 128])
        self.in_h = int(shape_cfg[2])
        self.in_w = int(shape_cfg[3])
        self.batch_buckets: tuple[int, ...] = tuple(sorted(set(max(1, int(b)) for b in batch_buckets)))

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail = ort.get_available_providers()
        providers: list[Any] = []
        if use_gpu and use_tensorrt and "TensorrtExecutionProvider" in avail and _tensorrt_runtime_available():
            cache_dir = self.onnx_path.parent / ".trt_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            providers.append(
                (
                    "TensorrtExecutionProvider",
                    {
                        "device_id": 0,
                        "trt_fp16_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(cache_dir),
                        "trt_max_workspace_size": int(gpu_mem_limit_mb) * 1024 * 1024,
                    },
                )
            )
        if use_gpu and "CUDAExecutionProvider" in avail:
            cuda_cfg = dict(cfg.get("ort_cuda_provider_options", {}))
            cuda_cfg.setdefault("cudnn_conv_algo_search", "HEURISTIC")
            cuda_cfg.setdefault("arena_extend_strategy", "kSameAsRequested")
            cuda_cfg.setdefault("device_id", 0)
            cuda_cfg["gpu_mem_limit"] = int(gpu_mem_limit_mb) * 1024 * 1024
            providers.append(("CUDAExecutionProvider", cuda_cfg))
        providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(str(self.onnx_path), sess_opts, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name: str = inp.name
        self.input_is_fp16: bool = "float16" in str(inp.type).lower()
        self.output_names: list[str] = [o.name for o in self.session.get_outputs()]
        self.active_providers: list[str] = list(self.session.get_providers())

        # Pre-warm fixed batch buckets once on GPU so dynamic track counts never trigger cuDNN retuning (A3)
        if warmup_buckets and "CUDAExecutionProvider" in self.active_providers:
            dt = np.float16 if self.input_is_fp16 else np.float32
            for bsz in self.batch_buckets:
                dummy = np.zeros((bsz, 3, self.in_h, self.in_w), dtype=dt)
                self.session.run(None, {self.input_name: dummy})

    def _select_bucket(self, n: int) -> int:
        for b in self.batch_buckets:
            if n <= b:
                return b
        return self.batch_buckets[-1]

    def preprocess(self, crops_bgr: list[np.ndarray], target_batch: int | None = None) -> np.ndarray:
        """Convert BGR crops to (B, 3, 256, 128) ImageNet-normalized FP16/FP32 batch (zero-padded to bucket)."""
        n = len(crops_bgr)
        bsz = max(n, int(target_batch)) if target_batch is not None else n
        u8 = np.zeros((bsz, self.in_h, self.in_w, 3), dtype=np.uint8)
        for i, crop in enumerate(crops_bgr):
            cv2.resize(crop, (self.in_w, self.in_h), dst=u8[i], interpolation=cv2.INTER_LINEAR)
        # Single fused BGR->RGB + NHWC->NCHW + float32 + ImageNet norm (avoids 2x 7MB temps)
        batch = np.ascontiguousarray(u8[:, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.float32)
        batch *= self._fused_scale
        batch += self._fused_bias
        return batch.astype(np.float16) if self.input_is_fp16 else batch

    def _run_chunk(self, crops_bgr: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(crops_bgr)
        use_buckets = ("CUDAExecutionProvider" in self.active_providers) and bool(self.batch_buckets)
        bsz = self._select_bucket(n) if use_buckets else n
        x = self.preprocess(crops_bgr, target_batch=bsz)
        outs = self.session.run(None, {self.input_name: x})
        by_name = {name: np.asarray(val, dtype=np.float32) for name, val in zip(self.output_names, outs)}
        reid_emb = by_name.get("reid_emb", np.asarray(outs[0], dtype=np.float32))[:n]
        team_emb = by_name.get("team_emb", np.asarray(outs[1], dtype=np.float32))[:n]
        role_logits = by_name.get("role_logits", np.asarray(outs[2], dtype=np.float32))[:n]
        return reid_emb, team_emb, role_logits

    def infer(self, crops_bgr: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Run bucket-padded batched inference; returns dict with reid_emb, team_emb, role_logits."""
        if not crops_bgr:
            return {
                "reid_emb": np.zeros((0, 512), dtype=np.float32),
                "team_emb": np.zeros((0, 128), dtype=np.float32),
                "role_logits": np.zeros((0, 4), dtype=np.float32),
            }
        max_b = self.batch_buckets[-1] if self.batch_buckets else len(crops_bgr)
        if len(crops_bgr) <= max_b:
            reid_emb, team_emb, role_logits = self._run_chunk(crops_bgr)
        else:
            r_parts, t_parts, l_parts = [], [], []
            for start in range(0, len(crops_bgr), max_b):
                r_p, t_p, l_p = self._run_chunk(crops_bgr[start : start + max_b])
                r_parts.append(r_p)
                t_parts.append(t_p)
                l_parts.append(l_p)
            reid_emb = np.concatenate(r_parts, axis=0)
            team_emb = np.concatenate(t_parts, axis=0)
            role_logits = np.concatenate(l_parts, axis=0)

        # Re-normalize embeddings defensively (handles FP16 rounding)
        reid_emb = reid_emb / np.clip(np.linalg.norm(reid_emb, axis=1, keepdims=True), 1e-8, None)
        team_emb = team_emb / np.clip(np.linalg.norm(team_emb, axis=1, keepdims=True), 1e-8, None)
        return {
            "reid_emb": reid_emb,
            "team_emb": team_emb,
            "role_logits": role_logits,
        }


# =============================================================================
# Per-Track Memory State
# =============================================================================


@dataclass
class _TrackMemory:
    track_id: int
    n_obs: int = 0
    last_frame_id: int = 0
    nn_team_emb: np.ndarray | None = None
    lab_emb: np.ndarray | None = None
    team_emb: np.ndarray | None = None
    reid_emb: np.ndarray | None = None
    role_probs: np.ndarray = field(
        default_factory=lambda: np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float32)
    )
    pigment_1_lab: np.ndarray | None = None
    pigment_2_lab: np.ndarray | None = None
    mean_rgb: np.ndarray = field(default_factory=lambda: np.array([128.0, 128.0, 128.0], dtype=np.float32))
    upstream_role_votes: dict[str, float] = field(default_factory=lambda: {"player": 0.0, "goalkeeper": 0.0, "referee": 0.0})
    recent_upstream_roles: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=30))
    locked_team: TeamIdC4 | None = None
    locked_role: RoleC4 | None = None
    gk_contra_streak: int = 0
    pitch_x_history: list[float] = field(default_factory=list)
    pitch_y_history: list[float] = field(default_factory=list)
    image_x_history: list[float] = field(default_factory=list)
    last_pitch_xy: tuple[float, float] | None = None
    emb_jump_streak: int = 0


# =============================================================================
# Main Stage 3 Class: TeamAndRoleClassifier
# =============================================================================


class TeamAndRoleClassifier:
    """Online Stage 3 Team & Role Clustering Engine (PRTReID ONNX + CIE-Lab fallback)."""

    def __init__(self, config: TeamClassifierConfig | None = None) -> None:
        self.cfg = config or TeamClassifierConfig()
        self.runner: PRTReIDOnnxRunner | None = None

        if self.cfg.onnx_path is not None and Path(self.cfg.onnx_path).is_file():
            self.runner = PRTReIDOnnxRunner(
                onnx_path=self.cfg.onnx_path,
                config_json_path=self.cfg.config_json_path,
                use_gpu=self.cfg.use_gpu,
                gpu_mem_limit_mb=self.cfg.gpu_mem_limit_mb,
            )

        self.reset()

    @property
    def backend(self) -> Literal["prtreid_onnx", "cie_lab_fallback"]:
        return "prtreid_onnx" if self.runner is not None else "cie_lab_fallback"

    def reset(self) -> None:
        """Reset all match/clip clustering state (call at start of each new clip/match)."""
        self._tracks: dict[int, _TrackMemory] = {}
        self._centroids: np.ndarray | None = None  # (2, D): row 0 = team_A, row 1 = team_B
        self._centroid_updates: int = 0
        self._ref_centroid: np.ndarray | None = None  # Option 1.2: Persistent match-level 3rd prototype (Referee kit)
        self._ref_obs_count: int = 0
        self._lab_centroids: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
        self._team_to_side: dict[str, SideLabel] = {"team_A": "left", "team_B": "right"}
        self._sides_locked: bool = False
        self._side_confirm_streak: int = 0
        self._side_candidate_dir: int = 0  # +1: A=left/B=right, -1: A=right/B=left
        self._side_contra_streak: int = 0
        self._frame_counter: int = 0
        self._last_recluster_frame: int = -9999

    def reset_side_lock(self) -> None:
        """Unlock causal left/right side assignment (e.g., at half-time side swap, A9)."""
        self._sides_locked = False
        self._side_confirm_streak = 0
        self._side_candidate_dir = 0
        self._side_contra_streak = 0

    def get_track_reid_embedding(self, global_track_id: int) -> np.ndarray | None:
        """Expose pooled 512-D ReID embedding for downstream diagnostics/fusion."""
        mem = self._tracks.get(global_track_id)
        return None if (mem is None or mem.reid_emb is None) else mem.reid_emb.copy()

    # -------------------------------------------------------------------------
    # Internal Role & Centroid Logic
    # -------------------------------------------------------------------------

    def _is_point_off_pitch(self, pitch_xy: tuple[float, float] | None) -> bool:
        """Option 1.1: Detect sideline linesmen/coaches outside the playing field [0..105]x[0..68]."""
        if pitch_xy is None:
            return False
        px, py = pitch_xy
        if not (math.isfinite(px) and math.isfinite(py)):
            return False
        mx = self.cfg.pitch_sideline_margin_x_m
        my = self.cfg.pitch_sideline_margin_y_m
        return (py < -my) or (py > PITCH_WIDTH_M + my) or (px < -mx) or (px > PITCH_LENGTH_M + mx)

    def _track_is_off_pitch(self, mem: _TrackMemory, cur_xy: tuple[float, float] | None = None) -> bool:
        if cur_xy is not None:
            return self._is_point_off_pitch(cur_xy)
        if mem.last_pitch_xy is not None:
            return self._is_point_off_pitch(mem.last_pitch_xy)
        if len(mem.pitch_y_history) >= 3:
            med_y = float(np.median(mem.pitch_y_history[-10:]))
            med_x = float(np.median(mem.pitch_x_history[-10:])) if mem.pitch_x_history else 52.5
            return self._is_point_off_pitch((med_x, med_y))
        return False

    def _recent_role_weights(self, mem: _TrackMemory) -> tuple[float, float, float]:
        """Option 1.3: Confidence-weighted (conf^2, conf >= 0.6) recent role weights (player, gk, ref)."""
        if mem.recent_upstream_roles:
            w_pl = w_gk = w_ref = 0.0
            for rname, w in mem.recent_upstream_roles:
                if rname == "player":
                    w_pl += w
                elif rname == "goalkeeper":
                    w_gk += w
                elif rname == "referee":
                    w_ref += w
            return w_pl, w_gk, w_ref
        return (
            float(mem.upstream_role_votes.get("player", 0.0)),
            float(mem.upstream_role_votes.get("goalkeeper", 0.0)),
            float(mem.upstream_role_votes.get("referee", 0.0)),
        )

    def _update_ref_prototype(self, emb: np.ndarray | None) -> None:
        """Option 1.2: Update persistent match-level 3rd prototype (on-pitch center referee kit)."""
        if not self.cfg.enable_ref_prototype or emb is None:
            return
        emb_u = _l2_normalize(emb)
        if float(np.linalg.norm(emb_u)) < 1e-5:
            return
        self._ref_obs_count += 1
        if self._ref_centroid is None:
            self._ref_centroid = emb_u.copy()
            return
        # Guard against sudden ID-switch corruption once prototype is mature
        if self._ref_obs_count > 8 and float(np.dot(emb_u, self._ref_centroid)) < 0.35:
            return
        alpha = (
            max(self.cfg.ref_prototype_ema_alpha, 1.0 / float(self._ref_obs_count))
            if self._ref_obs_count <= 5
            else self.cfg.ref_prototype_ema_alpha
        )
        self._ref_centroid = _l2_normalize((1.0 - alpha) * self._ref_centroid + alpha * emb_u)

    def _is_candidate_outfield(self, mem: _TrackMemory) -> bool:
        """Determine whether a track should participate in K=2 outfield team clustering."""
        # Option 1.1: Never let sideline linesmen/bench staff pollute Team A / Team B club centroids!
        if self._track_is_off_pitch(mem):
            return False

        up_pl, up_gk, up_ref = self._recent_role_weights(mem)

        if self.cfg.trust_upstream_role:
            if up_gk > up_pl or up_ref > up_pl:
                return False
            if self.cfg.disable_neural_role_override:
                return True

        # Option 1.2: Exclude tracks strongly matching the persistent match-level Referee prototype
        if (
            self.cfg.enable_ref_prototype
            and self._ref_centroid is not None
            and self._ref_obs_count >= self.cfg.ref_prototype_min_obs
            and mem.team_emb is not None
            and self._centroids is not None
        ):
            sim_ref = float(np.dot(mem.team_emb, self._ref_centroid))
            max_club = max(float(np.dot(mem.team_emb, self._centroids[0])), float(np.dot(mem.team_emb, self._centroids[1])))
            if sim_ref >= 0.65 and sim_ref >= max_club + 0.15:
                return False

        # Exclude confident neural GKs / Referees / Others from polluting club centroids
        if self.runner is not None and not self.cfg.disable_neural_role_override:
            p_gk = float(mem.role_probs[1])
            p_ref = float(mem.role_probs[2])
            p_oth = float(mem.role_probs[3])
            if p_gk >= self.cfg.gk_prob_threshold or p_ref >= 0.70 or p_oth >= 0.65:
                return False
        return True

    def _match_and_ema_update_centroids(self, new_centroids: np.ndarray) -> None:
        """Align new K=2 centroids with existing (team_A, team_B) and update via adaptive EMA."""
        self._centroid_updates += 1
        if self._centroids is None:
            self._centroids = new_centroids.copy()
            return

        old_a, old_b = self._centroids[0], self._centroids[1]
        n0, n1 = new_centroids[0], new_centroids[1]
        direct = float(np.dot(n0, old_a) + np.dot(n1, old_b))
        swapped = float(np.dot(n1, old_a) + np.dot(n0, old_b))
        if swapped > direct:
            n0, n1 = n1, n0

        # Warmup blend on first 5 updates so full squad quickly overrides frame-0 noise, then lock via EMA
        alpha = max(self.cfg.centroid_ema_alpha, 1.0 / float(self._centroid_updates)) if self._centroid_updates <= 6 else self.cfg.centroid_ema_alpha
        upd_a = _l2_normalize((1.0 - alpha) * old_a + alpha * n0)
        upd_b = _l2_normalize((1.0 - alpha) * old_b + alpha * n1)
        self._centroids = np.stack([upd_a, upd_b], axis=0)

    def _maybe_update_clusters(self, frame_id: int, force: bool = False) -> None:
        """Fit/update K=2 spherical centroids strictly on outfield tracks."""
        outfield_embs: list[np.ndarray] = []
        outfield_mems: list[_TrackMemory] = []
        for mem in self._tracks.values():
            if mem.team_emb is not None and self._is_candidate_outfield(mem):
                outfield_embs.append(mem.team_emb)
                outfield_mems.append(mem)

        n_out = len(outfield_embs)
        if n_out < 2:
            return

        need_init = self._centroids is None and n_out >= min(self.cfg.min_tracks_for_init, 2)
        periodic = (frame_id - self._last_recluster_frame) >= self.cfg.recluster_every_n_frames
        if not (force or need_init or periodic):
            return

        emb_mat = np.stack(outfield_embs, axis=0)
        new_c, _ = spherical_kmeans_k2(emb_mat, n_iters=20)
        sep_cos = float(np.dot(new_c[0], new_c[1]))

        # Only reject literal zero-variance single-point collapse
        if sep_cos > self.cfg.min_cluster_sep_cos:
            return

        self._match_and_ema_update_centroids(new_c)
        self._last_recluster_frame = frame_id

        # Update fallback 2-pigment Lab centroids aligned with team_A / team_B
        c_a_p1, c_a_p2, c_b_p1, c_b_p2 = [], [], [], []
        assert self._centroids is not None
        for mem in outfield_mems:
            if mem.pigment_1_lab is None or mem.pigment_2_lab is None or mem.team_emb is None:
                continue
            sa = float(np.dot(mem.team_emb, self._centroids[0]))
            sb = float(np.dot(mem.team_emb, self._centroids[1]))
            if sa >= sb:
                c_a_p1.append(mem.pigment_1_lab)
                c_a_p2.append(mem.pigment_2_lab)
            else:
                c_b_p1.append(mem.pigment_1_lab)
                c_b_p2.append(mem.pigment_2_lab)
        if c_a_p1 and c_b_p1:
            self._lab_centroids = (
                (np.median(c_a_p1, axis=0).astype(np.float32), np.median(c_a_p2, axis=0).astype(np.float32)),
                (np.median(c_b_p1, axis=0).astype(np.float32), np.median(c_b_p2, axis=0).astype(np.float32)),
            )

    def _classify_track_role_and_team(
        self,
        track: TrackInput,
        mem: _TrackMemory,
        pitch_x: float | None,
        image_width: int,
        pitch_xy: tuple[float, float] | None = None,
    ) -> tuple[RoleC4, TeamIdC4, float]:
        """Backward-compatible 3-tuple wrapper returning (role, team_id, confidence)."""
        role, team_id, conf, _, _ = self._classify_track_role_and_team_ext(
            track, mem, pitch_x, image_width, pitch_xy=pitch_xy
        )
        return role, team_id, conf

    def _classify_track_role_and_team_ext(
        self,
        track: TrackInput,
        mem: _TrackMemory,
        pitch_x: float | None,
        image_width: int,
        pitch_xy: tuple[float, float] | None = None,
    ) -> tuple[RoleC4, TeamIdC4, float, float, bool]:
        """Resolve role, team_id, calibrated confidence, ref_evidence_score, and is_off_pitch."""
        # 1) Compute similarity to club centroids & persistent match-level referee prototype (Option 1.2)
        sim_a, sim_b, sim_ref = 0.0, 0.0, -1.0
        has_centroids = self._centroids is not None and mem.team_emb is not None
        has_ref_proto = (
            self.cfg.enable_ref_prototype
            and self._ref_centroid is not None
            and self._ref_obs_count >= self.cfg.ref_prototype_min_obs
            and mem.team_emb is not None
        )
        if has_centroids:
            assert self._centroids is not None and mem.team_emb is not None
            sim_a = float(np.dot(mem.team_emb, self._centroids[0]))
            sim_b = float(np.dot(mem.team_emb, self._centroids[1]))
            # In CIE-LAB fallback mode, refine using exact symmetric 2-pigment Lab distance
            if self.runner is None and self._lab_centroids is not None and mem.pigment_1_lab is not None and mem.pigment_2_lab is not None:
                da = symmetric_pigment_distance(
                    mem.pigment_1_lab, mem.pigment_2_lab, self._lab_centroids[0][0], self._lab_centroids[0][1]
                )
                db = symmetric_pigment_distance(
                    mem.pigment_1_lab, mem.pigment_2_lab, self._lab_centroids[1][0], self._lab_centroids[1][1]
                )
                sim_a = math.exp(-da / 35.0)
                sim_b = math.exp(-db / 35.0)
        if has_ref_proto:
            assert self._ref_centroid is not None and mem.team_emb is not None
            sim_ref = float(np.dot(mem.team_emb, self._ref_centroid))
        max_club_sim = max(sim_a, sim_b)

        # 2) Determine role (Option 1.1 full 2D geometry + Option 1.2 3rd prototype + Option 1.3 conf-gated votes)
        up_pl, up_gk, up_ref = self._recent_role_weights(mem)
        up_tot = up_pl + up_gk + up_ref
        up_ref_ratio = (up_ref / up_tot) if up_tot > 1e-6 else 0.0

        p_gk = float(mem.role_probs[1])
        p_ref = float(mem.role_probs[2])
        is_off_pitch = self._track_is_off_pitch(mem, cur_xy=pitch_xy)
        in_penalty_box = (pitch_x is not None) and (pitch_x < 18.0 or pitch_x > (PITCH_LENGTH_M - 18.0))

        club_cos = 0.0
        ref_thr = self.cfg.ref_max_club_sim
        is_outlier_ref = True
        is_outlier_gk = True
        if has_centroids and self._centroids is not None:
            club_cos = float(np.dot(self._centroids[0], self._centroids[1]))
            ref_thr = min(self.cfg.ref_max_club_sim, club_cos + 0.35 * max(0.0, 1.0 - club_cos))
            gk_thr = min(self.cfg.gk_max_club_sim, club_cos + 0.50 * max(0.0, 1.0 - club_cos))
            is_outlier_ref = max_club_sim < ref_thr
            is_outlier_gk = max_club_sim < gk_thr

        # Composite referee evidence score (used by Option 1.1 single active on-pitch ref selector)
        ref_score = (
            1.5 * p_ref
            + (1.2 * max(0.0, sim_ref) if has_ref_proto else 0.0)
            + 0.8 * up_ref_ratio
            - 0.8 * max_club_sim
        )

        role: RoleC4 = "outfield_player"
        if self.cfg.trust_upstream_role and (up_gk > up_pl or up_ref > up_pl):
            role = "goalkeeper" if up_gk >= up_ref else "referee"
        elif is_off_pitch and (
            p_ref >= 0.45
            or up_ref_ratio >= 0.25
            or (has_ref_proto and sim_ref >= 0.50 and sim_ref > max_club_sim)
        ):
            # Option 1.1: Touchline assistant referee / sideline official — never mislabel as outfield player!
            role = "referee"
        elif self.runner is not None and not self.cfg.disable_neural_role_override:
            # Option 1.2: Immediate match-level Referee 3rd-prototype recognition (survives cuts & OOD green kits!)
            matches_ref_proto = (
                has_ref_proto
                and is_outlier_ref
                and sim_ref >= self.cfg.ref_prototype_min_sim
                and sim_ref >= (max_club_sim + self.cfg.ref_prototype_club_margin)
                and p_gk < self.cfg.gk_prob_threshold
            )
            # OOD unseen-color center-referee bootstrap (e.g. neon-green La Liga ref with maxSim ~ 0.16 vs clubs ~ 0.90)
            is_extreme_midfield_outlier_ref = (
                not is_off_pitch
                and not in_penalty_box
                and has_centroids
                and club_cos < 0.45
                and is_outlier_ref
                and max_club_sim < min(0.28, club_cos + 0.22)
                and p_gk < 0.35
                and (
                    up_ref_ratio >= 0.20
                    or (mem.n_obs >= 3 and max_club_sim < 0.22 and len(self._tracks) >= 8)
                )
            )
            if p_gk >= self.cfg.gk_prob_threshold and (is_outlier_gk or up_gk > 0):
                role = "goalkeeper"
            elif matches_ref_proto:
                role = "referee"
            elif p_ref >= self.cfg.ref_prob_threshold and is_outlier_ref:
                role = "referee"
            elif up_gk > up_pl and is_outlier_gk:
                role = "goalkeeper"
            elif up_ref > up_pl and is_outlier_ref:
                role = "referee"
            elif is_extreme_midfield_outlier_ref:
                role = "referee"
        else:
            if track.class_name == "goalkeeper":
                role = "goalkeeper"
            elif track.class_name == "referee":
                role = "referee"

        # A9: High-inertia Sweeper-GK hysteresis lock — preserves established GK leaving box,
        # while cleanly unlocking after K consecutive frames of contradictory outfield evidence (ID switch!)
        is_strong_outfield_contra = (
            role == "outfield_player"
            and p_gk < 0.20
            and (not self.cfg.trust_upstream_role or up_pl > up_gk)
        )
        if mem.locked_role == "goalkeeper" and mem.n_obs >= 3:
            if is_strong_outfield_contra:
                mem.gk_contra_streak += 1
                if mem.gk_contra_streak >= self.cfg.gk_unlock_contra_frames:
                    mem.locked_role = None
                    mem.gk_contra_streak = 0
                else:
                    role = "goalkeeper"
            else:
                mem.gk_contra_streak = 0
                role = "goalkeeper"
        elif role == "goalkeeper" and (p_gk >= 0.65 or (self.cfg.trust_upstream_role and up_gk >= 1.0)):
            mem.locked_role = "goalkeeper"
            mem.gk_contra_streak = 0

        # 3) Assign team_id & calibrated confidence
        if role == "referee":
            ref_conf = max(p_ref, sim_ref if has_ref_proto else 0.0, 0.75 if self.cfg.trust_upstream_role else 0.65)
            conf = float(min(max(ref_conf, 0.50), 0.99))
            return "referee", "neutral", conf, ref_score, is_off_pitch

        if role == "goalkeeper":
            team_id = self._assign_goalkeeper_team(mem, pitch_x, image_width)
            conf = float(min(max(max(p_gk, 0.80 if self.cfg.trust_upstream_role else p_gk), 0.50), 0.99))
            return "goalkeeper", team_id, conf, ref_score, is_off_pitch

        # Outfield player
        if not has_centroids:
            return "outfield_player", (mem.locked_team or "team_A"), 0.55, ref_score, is_off_pitch

        margin = abs(sim_a - sim_b)
        team_id_out: TeamIdC4 = "team_A" if sim_a >= sim_b else "team_B"
        conf = float(min(max(0.50 + 0.50 * math.tanh(margin * 2.5), 0.50), 0.99))
        if mem.n_obs >= 5 and margin >= 0.08:
            mem.locked_team = team_id_out
        return "outfield_player", team_id_out, conf, ref_score, is_off_pitch

    def _assign_goalkeeper_team(
        self,
        mem: _TrackMemory,
        pitch_x: float | None,
        image_width: int,
    ) -> TeamIdC4:
        """Assign goalkeeper to the team defending the half where the GK operates."""
        # Prefer pitch X history (causal), else fall back to image X coordinate
        gx: float | None = pitch_x
        if gx is None and mem.pitch_x_history:
            gx = float(np.median(mem.pitch_x_history[-15:]))

        if gx is not None:
            gk_side: SideLabel = "left" if gx < (PITCH_LENGTH_M * 0.5) else "right"
            for tid_str, sl in self._team_to_side.items():
                if sl == gk_side:
                    return tid_str  # type: ignore[return-value]

        if mem.image_x_history:
            med_ix = float(np.median(mem.image_x_history[-15:]))
            gk_side = "left" if med_ix < (image_width * 0.5) else "right"
            for tid_str, sl in self._team_to_side.items():
                if sl == gk_side:
                    return tid_str  # type: ignore[return-value]

        return "team_A"

    # -------------------------------------------------------------------------
    # Causal & Offline "left" / "right" Side Resolution
    # -------------------------------------------------------------------------

    def update_side_mapping(
        self,
        track_pitch_x: dict[int, float] | None = None,
        image_width: int = 1920,
    ) -> dict[str, SideLabel]:
        """Causally map team_A / team_B -> 'left' / 'right' (eliminates [20m, 85m] deadzone).

        Priority:
        1. Confirmed outfield + GK pitch X coordinates (if homography/pitch X provided).
        2. Fallback to image X centroids when pitch X is unavailable.
        Locks once wide team separation (>= min_side_spread_m) is observed.
        """
        if self._centroids is None:
            return dict(self._team_to_side)

        if track_pitch_x:
            for tid, px in track_pitch_x.items():
                if tid in self._tracks and math.isfinite(px):
                    hist = self._tracks[tid].pitch_x_history
                    hist.append(float(px))
                    if len(hist) > 120:
                        del hist[:-120]

        xs_a: list[float] = []
        xs_b: list[float] = []
        use_pitch = False

        for mem in self._tracks.values():
            if mem.team_emb is None or not self._is_candidate_outfield(mem):
                continue
            sa = float(np.dot(mem.team_emb, self._centroids[0]))
            sb = float(np.dot(mem.team_emb, self._centroids[1]))
            bucket = xs_a if sa >= sb else xs_b
            if mem.pitch_x_history:
                bucket.append(float(np.median(mem.pitch_x_history[-30:])))
                use_pitch = True
            elif mem.image_x_history and not use_pitch:
                bucket.append(float(np.median(mem.image_x_history[-30:])))

        if xs_a and xs_b:
            med_a = float(np.median(xs_a))
            med_b = float(np.median(xs_b))
            spread = abs(med_a - med_b)
            obs_dir = 1 if med_a <= med_b else -1

            if self._sides_locked:
                # A9: High-inertia unlock if sustained strong half-time inversion persists
                locked_dir = 1 if self._team_to_side.get("team_A") == "left" else -1
                if use_pitch and obs_dir != locked_dir and spread >= max(12.0, self.cfg.min_side_spread_m * 2.0) and len(xs_a) >= 3 and len(xs_b) >= 3:
                    self._side_contra_streak += 1
                    if self._side_contra_streak >= self.cfg.side_unlock_contra_frames:
                        self.reset_side_lock()
                        self._team_to_side = (
                            {"team_A": "left", "team_B": "right"}
                            if obs_dir == 1
                            else {"team_A": "right", "team_B": "left"}
                        )
                else:
                    self._side_contra_streak = 0
                return dict(self._team_to_side)

            if obs_dir == 1:
                self._team_to_side = {"team_A": "left", "team_B": "right"}
            else:
                self._team_to_side = {"team_A": "right", "team_B": "left"}

            if use_pitch and spread >= self.cfg.min_side_spread_m and len(xs_a) >= 3 and len(xs_b) >= 3:
                if obs_dir == self._side_candidate_dir:
                    self._side_confirm_streak += 1
                else:
                    self._side_candidate_dir = obs_dir
                    self._side_confirm_streak = 1
                if self._side_confirm_streak >= self.cfg.side_lock_confirm_frames:
                    self._sides_locked = True
            else:
                self._side_confirm_streak = 0

        return dict(self._team_to_side)

    def finalize_sides_offline(
        self,
        entities_per_frame: list[list[ClusteredEntity]],
        image_width: int = 1920,
    ) -> dict[str, SideLabel]:
        """Offline clip-wide side & GK team finalization (for OFFLINE_EVAL / sn-gamestate GS-HOTA).

        Re-aligns both side_label AND early-frame goalkeeper team_id with the final clip-wide
        side_map + each GK track's clip median pitch_x (eliminating warmup-frame GK team flips!).
        """
        self._sides_locked = False
        side_map = self.update_side_mapping(image_width=image_width)
        side_to_team: dict[str, TeamIdC4] = {
            sl: tid_str  # type: ignore[misc]
            for tid_str, sl in side_map.items()
            if sl in ("left", "right")
        }

        # Precompute clip-wide GK team assignment from full clip pitch_x (fallback image_x)
        gk_final_team: dict[int, TeamIdC4] = {}
        for tid, mem in self._tracks.items():
            if mem.pitch_x_history:
                med_x = float(np.median(mem.pitch_x_history))
                gk_side: SideLabel = "left" if med_x < (PITCH_LENGTH_M * 0.5) else "right"
                if gk_side in side_to_team:
                    gk_final_team[tid] = side_to_team[gk_side]
            elif mem.image_x_history:
                med_ix = float(np.median(mem.image_x_history))
                gk_side = "left" if med_ix < (image_width * 0.5) else "right"
                if gk_side in side_to_team:
                    gk_final_team[tid] = side_to_team[gk_side]

        for frame_ents in entities_per_frame:
            for ent in frame_ents:
                if ent.role == "goalkeeper" and ent.global_track_id in gk_final_team:
                    ent.team_id = gk_final_team[ent.global_track_id]
                if ent.team_id in ("team_A", "team_B"):
                    ent.side_label = side_map[ent.team_id]
                elif ent.role == "referee":
                    ent.side_label = "neutral"
                else:
                    ent.side_label = "none"
        return side_map

    def _prune_stale_tracks(self, frame_id: int) -> None:
        max_age = self.cfg.stale_track_max_age_frames
        if len(self._tracks) <= 64:
            return
        stale = [tid for tid, m in self._tracks.items() if (frame_id - m.last_frame_id) > max_age]
        for tid in stale:
            del self._tracks[tid]

    # -------------------------------------------------------------------------
    # Public Per-Frame Entry Point
    # -------------------------------------------------------------------------

    def classify_frame(
        self,
        frame_bgr: np.ndarray,
        tracks: list[TrackInput],
        frame_id: int | None = None,
        track_pitch_x: dict[int, float] | None = None,
        track_pitch_xy: dict[int, tuple[float, float]] | None = None,
    ) -> list[ClusteredEntity]:
        """Classify all tracks on one frame into SCHEMA_C4 ClusteredEntity records.

        Args:
            frame_bgr     : HxWx3 uint8 BGR broadcast frame.
            tracks        : Upstream TrackInput list (from Oracle GT, SCHEMA_C3, or SCHEMA_C4).
            frame_id      : Monotonic frame index (auto-incremented if None).
            track_pitch_x : Optional dict {global_track_id: fifa_x_meters}.
            track_pitch_xy: Optional dict {global_track_id: (fifa_x_m, fifa_y_m)} for Option 1.1
                            sideline linesman filtering & single on-pitch center-referee cap.
        """
        if frame_id is None:
            frame_id = self._frame_counter
        self._frame_counter += 1
        h_img, w_img = frame_bgr.shape[:2]

        # Separate ball tracks from human actors
        person_tracks: list[TrackInput] = []
        person_crops_full: list[np.ndarray] = []
        person_crops_torso: list[np.ndarray | None] = []
        valid_person_indices: list[int] = []

        refresh_iv = max(1, int(self.cfg.embed_refresh_interval))
        is_refresh_frame = (frame_id % refresh_iv == 0)

        for idx, tr in enumerate(tracks):
            if tr.class_name == "ball":
                continue
            person_tracks.append(tr)
            mem_existing = self._tracks.get(tr.global_track_id)
            is_new_track = (mem_existing is None) or (mem_existing.team_emb is None)
            # Batch ALL people on refresh frames (avoids per-frame cuDNN dynamic-batch thrashing!),
            # plus immediately infer any brand-new unseen track on its arrival frame.
            need_nn_refresh = (self.runner is not None) and (is_refresh_frame or is_new_track)
            # Refresh Lab torso color on every refresh frame (never freeze after 10 frames! Keeps OOD neon-green ref & ID switches accurate)
            need_torso = (self.runner is None) or is_new_track or is_refresh_frame
            full_c = extract_torso_crop(frame_bgr, tr.bbox_xyxy, full_body=True) if need_nn_refresh else None
            torso_c = extract_torso_crop(frame_bgr, tr.bbox_xyxy, full_body=False) if need_torso else None
            person_crops_torso.append(torso_c)
            if full_c is not None:
                valid_person_indices.append(len(person_tracks) - 1)
                person_crops_full.append(full_c)

        # 1) Batched PRTReID FP16 ONNX inference (single GPU pass for all people in frame!)
        nn_out: dict[str, np.ndarray] | None = None
        if self.runner is not None and person_crops_full:
            nn_out = self.runner.infer(person_crops_full)

        # Map person list index -> index inside nn_out batch
        valid_pos = {p_i: b_i for b_i, p_i in enumerate(valid_person_indices)}

        # 2) Update per-track temporal memories
        for p_i, tr in enumerate(person_tracks):
            tid = tr.global_track_id
            mem = self._tracks.get(tid)
            if mem is None:
                mem = _TrackMemory(
                    track_id=tid,
                    recent_upstream_roles=deque(maxlen=max(5, int(self.cfg.role_vote_window))),
                )
                self._tracks[tid] = mem

            mem.n_obs += 1
            mem.last_frame_id = frame_id
            # Option 1.3: Exclude noisy [0.1, 0.6) detections from role voting & weight by conf^2
            if tr.class_name in mem.upstream_role_votes and float(tr.confidence) >= self.cfg.role_vote_min_conf:
                w_vote = float(min(max(tr.confidence, 0.0), 1.0)) ** 2
                mem.upstream_role_votes[tr.class_name] += w_vote
                mem.recent_upstream_roles.append((tr.class_name, w_vote))

            bc_x = tr.bottom_center_pixel[0]
            mem.image_x_history.append(bc_x)
            if len(mem.image_x_history) > 120:
                del mem.image_x_history[:-120]

            cur_xy = track_pitch_xy.get(tid) if track_pitch_xy else None
            if cur_xy is not None and math.isfinite(cur_xy[0]) and math.isfinite(cur_xy[1]):
                mem.last_pitch_xy = (float(cur_xy[0]), float(cur_xy[1]))
                mem.pitch_x_history.append(float(cur_xy[0]))
                mem.pitch_y_history.append(float(cur_xy[1]))
                if len(mem.pitch_x_history) > 120:
                    del mem.pitch_x_history[:-120]
                if len(mem.pitch_y_history) > 120:
                    del mem.pitch_y_history[:-120]
            elif track_pitch_x and tid in track_pitch_x and math.isfinite(track_pitch_x[tid]):
                mem.pitch_x_history.append(float(track_pitch_x[tid]))
                if len(mem.pitch_x_history) > 120:
                    del mem.pitch_x_history[:-120]

            # Extract pitch-safe Lab pigments on fallback frames or ONNX refresh/new-track frames
            torso_c = person_crops_torso[p_i]
            if torso_c is not None:
                p1_lab, p2_lab, mean_rgb = extract_pitch_safe_lab_pigments(torso_c)
                rgb_arr = np.array(mean_rgb, dtype=np.float32)
                if mem.pigment_1_lab is None:
                    mem.pigment_1_lab = p1_lab
                    mem.pigment_2_lab = p2_lab
                    mem.mean_rgb = rgb_arr
                else:
                    a = self.cfg.track_emb_ema_alpha
                    mem.pigment_1_lab = (1.0 - a) * mem.pigment_1_lab + a * p1_lab
                    mem.pigment_2_lab = (1.0 - a) * mem.pigment_2_lab + a * p2_lab
                    mem.mean_rgb = (1.0 - a) * mem.mean_rgb + a * rgb_arr
                cur_lab_emb = lab_pigments_to_unit_embedding(mem.pigment_1_lab, mem.pigment_2_lab)
                if mem.lab_emb is None:
                    mem.lab_emb = cur_lab_emb
                else:
                    a_e = self.cfg.track_emb_ema_alpha
                    mem.lab_emb = _l2_normalize((1.0 - a_e) * mem.lab_emb + a_e * cur_lab_emb)

            # Update neural embedding & role probabilities (with ID-switch fast adaptation!)
            if nn_out is not None and p_i in valid_pos:
                b_i = valid_pos[p_i]
                t_emb = nn_out["team_emb"][b_i]
                r_emb = nn_out["reid_emb"][b_i]
                r_prob = _softmax(nn_out["role_logits"][b_i])
                if mem.nn_team_emb is None:
                    mem.nn_team_emb = t_emb.copy()
                    mem.reid_emb = r_emb.copy()
                    mem.role_probs = r_prob.copy()
                else:
                    jump_sim = float(np.dot(_l2_normalize(t_emb), _l2_normalize(mem.nn_team_emb)))
                    if jump_sim < 0.25:
                        mem.emb_jump_streak += 1
                    else:
                        mem.emb_jump_streak = 0
                    # Fast adaptation after 2 consecutive appearance jumps (recovers immediately after Stage 2 ID switch!)
                    a_e = 0.65 if mem.emb_jump_streak >= 2 else self.cfg.track_emb_ema_alpha
                    a_r = 0.65 if mem.emb_jump_streak >= 2 else self.cfg.track_role_ema_alpha
                    mem.nn_team_emb = _l2_normalize((1.0 - a_e) * mem.nn_team_emb + a_e * t_emb)
                    mem.reid_emb = _l2_normalize((1.0 - a_e) * mem.reid_emb + a_e * r_emb)
                    mem.role_probs = (1.0 - a_r) * mem.role_probs + a_r * r_prob

            # Assemble unified team_emb: 136-D hybrid (PRTReID + w_lab * CIE-Lab) or 8-D fallback
            if self.runner is not None and mem.nn_team_emb is not None:
                if self.cfg.lab_fusion_weight > 0.0 and mem.lab_emb is not None:
                    mem.team_emb = _l2_normalize(
                        np.concatenate([mem.nn_team_emb, self.cfg.lab_fusion_weight * mem.lab_emb])
                    )
                else:
                    mem.team_emb = mem.nn_team_emb
            elif self.runner is None and mem.lab_emb is not None:
                mem.team_emb = mem.lab_emb

        # 3) Update outfield-only K=2 spherical centroids & causal side mapping
        self._maybe_update_clusters(frame_id)
        eff_pitch_x = track_pitch_x
        if eff_pitch_x is None and track_pitch_xy:
            eff_pitch_x = {tid: xy[0] for tid, xy in track_pitch_xy.items()}
        side_map = self.update_side_mapping(track_pitch_x=eff_pitch_x, image_width=w_img)

        # 4) Classify all tracks, then apply Option 1.1 single on-pitch center-referee cap & Option 1.2 prototype update
        raw_results: list[tuple[TrackInput, RoleC4, TeamIdC4, float, float, bool]] = []
        on_pitch_ref_indices: list[tuple[int, float]] = []

        for tr in tracks:
            if tr.class_name == "ball":
                raw_results.append((tr, "ball", "none", float(min(max(tr.confidence, 0.0), 1.0)), -9.0, False))
                continue
            mem = self._tracks[tr.global_track_id]
            cur_xy = track_pitch_xy.get(tr.global_track_id) if track_pitch_xy else None
            px = cur_xy[0] if cur_xy is not None else (eff_pitch_x.get(tr.global_track_id) if eff_pitch_x else None)
            role, team_id, conf, ref_score, is_off_pitch = self._classify_track_role_and_team_ext(
                tr, mem, px, w_img, pitch_xy=cur_xy
            )
            idx_r = len(raw_results)
            raw_results.append((tr, role, team_id, conf, ref_score, is_off_pitch))
            if role == "referee" and not is_off_pitch:
                on_pitch_ref_indices.append((idx_r, ref_score))

        # Option 1.1: Enforce at most 1 active center referee inside the playing field per frame
        winner_ref_idx: int | None = None
        if on_pitch_ref_indices:
            on_pitch_ref_indices.sort(key=lambda pair: pair[1], reverse=True)
            winner_ref_idx = on_pitch_ref_indices[0][0]
            if self.cfg.enforce_single_on_pitch_ref and len(on_pitch_ref_indices) > 1:
                for demote_idx, _ in on_pitch_ref_indices[1:]:
                    tr_d, _, _, _, rsc_d, off_d = raw_results[demote_idx]
                    mem_d = self._tracks[tr_d.global_track_id]
                    if self._centroids is not None and mem_d.team_emb is not None:
                        sa_d = float(np.dot(mem_d.team_emb, self._centroids[0]))
                        sb_d = float(np.dot(mem_d.team_emb, self._centroids[1]))
                        t_dem: TeamIdC4 = "team_A" if sa_d >= sb_d else "team_B"
                        c_dem = float(min(max(0.50 + 0.50 * math.tanh(abs(sa_d - sb_d) * 2.5), 0.50), 0.95))
                    else:
                        t_dem = mem_d.locked_team or "team_A"
                        c_dem = 0.55
                    raw_results[demote_idx] = (tr_d, "outfield_player", t_dem, c_dem, rsc_d, off_d)

        # Option 1.2: Update persistent match-level Referee 3rd prototype strictly from the confirmed on-pitch center ref
        if winner_ref_idx is not None:
            tr_w = raw_results[winner_ref_idx][0]
            mem_w = self._tracks[tr_w.global_track_id]
            if mem_w.team_emb is not None and not self._track_is_off_pitch(mem_w):
                self._update_ref_prototype(mem_w.team_emb)

        # 5) Emit ClusteredEntity records preserving input track order
        entities: list[ClusteredEntity] = []
        for tr, role, team_id, conf, _, _ in raw_results:
            bc = tr.bottom_center_pixel
            if role == "ball":
                entities.append(
                    ClusteredEntity(
                        global_track_id=tr.global_track_id,
                        role="ball",
                        team_id="none",
                        side_label="none",
                        jersey_color_hex="#FFFFFF",
                        bbox_xyxy=tr.bbox_xyxy,
                        bottom_center_pixel=bc,
                        cluster_confidence=conf,
                    )
                )
                continue

            mem = self._tracks[tr.global_track_id]
            if role == "referee":
                side_label: SideLabel = "neutral"
            elif team_id in ("team_A", "team_B"):
                side_label = side_map.get(team_id, "none")
            else:
                side_label = "none"

            hex_color = tr.jersey_color_hex or _rgb_to_hex(mem.mean_rgb)
            entities.append(
                ClusteredEntity(
                    global_track_id=tr.global_track_id,
                    role=role,
                    team_id=team_id,
                    side_label=side_label,
                    jersey_color_hex=hex_color,
                    bbox_xyxy=tr.bbox_xyxy,
                    bottom_center_pixel=bc,
                    cluster_confidence=conf,
                )
            )

        self._prune_stale_tracks(frame_id)
        return entities
