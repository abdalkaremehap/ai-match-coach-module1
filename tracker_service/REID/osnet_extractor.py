"""
Extract oracle GT boxes + OSNet embeddings for Deep-EIoU.
Run with:  python extract_osnet_features.py   (no arguments needed)
Edit the CONFIG block below.
"""
import os
import glob
import configparser
from collections import defaultdict
from typing import Dict, List, Set

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from OSnet_code import osnet_x1_0

# =========================== CONFIG ===========================
DATA_DIR = r"C:\soccernet_tracking_data\tracking-2023\test\test"
CKPT_PATH = r"C:\Users\aliha\Desktop\gp\Tracking\checkpoints\osnet_soccernet\best_model.pth"

_HERE = os.path.dirname(os.path.abspath(__file__))
DET_OUT_DIR = os.path.join(_HERE, "detection")
EMB_OUT_DIR = os.path.join(_HERE, "embedding")

BATCH_SIZE = 64
BOX_SCALE = 1.0          # keep 1.0: boxes stay in original pixels (1920x1080).
                         # Only change if your main.py really expects scaled boxes.
INCLUDE_BALL = False     # False = players/refs/GK only (ball ids removed)
MIN_BOX_SIZE = 0         # drop boxes with w or h below this (0 = keep all).
                         # If you use this, evaluate against a GT filtered the same way.
# ==============================================================

ROLE_OUT_DIR = os.path.join(_HERE, "role")
ROLE_PLAYER, ROLE_GK, ROLE_REF = 0, 1, 2

def get_track_roles(gameinfo_path):
    roles = {}
    cfg = configparser.ConfigParser()
    cfg.read(gameinfo_path)
    for key, val in cfg["Sequence"].items():
        if key.lower().startswith("trackletid_"):
            v = val.lower()
            tid = int(key.split("_")[1])
            roles[tid] = ROLE_GK if "goalkeeper" in v else ROLE_REF if "referee" in v else ROLE_PLAYER
    return roles

def load_osnet_checkpoint(ckpt_path: str, device: torch.device) -> torch.nn.Module:
    model = osnet_x1_0(num_classes=1000, pretrained=False)
    try:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:  # older PyTorch without weights_only
        checkpoint = torch.load(ckpt_path, map_location=device)

    state_dict = checkpoint
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model", "net"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state_dict = checkpoint[key]
                break

    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[7:]
        if k.startswith("classifier."):  # head size may differ after fine-tuning
            continue
        cleaned[k] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    bad_missing = [k for k in missing if not k.startswith("classifier.")]
    assert not bad_missing and not unexpected, (
        f"Weights did not load properly. Missing: {bad_missing[:5]} Unexpected: {list(unexpected)[:5]}"
    )
    print(f"Loaded OSNet weights from: {ckpt_path}")

    model.to(device)
    model.eval()
    return model


def get_ball_track_ids(gameinfo_path: str) -> Set[int]:
    """Tracklet IDs labelled 'ball' in gameinfo.ini."""
    ball_ids: Set[int] = set()
    if not os.path.exists(gameinfo_path):
        return ball_ids
    cfg = configparser.ConfigParser()
    cfg.read(gameinfo_path)
    if "Sequence" not in cfg:
        return ball_ids
    for key, val in cfg["Sequence"].items():
        if key.lower().startswith("trackletid_") and "ball" in val.lower():
            try:
                ball_ids.add(int(key.split("_")[1]))
            except (IndexError, ValueError):
                pass
    return ball_ids


def read_seqinfo(seqinfo_path: str) -> dict:
    cfg = configparser.ConfigParser()
    cfg.read(seqinfo_path)
    seq = cfg["Sequence"]
    return {
        "imDir": seq.get("imDir", "img1"),
        "seqLength": int(seq.get("seqLength", 750)),
        "imExt": seq.get("imExt", ".jpg"),
    }


def load_gt_boxes(gt_path: str, ignore_ids: Set[int], roles: Dict[int, int]) -> Dict[int, List[List[float]]]:
    """{frame_id: [[x1, y1, x2, y2, 1.0, role], ...]} from MOT gt.txt (tlwh on disk)."""
    frame_boxes = defaultdict(list)
    with open(gt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = line.split(",")
            frame_id, track_id = int(float(p[0])), int(float(p[1]))
            x, y, w, h = map(float, p[2:6])
            conf = float(p[6]) if len(p) > 6 else 1.0
            if track_id in ignore_ids or conf == 0:
                continue
            if MIN_BOX_SIZE and (w < MIN_BOX_SIZE or h < MIN_BOX_SIZE):
                continue
            frame_boxes[frame_id].append([x, y, x + w, y + h, 1.0, roles.get(track_id, 0)])
    return frame_boxes

def to_object_array(items: list) -> np.ndarray:
    """Always a 1-D object array, even if every frame has the same box count."""
    arr = np.empty(len(items), dtype=object)
    for i, x in enumerate(items):
        arr[i] = x
    return arr


@torch.no_grad()
def extract_sequence(seq_dir, model, transform, device):
    seq_name = os.path.basename(seq_dir)  # must match the folder name for evaluation
    info = read_seqinfo(os.path.join(seq_dir, "seqinfo.ini"))
    img_dir = os.path.join(seq_dir, info["imDir"])
    roles = get_track_roles(os.path.join(seq_dir, "gameinfo.ini"))
    ball_ids = get_ball_track_ids(os.path.join(seq_dir, "gameinfo.ini"))
    ignore = set() if INCLUDE_BALL else ball_ids
    gt_by_frame = load_gt_boxes(os.path.join(seq_dir, "gt", "gt.txt"), ignore, roles)
    print(f"[{seq_name}] ball ids found: {sorted(ball_ids)} (include_ball={INCLUDE_BALL})")

    all_dets, all_embs, all_roles = [], [], []
    for frame_id in range(1, info["seqLength"] + 1):
        boxes = gt_by_frame.get(frame_id, [])
        if not boxes:
            all_dets.append(np.empty((0, 5), dtype=np.float32))
            all_embs.append(np.empty((0, 1, 512), dtype=np.float32))
            all_roles.append(np.empty(0, dtype=np.int8))
            continue

        img_path = os.path.join(img_dir, f"{frame_id:06d}{info['imExt']}")
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Missing frame image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h_img, w_img = img_rgb.shape[:2]

        crops, valid_boxes, valid_roles = [], [], []
        for x1, y1, x2, y2, score, role in boxes:
            ix1 = max(0, min(int(round(x1)), w_img - 1))
            iy1 = max(0, min(int(round(y1)), h_img - 1))
            ix2 = max(ix1 + 1, min(int(round(x2)), w_img))
            iy2 = max(iy1 + 1, min(int(round(y2)), h_img))
            crop = img_rgb[iy1:iy2, ix1:ix2]
            if crop.size == 0:
                continue
            crops.append(transform(crop))
            valid_boxes.append([x1 * BOX_SCALE, y1 * BOX_SCALE,
                                x2 * BOX_SCALE, y2 * BOX_SCALE, score])
            valid_roles.append(int(role))

        if not valid_boxes:
            all_dets.append(np.empty((0, 5), dtype=np.float32))
            all_embs.append(np.empty((0, 1, 512), dtype=np.float32))
            all_roles.append(np.empty(0, dtype=np.int8))
            continue

        feats_all = []
        for i in range(0, len(crops), BATCH_SIZE):
            batch = torch.stack(crops[i:i + BATCH_SIZE]).to(device)
            feats = model(batch)
            assert feats.dim() == 2 and feats.shape[1] == 512, f"Unexpected feature shape {tuple(feats.shape)}"
            feats_all.append(F.normalize(feats, p=2, dim=1).cpu().numpy())

        feats_np = np.concatenate(feats_all, axis=0).astype(np.float32)   # (N, 512)
        all_dets.append(np.asarray(valid_boxes, dtype=np.float32))        # (N, 5)
        all_embs.append(feats_np[:, None, :])                             # (N, 1, 512)
        all_roles.append(np.asarray(valid_roles, dtype=np.int8))          # (N,)

    os.makedirs(DET_OUT_DIR, exist_ok=True)
    os.makedirs(EMB_OUT_DIR, exist_ok=True)
    os.makedirs(ROLE_OUT_DIR, exist_ok=True)
    det_path = os.path.join(DET_OUT_DIR, f"{seq_name}.npy")
    emb_path = os.path.join(EMB_OUT_DIR, f"{seq_name}.npy")
    role_path = os.path.join(ROLE_OUT_DIR, f"{seq_name}.npy")
    np.save(det_path, to_object_array(all_dets), allow_pickle=True)
    np.save(emb_path, to_object_array(all_embs), allow_pickle=True)
    np.save(role_path, to_object_array(all_roles), allow_pickle=True)
    print(f"[{seq_name}] saved {len(all_dets)} frames -> {det_path}, {emb_path} & {role_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    model = load_osnet_checkpoint(CKPT_PATH, device)

    # Must match the preprocessing used when you fine-tuned OSNet
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    seq_dirs = sorted(d for d in glob.glob(os.path.join(DATA_DIR, "SNMOT-*")) if os.path.isdir(d))
    if not seq_dirs:
        raise FileNotFoundError(f"No SNMOT-* folders found under: {DATA_DIR}")

    print(f"Found {len(seq_dirs)} sequences in {DATA_DIR}")
    for seq_dir in seq_dirs:
        extract_sequence(seq_dir, model, transform, device)


if __name__ == "__main__":
    main()