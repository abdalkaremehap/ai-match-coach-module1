"""
Global Tracklet Association (GTA): Splitter + Connector.
Run with:  python refine_tracklets.py   (no arguments needed)
Place this file next to Tracklet.py.
"""
import os
import pickle
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch
from loguru import logger
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from Tracklet import Tracklet

# =========================== CONFIG ===========================
ROOT_PATH = os.environ.get("TRACK_ROOT", "")
TRACK_SRC = os.path.join(ROOT_PATH, "SCT_Tracklets") if ROOT_PATH else ""

args = SimpleNamespace(
    dataset="SoccerNet",        # only used in the output folder name
    tracker="DeepEIoU",         # only used in the output folder name
    use_split=True,             # run the Splitter
    use_connect=True,           # run the Connector
    min_len=100,                # tracklets shorter than this are never split
    eps=0.6,                    # DBSCAN neighbor distance
    min_samples=5,              # DBSCAN min samples
    max_k=3,                    # max clusters per tracklet
    spatial_factor=0.7,         # beta (1.0 = effectively no spatial veto)
    merge_dist_thres=0.7,       # alpha, Connector merge threshold
)
# ==============================================================


def find_consecutive_segments(track_times):
    """Return (start_index, end_index) pairs of consecutive-frame segments."""
    segments = []
    start_index = 0
    end_index = 0
    for i in range(1, len(track_times)):
        if track_times[i] == track_times[end_index] + 1:
            end_index = i
        else:
            segments.append((start_index, end_index))
            start_index = i
            end_index = i
    segments.append((start_index, end_index))
    return segments


def query_subtracks(seg1, seg2, track1, track2):
    """Pair up segments from two tracks into subtracks sorted by time."""
    subtracks = []
    while seg1 and seg2:
        s1_start, s1_end = seg1[0]
        s2_start, s2_end = seg2[0]

        subtrack_1 = track1.extract(s1_start, s1_end)
        subtrack_2 = track2.extract(s2_start, s2_end)

        s1_startFrame = track1.times[s1_start]
        s2_startFrame = track2.times[s2_start]

        if s1_startFrame < s2_startFrame:
            assert track1.times[s1_end] <= s2_startFrame
            subtracks.append(subtrack_1)
            subtracks.append(subtrack_2)
        else:
            assert s1_startFrame >= track2.times[s2_end]
            subtracks.append(subtrack_2)
            subtracks.append(subtrack_1)
        seg1.pop(0)
        seg2.pop(0)

    seg_remain = seg1 if seg1 else seg2
    track_remain = track1 if seg1 else track2
    while seg_remain:
        s_start, s_end = seg_remain[0]
        if (s_end - s_start) < 30:
            seg_remain.pop(0)
            continue
        subtracks.append(track_remain.extract(s_start, s_end))
        seg_remain.pop(0)

    return subtracks


def get_spatial_constraints(tid2track, factor):
    """Max horizontal / vertical extent of box centers in the sequence, scaled by factor."""
    min_x = float('inf')
    max_x = -float('inf')
    min_y = float('inf')
    max_y = -float('inf')

    for track in tid2track.values():
        for bbox in track.bboxes:
            assert len(bbox) == 4
            x, y, w, h = bbox[0:4]
            x += w / 2
            y += h / 2
            min_x = min(min_x, x)
            max_x = max(max_x, x)
            min_y = min(min_y, y)
            max_y = max(max_y, y)

    if not np.isfinite(min_x) or not np.isfinite(max_x):
        return 1e9, 1e9
    return abs(max_x - min_x) * factor, abs(max_y - min_y) * factor


def get_distance_matrix(tid2track):
    """Symmetric tracklet-to-tracklet distance matrix."""
    Dist = np.zeros((len(tid2track), len(tid2track)))

    for i, (track1_id, track1) in enumerate(tid2track.items()):
        assert len(track1.times) == len(track1.bboxes)
        for j, (track2_id, track2) in enumerate(tid2track.items()):
            if j < i:
                Dist[i][j] = Dist[j][i]
            else:
                Dist[i][j] = get_distance(track1_id, track2_id, track1, track2)
    return Dist


def get_distance(track1_id, track2_id, track1, track2):
    """Mean pairwise cosine distance; 1 if the tracklets overlap in time."""
    assert track1_id == track1.track_id and track2_id == track2.track_id
    doesOverlap = False
    if track1_id != track2_id:
        doesOverlap = set(track1.times) & set(track2.times)
    if doesOverlap:
        return 1
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        f1 = torch.tensor(np.stack(track1.features), dtype=torch.float32).to(device)
        f2 = torch.tensor(np.stack(track2.features), dtype=torch.float32).to(device)
        count1 = len(f1)
        count2 = len(f2)

        num = torch.matmul(f1, f2.T)
        n1 = torch.norm(f1, p=2, dim=1, keepdim=True)
        n2 = torch.norm(f2, p=2, dim=1, keepdim=True)
        den = torch.matmul(n1, n2.T)
        cos_Dist = 1 - num / den

        return cos_Dist.sum() / (count1 * count2)


def check_spatial_constraints(trk_1, trk_2, max_x_range, max_y_range):
    """True if every exit -> entry jump between the two tracklets is within range."""
    inSpatialRange = True
    seg_1 = find_consecutive_segments(trk_1.times)
    seg_2 = find_consecutive_segments(trk_2.times)

    subtracks = query_subtracks(seg_1, seg_2, trk_1, trk_2)
    subtrack_1st = subtracks.pop(0)
    while subtracks:
        subtrack_2nd = subtracks.pop(0)
        if subtrack_1st.parent_id == subtrack_2nd.parent_id:
            subtrack_1st = subtrack_2nd
            continue
        x_1, y_1, w_1, h_1 = subtrack_1st.bboxes[-1][0: 4]
        x_2, y_2, w_2, h_2 = subtrack_2nd.bboxes[0][0: 4]
        x_1 += w_1 / 2
        y_1 += h_1 / 2
        x_2 += w_2 / 2
        y_2 += h_2 / 2
        dx = abs(x_1 - x_2)
        dy = abs(y_1 - y_2)

        if dx > max_x_range or dy > max_y_range:
            inSpatialRange = False
            break
        else:
            subtrack_1st = subtrack_2nd
    return inSpatialRange


def merge_tracklets(tracklets, Dist, max_x_range=None, max_y_range=None, merge_dist_thres=None):
    """Hierarchical merging of tracklets (the Connector)."""
    idx2tid = {idx: tid for idx, tid in enumerate(tracklets.keys())}

    diagonal_mask = np.eye(Dist.shape[0], dtype=bool)
    non_diagonal_mask = ~diagonal_mask
    while np.any(Dist[non_diagonal_mask] < merge_dist_thres):
        min_index = np.argmin(Dist[non_diagonal_mask])
        min_value = np.min(Dist[non_diagonal_mask])
        masked_indices = np.where(non_diagonal_mask)
        track1_idx, track2_idx = masked_indices[0][min_index], masked_indices[1][min_index]

        assert min_value == Dist[track1_idx, track2_idx] == Dist[track2_idx, track1_idx], "Values should match!"

        track1 = tracklets[idx2tid[track1_idx]]
        track2 = tracklets[idx2tid[track2_idx]]

        inSpatialRange = check_spatial_constraints(track1, track2, max_x_range, max_y_range)
        if inSpatialRange:
            track1.features += track2.features
            track1.times += track2.times
            track1.bboxes += track2.bboxes
            track1.scores += track2.scores

            tracklets[idx2tid[track1_idx]] = track1
            tracklets.pop(idx2tid[track2_idx])

            Dist = np.delete(Dist, track2_idx, axis=0)
            Dist = np.delete(Dist, track2_idx, axis=1)
            idx2tid = {idx: tid for idx, tid in enumerate(tracklets.keys())}

            for idx in range(Dist.shape[0]):
                Dist[track1_idx, idx] = get_distance(idx2tid[track1_idx], idx2tid[idx],
                                                     tracklets[idx2tid[track1_idx]], tracklets[idx2tid[idx]])
                Dist[idx, track1_idx] = Dist[track1_idx, idx]

            diagonal_mask = np.eye(Dist.shape[0], dtype=bool)
            non_diagonal_mask = ~diagonal_mask
        else:
            # veto this pair so the loop moves on
            Dist[track1_idx, track2_idx], Dist[track2_idx, track1_idx] = merge_dist_thres, merge_dist_thres
    return tracklets


def detect_id_switch(embs, eps=None, min_samples=None, max_clusters=None):
    """DBSCAN on one tracklet's embeddings. Returns (more_than_one_cluster, labels)."""

    embs = np.stack(embs)

    scaler = StandardScaler()
    embs_scaled = scaler.fit_transform(embs)

    db = DBSCAN(eps=eps, min_samples=min_samples, metric='cosine').fit(embs_scaled)
    labels = db.labels_

    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels != -1]

    if -1 in labels and len(unique_labels) > 1:
        cluster_centers = np.array([embs_scaled[labels == label].mean(axis=0) for label in unique_labels])
        noise_indices = np.where(labels == -1)[0]
        for idx in noise_indices:
            distances = cdist([embs_scaled[idx]], cluster_centers, metric='cosine')
            nearest_cluster = np.argmin(distances)
            labels[idx] = list(unique_labels)[nearest_cluster]

    n_clusters = len(unique_labels)

    if max_clusters and n_clusters > max_clusters:
        while n_clusters > max_clusters:
            cluster_centers = np.array([embs_scaled[labels == label].mean(axis=0) for label in unique_labels])
            distance_matrix = cdist(cluster_centers, cluster_centers, metric='cosine')
            np.fill_diagonal(distance_matrix, np.inf)

            min_dist_idx = np.unravel_index(np.argmin(distance_matrix), distance_matrix.shape)
            c1, c2 = unique_labels[min_dist_idx[0]], unique_labels[min_dist_idx[1]]

            labels[labels == c2] = c1
            unique_labels = np.unique(labels)
            unique_labels = unique_labels[unique_labels != -1]
            n_clusters = len(unique_labels)

    return n_clusters > 1, labels


def split_tracklets(tmp_trklets, eps=None, max_k=None, min_samples=None, len_thres=None):
    """Split every long-enough tracklet into one tracklet per DBSCAN cluster (the Splitter)."""
    if not tmp_trklets:
        return {}
    new_id = max(tmp_trklets.keys()) + 1
    tracklets = defaultdict()
    for tid in tqdm(sorted(list(tmp_trklets.keys())), total=len(tmp_trklets), desc="Splitting tracklets"):
        trklet = tmp_trklets[tid]
        if len(trklet.times) < len_thres:
            tracklets[tid] = trklet
        else:
            embs = np.stack(trklet.features)
            frames = np.array(trklet.times)
            bboxes = np.stack(trklet.bboxes)
            scores = np.array(trklet.scores)
            has_roles = bool(getattr(trklet, "roles", None) and len(trklet.roles) == len(trklet.times))
            roles = np.array(trklet.roles, dtype=np.int32) if has_roles else None
            id_switch_detected, clusters = detect_id_switch(embs, eps=eps, min_samples=min_samples,
                                                            max_clusters=max_k)
            if not id_switch_detected:
                tracklets[tid] = trklet
            else:
                for label in set(clusters):
                    if label == -1:
                        continue
                    mask = (clusters == label)
                    tmp_embs = embs[mask]
                    tmp_frames = frames[mask]
                    tmp_bboxes = bboxes[mask]
                    tmp_scores = scores[mask]
                    tmp_roles = roles[mask].tolist() if roles is not None else None
                    assert new_id not in tmp_trklets

                    tracklets[new_id] = Tracklet(new_id, tmp_frames.tolist(), tmp_scores.tolist(),
                                                 tmp_bboxes.tolist(), feats=list(tmp_embs), roles=tmp_roles)
                    new_id += 1

    assert len(tracklets) >= len(tmp_trklets)
    return tracklets


def save_results(sct_output_path, tracklets):
    """Write the final tracklets as a MOT txt file (IDs renumbered 1..N)."""
    results = []
    for i, tid in enumerate(sorted(tracklets.keys())):
        track = tracklets[tid]
        tid = i + 1
        for instance_idx, frame_id in enumerate(track.times):
            bbox = track.bboxes[instance_idx]
            results.append([frame_id, tid, bbox[0], bbox[1], bbox[2], bbox[3], 1, -1, -1, -1])
    results = sorted(results, key=lambda x: x[0])
    txt_results = [
        f"{l[0]},{l[1]},{l[2]:.2f},{l[3]:.2f},{l[4]:.2f},{l[5]:.2f},{l[6]},{l[7]},{l[8]},{l[9]}\n"
        for l in results
    ]
    with open(sct_output_path, 'w') as f:
        f.writelines(txt_results)
    logger.info(f"save SCT results to {sct_output_path}")


def main():
    if args.use_split and args.use_connect:
        process = "Split+Connect"
    elif args.use_split:
        process = "Split"
    elif args.use_connect:
        process = "Connect"
    else:
        raise ValueError("use_split and use_connect are both False; enable at least use_connect.")

    seq_tracks_dir = TRACK_SRC
    data_path = os.path.dirname(seq_tracks_dir)
    seqs_tracks = sorted(f for f in os.listdir(seq_tracks_dir) if f.endswith(".pkl"))
    if not seqs_tracks:
        raise FileNotFoundError(f"No .pkl files in {seq_tracks_dir}")

    sct_name = (f'{args.tracker}_{args.dataset}_{process}_eps{args.eps}_minSamples{args.min_samples}'
                f'_K{args.max_k}_mergeDist{args.merge_dist_thres}_spatial{args.spatial_factor}')
    out_dir = os.path.join(data_path, sct_name)
    os.makedirs(out_dir, exist_ok=True)

    for seq_idx, seq in enumerate(seqs_tracks):
        seq_name = seq.split('.')[0]
        logger.info(f"Processing seq {seq_idx + 1} / {len(seqs_tracks)}: {seq_name}")
        with open(os.path.join(seq_tracks_dir, seq), 'rb') as pkl_f:
            tmp_trklets = pickle.load(pkl_f)

        max_x_range, max_y_range = get_spatial_constraints(tmp_trklets, args.spatial_factor)

        if args.use_split:
            print(f"---- Tracklets before splitting: {len(tmp_trklets)} ----")
            splitTracklets = split_tracklets(tmp_trklets, eps=args.eps, max_k=args.max_k,
                                             min_samples=args.min_samples, len_thres=args.min_len)
        else:
            splitTracklets = tmp_trklets

        Dist = get_distance_matrix(splitTracklets)
        print(f"---- Tracklets before merging: {len(splitTracklets)} ----")

        mergedTracklets = merge_tracklets(splitTracklets, Dist, max_x_range=max_x_range,
                                          max_y_range=max_y_range, merge_dist_thres=args.merge_dist_thres)
        print(f"---- Tracklets after merging: {len(mergedTracklets)} ----")

        save_results(os.path.join(out_dir, f'{seq_name}.txt'), mergedTracklets)


if __name__ == "__main__":
    main()