import numpy as np
from loguru import logger


def build_box_info(dets, roles, img_w, img_h, h_pct=30, max_iou=0.3, margin=3, min_score=0.6):
    """{(frame, x1, y1): (role_code, is_good_crop)} for every input detection."""
    arrs = [np.asarray(d, np.float32).reshape(-1, 5) for d in dets]
    non_empty = [a[:, 3] - a[:, 1] for a in arrs if len(a)]
    if not non_empty:
        return {}
    hs = np.concatenate(non_empty)
    hmin = np.percentile(hs, h_pct)
    info = {}
    for f, (a, r) in enumerate(zip(arrs, roles), 1):
        if not len(a):
            continue
        x1, y1, x2, y2, s = a.T
        iw = np.clip(np.minimum(x2[:, None], x2) - np.maximum(x1[:, None], x1), 0, None)
        ih = np.clip(np.minimum(y2[:, None], y2) - np.maximum(y1[:, None], y1), 0, None)
        inter, area = iw * ih, (x2 - x1) * (y2 - y1)
        iou = inter / (area[:, None] + area - inter + 1e-9)
        np.fill_diagonal(iou, 0)
        ok = ((y2 - y1 >= hmin) & (iou.max(1) <= max_iou) & (s >= min_score) &
              (x1 > margin) & (y1 > margin) & (x2 < img_w - margin) & (y2 < img_h - margin))
        for k in range(len(a)):
            info[(f, round(float(x1[k]), 1), round(float(y1[k]), 1))] = (int(r[k]), bool(ok[k]))
    return info


def tracklet_role(t, info, min_conf=0.6):
    """Option 1.3: Confidence-weighted (score^2, score >= 0.6) role voting from STrack-carried roles."""
    if getattr(t, "roles", None) and len(t.roles) == len(t.times):
        scores = getattr(t, "scores", None)
        has_scores = scores is not None and len(scores) == len(t.roles)
        w_hi = np.zeros(3, dtype=np.float64)
        w_all = np.zeros(3, dtype=np.float64)
        for idx, r in enumerate(t.roles):
            ri = int(r)
            if 0 <= ri <= 2:
                sc = float(scores[idx]) if has_scores else 1.0
                w = max(sc, 0.05) ** 2
                w_all[ri] += w
                if sc >= min_conf:
                    w_hi[ri] += w
        if w_hi.sum() > 0.0:
            return int(w_hi.argmax())
        if w_all.sum() > 0.0:
            return int(w_all.argmax())
    if not t.times:
        return 0
    votes = [info.get((f, round(b[0], 1), round(b[1], 1)), (0, False))[0]
             for f, b in zip(t.times, t.bboxes)]
    return int(np.bincount(votes, minlength=3).argmax())


def _merged_tc(Ti, Ci, Tj, Cj):
    T = np.concatenate([Ti, Tj]); C = np.concatenate([Ci, Cj])
    lab = np.r_[np.zeros(len(Ti), bool), np.ones(len(Tj), bool)]
    o = np.argsort(T, kind="stable")
    return T[o], C[o], lab[o]


def _spatial_ok(Ti, Ci, Tj, Cj, max_x, max_y):
    """Check every exit->entry jump where the time-sorted sequence switches tracklet."""
    _, C, lab = _merged_tc(Ti, Ci, Tj, Cj)
    sw = np.flatnonzero(lab[1:] != lab[:-1])
    if not len(sw):
        return True
    d = np.abs(C[sw + 1] - C[sw])
    return bool((d[:, 0] <= max_x).all() and (d[:, 1] <= max_y).all())


def link(tracklets, info, thres, caps=None, max_x=None, max_y=None, min_good=5, renorm=False):
    """Agglomerative linking. caps=None -> GTA connector (merge while dist < thres).
    caps={role_code: N} -> ID cap (merge a role only while it has more than N tracklets
    AND the best legal pair is closer than thres). Never merges across roles or across
    overlapping frames. Returns new Tracklet objects; the inputs are not modified."""
    tids = [tid for tid in tracklets if len(tracklets[tid].times) > 0 and len(tracklets[tid].features) > 0]
    n = len(tids)
    if n == 0:
        return {}
    dim = np.asarray(tracklets[tids[0]].features[0]).shape[0]
    S = np.zeros((n, dim), np.float32); cnt = np.zeros(n, np.float32)
    role = np.zeros(n, int); T, C, fs = [], [], []
    for i, tid in enumerate(tids):
        t = tracklets[tid]
        F = np.asarray(t.features, np.float32)
        F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
        vr = [info.get((f, round(b[0], 1), round(b[1], 1)), (0, False))
              for f, b in zip(t.times, t.bboxes)]
        good = np.array([g for _, g in vr], bool)
        role[i] = tracklet_role(t, info)
        use = good if good.sum() >= min_good else np.ones(len(F), bool)   # fall back to all crops
        S[i] = F[use].sum(0); cnt[i] = use.sum()
        b = np.asarray(t.bboxes, np.float64)
        T.append(np.asarray(t.times)); C.append(np.c_[b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2])
        fs.append(set(int(x) for x in t.times))

    def means():
        M = S / cnt[:, None]
        return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9) if renorm else M
    M = means()

    t0 = np.array([x.min() for x in T]); t1 = np.array([x.max() for x in T])
    cand = np.triu((t0[:, None] <= t1[None, :]) & (t0[None, :] <= t1[:, None]), 1)
    blocked = role[:, None] != role[None, :]
    for i, j in zip(*np.nonzero(cand)):
        if not fs[i].isdisjoint(fs[j]):
            blocked[i, j] = blocked[j, i] = True
    np.fill_diagonal(blocked, True)

    D = (1.0 - M @ M.T).astype(np.float32)
    D[blocked] = np.inf
    alive = np.ones(n, bool); members = [[i] for i in range(n)]
    cap_n = {r: int((role == r).sum()) for r in range(3)}
    merges = vetoes = 0; max_d = 0.0
    while True:
        if caps is None:
            Dm = D
        else:
            need = np.array([cap_n[r] > caps.get(r, 10 ** 9) for r in range(3)])
            Dm = np.where(need[role][:, None], D, np.inf)
        i, j = divmod(int(np.argmin(Dm)), n)
        d = Dm[i, j]
        if not np.isfinite(d) or d >= thres:
            break
        if max_x is not None and not _spatial_ok(T[i], C[i], T[j], C[j], max_x, max_y):
            D[i, j] = D[j, i] = np.inf; vetoes += 1
            continue
        T[i], C[i], _ = _merged_tc(T[i], C[i], T[j], C[j])
        S[i] += S[j]; cnt[i] += cnt[j]; fs[i] |= fs[j]; members[i] += members[j]
        alive[j] = False; cap_n[role[i]] -= 1; merges += 1; max_d = max(max_d, float(d))
        blocked[i] |= blocked[j]; blocked[:, i] = blocked[i]; blocked[i, i] = True
        blocked[j] = True; blocked[:, j] = True
        M = means()                      # cheap; n x 512
        D[j] = np.inf; D[:, j] = np.inf
        row = (1.0 - M @ M[i]).astype(np.float32); row[blocked[i]] = np.inf
        D[i] = row; D[:, i] = row        # also clears old spatial vetoes for i

    cls = type(tracklets[tids[0]]); out = {}
    for i in np.flatnonzero(alive):
        ms = [tracklets[tids[m]] for m in members[i]]
        times = np.concatenate([np.asarray(m.times) for m in ms]); o = np.argsort(times, kind="stable")
        bx = np.concatenate([np.asarray(m.bboxes, np.float64) for m in ms])
        sc = np.concatenate([np.asarray(m.scores, np.float64) for m in ms])
        F = np.concatenate([np.asarray(m.features, np.float32) for m in ms])
        has_roles = all(getattr(m, "roles", None) and len(m.roles) == len(m.times) for m in ms)
        if has_roles:
            rl = np.concatenate([np.asarray(m.roles, np.int32) for m in ms])
            out[tids[i]] = cls(tids[i], times[o].tolist(), sc[o].tolist(), bx[o].tolist(), feats=list(F[o]), roles=rl[o].tolist())
        else:
            out[tids[i]] = cls(tids[i], times[o].tolist(), sc[o].tolist(), bx[o].tolist(), feats=list(F[o]))
    logger.info(f"  link(thres={thres}): {n} -> {len(out)} tracklets, {merges} merges, "
                f"{vetoes} spatial vetoes, max merge dist {max_d:.3f}")
    if caps:
        for r, c in caps.items():
            if cap_n[r] > c:
                logger.warning(f"  role {r}: still {cap_n[r]} > cap {c}; no legal merge under {thres}")
    return out