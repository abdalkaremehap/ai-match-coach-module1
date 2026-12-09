import numpy as np
from collections import deque
from tracker import matching
from tracker.basetrack import BaseTrack, TrackState


import cv2
from optmizations.cmc import SoccerNetConditionalCMC


class STrack(BaseTrack):


    def __init__(self, tlwh, score, feat=None, feat_history=30, cls_id=0):

        # wait activate
        self._tlwh = np.asarray(tlwh, dtype=np.float64)

        self.is_activated = False

        self.last_tlwh = self._tlwh

        self.score = score
        self.cls_id = int(cls_id)
        self.tracklet_len = 0

        self.smooth_feat = None
        self.curr_feat = None
        if feat is not None:
            self.update_features(feat)
        self.features = deque([], maxlen=feat_history)

        self.times = []
        self.alpha = 0.9

    def update_features(self, feat):
        if feat is None:
            return
        feat = np.asarray(feat, dtype=np.float32)
        if not np.all(np.isfinite(feat)):
            return
        norm = float(np.linalg.norm(feat))
        if norm <= 1e-8:
            return
        feat = feat / norm
        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            self.smooth_feat = self.alpha * self.smooth_feat + (1 - self.alpha) * feat
        snorm = float(np.linalg.norm(self.smooth_feat))
        if snorm > 1e-8:
            self.smooth_feat = self.smooth_feat / snorm

    def activate(self, frame_id):
        """Start a new tracklet"""

        self.track_id = self.next_id()

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):

        self.last_tlwh = new_track.tlwh

        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
            self.features.append(new_track.curr_feat)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score
        self.cls_id = int(new_track.cls_id)

    def update(self, new_track, frame_id):
        """
        Update a matched track
        :type new_track: STrack
        :type frame_id: int
        :return:
        """
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh

        self.last_tlwh = new_tlwh

        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
            self.features.append(new_track.curr_feat)
            self.times.append(frame_id)

        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score
        self.cls_id = int(new_track.cls_id)

    @property
    def tlwh(self):
        """Get current position in bounding box format `(top left x, top left y,
                width, height)`.
        """
        return self.last_tlwh.copy()


    @property
    def tlbr(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @property
    def last_tlbr(self):
        ret = self.last_tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret

    def __repr__(self):
        return 'OT_{}_({}-{})'.format(self.track_id, self.start_frame, self.end_frame)


class Deep_EIoU(object):
    def __init__(self, args, frame_rate=30):

        self.tracked_stracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]
        BaseTrack.clear_count()

        self.frame_id = 0
        self.args = args

        self.track_high_thresh = args.track_high_thresh
        self.track_low_thresh = args.track_low_thresh
        self.new_track_thresh = args.new_track_thresh

        self.buffer_size = int(frame_rate / 30.0 * args.track_buffer)
        self.max_time_lost = self.buffer_size


        # ReID module
        self.proximity_thresh = args.proximity_thresh
        self.appearance_thresh = args.appearance_thresh

        # Set your config flags/attributes directly here or via args
        self.use_cmc = getattr(args, "use_cmc", True)
        self.cmc = SoccerNetConditionalCMC(downscale=4) if self.use_cmc else None
        self.last_cmc_matrix = np.eye(2, 3, dtype=np.float32)
        self.last_removed_stracks = []

    def update(self, output_results, embedding, img_bgr=None, cls_ids=None, gray_small=None, pitch_mask_small=None):

        '''
        output_results : [x1,y1,x2,y2,score] type:ndarray
        embedding : [emb1,emb2,...] dim:512
        cls_ids : optional 1D int array of role/class codes (0:player, 1:gk, 2:ref)
        '''

        self.frame_id += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if len(output_results):
            if output_results.shape[1] == 5:
                scores = output_results[:, 4]
                bboxes = output_results[:, :4]  # x1y1x2y2
            elif output_results.shape[1] == 7:
                scores = output_results[:, 4] * output_results[:, 5]
                bboxes = output_results[:, :4]  # x1y1x2y2
            else:
                raise ValueError('Wrong detection size {}'.format(output_results.shape[1]))

            if cls_ids is None:
                cls_arr = np.zeros(len(scores), dtype=np.int32)
            else:
                cls_arr = np.asarray(cls_ids, dtype=np.int32).reshape(-1)

            # Remove bad detections (inclusive >= so exact low_thresh is retained)
            lowest_inds = scores >= self.track_low_thresh
            bboxes = bboxes[lowest_inds]
            scores = scores[lowest_inds]
            cls_arr = cls_arr[lowest_inds]

            # Find high threshold detections (inclusive >= fixes exact score == 0.6 drop!)
            remain_inds = scores >= self.args.track_high_thresh
            dets = bboxes[remain_inds]
            scores_keep = scores[remain_inds]
            cls_keep = cls_arr[remain_inds]

            if self.args.with_reid:
                embedding = embedding[lowest_inds]
                features_keep = embedding[remain_inds]

        else:
            bboxes = []
            scores = []
            cls_arr = np.zeros(0, dtype=np.int32)
            dets = []
            scores_keep = []
            cls_keep = []
            features_keep = []

        if len(dets) > 0:
            '''Detections'''
            if self.args.with_reid:
                detections = [STrack(STrack.tlbr_to_tlwh(tlbr), s, f, cls_id=c) for
                              (tlbr, s, f, c) in zip(dets, scores_keep, features_keep, cls_keep)]
            else:
                detections = [STrack(STrack.tlbr_to_tlwh(tlbr), s, cls_id=c) for
                              (tlbr, s, c) in zip(dets, scores_keep, cls_keep)]
        else:
            detections = []

        ''' Add newly detected tracklets to tracked_stracks'''
        unconfirmed = []
        tracked_stracks = []  # type: list[STrack]
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        # CMC (exposed via self.last_cmc_matrix; accepts shared 480x270 gray & Stage 4A pitch mask!)
        if self.use_cmc and self.cmc is not None and img_bgr is not None:
            det_tlbr_for_mask = bboxes if len(bboxes) > 0 else None
            M = self.cmc.update(
                img_bgr,
                oracle_boxes_tlbr=det_tlbr_for_mask,
                gray_small=gray_small,
                pitch_mask_small=pitch_mask_small,
            )
            self.last_cmc_matrix = M
            for t in tracked_stracks:
                t.last_tlwh = apply_affine_tlwh(t.last_tlwh, M)
            for t in self.lost_stracks:
                t.last_tlwh = apply_affine_tlwh(t.last_tlwh, M)
            for t in unconfirmed:
                t.last_tlwh = apply_affine_tlwh(t.last_tlwh, M)
        else:
            self.last_cmc_matrix = np.eye(2, 3, dtype=np.float32)


        ''' Step 2: First association, with high score detection boxes'''
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)

        # Associate with high score detection boxes
        num_iteration = 2
        init_expand_scale = 0.7
        expand_scale_step = 0.1

        for iteration in range(num_iteration):

            cur_expand_scale = init_expand_scale + expand_scale_step * iteration

            ious_dists = matching.eiou_distance(strack_pool, detections, cur_expand_scale)
            ious_dists_mask = (ious_dists > self.proximity_thresh)

            if self.args.with_reid:
                emb_dists = matching.embedding_distance(strack_pool, detections) / 2.0
                emb_dists[emb_dists > self.appearance_thresh] = 1.0
                emb_dists[ious_dists_mask] = 1.0
                dists = np.minimum(ious_dists, emb_dists)
            else:
                dists = ious_dists

            matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.args.match_thresh)

            for itracked, idet in matches:
                track = strack_pool[itracked]
                det = detections[idet]
                if track.state == TrackState.Tracked:
                    track.update(detections[idet], self.frame_id)
                    activated_starcks.append(track)
                else:
                    track.re_activate(det, self.frame_id, new_id=False)
                    refind_stracks.append(track)

            strack_pool = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
            detections = [detections[i] for i in u_detection]

        ''' Step 3: Second association, with low score detection boxes'''
        if len(scores):
            inds_high = scores < self.args.track_high_thresh
            inds_low = scores >= self.args.track_low_thresh
            inds_second = np.logical_and(inds_low, inds_high)
            dets_second = bboxes[inds_second]
            scores_second = scores[inds_second]
            cls_second = cls_arr[inds_second]
            if self.args.with_reid:
                features_second = embedding[inds_second]
        else:
            dets_second = []
            scores_second = []
            cls_second = []
            features_second = []

        # association the untrack to the low score detections (Pass 2: pure EIoU, NEVER corrupt ReID gallery!)
        if len(dets_second) > 0:
            '''Detections'''
            detections_second = [STrack(STrack.tlbr_to_tlwh(tlbr), s, cls_id=c) for
                                 (tlbr, s, c) in zip(dets_second, scores_second, cls_second)]
        else:
            detections_second = []

        r_tracked_stracks = strack_pool
        dists = matching.eiou_distance(r_tracked_stracks, detections_second, expand=0.5)
        matches, u_track, u_detection_second = matching.linear_assignment(dists, thresh=0.5)
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        for it in u_track:
            track = r_tracked_stracks[it]
            if not track.state == TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        '''Deal with unconfirmed tracks, usually tracks with only one beginning frame'''
        ious_dists = matching.eiou_distance(unconfirmed, detections, 0.5)
        ious_dists_mask = (ious_dists > self.proximity_thresh)

        if self.args.with_reid:
            emb_dists = matching.embedding_distance(unconfirmed, detections) / 2.0

            emb_dists[emb_dists > self.appearance_thresh] = 1.0
            emb_dists[ious_dists_mask] = 1.0
            dists = np.minimum(ious_dists, emb_dists)
        else:
            dists = ious_dists

        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_starcks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        """ Step 4: Init new stracks"""
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.new_track_thresh:
                continue

            track.activate( self.frame_id)
            activated_starcks.append(track)

        """ Step 5: Update state"""
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        """ Merge """
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        self.last_removed_stracks = removed_stracks
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)
        output_stracks = [track for track in self.tracked_stracks]

        return output_stracks


def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.track_id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[t.track_id] = t
    for t in tlistb:
        tid = t.track_id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb):
    pdist = matching.iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if not i in dupa]
    resb = [t for i, t in enumerate(stracksb) if not i in dupb]
    return resa, resb


def apply_affine_tlwh(tlwh, M):
  """Warp a [x, y, w, h] box using a 2x3 affine matrix M in full-frame pixel coords."""
  if M is None or np.allclose(M, np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)):
    return np.asarray(tlwh, dtype=np.float64).copy()

  x, y, w, h = tlwh
  corners = np.array(
      [
          [x, y, 1.0],
          [x + w, y, 1.0],
          [x + w, y + h, 1.0],
          [x, y + h, 1.0],
      ],
      dtype=np.float64,
  )  # (4, 3)

  warped = corners @ M.T  # (4, 2)
  x1 = warped[:, 0].min()
  y1 = warped[:, 1].min()
  x2 = warped[:, 0].max()
  y2 = warped[:, 1].max()
  return np.array([x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], dtype=np.float64)


