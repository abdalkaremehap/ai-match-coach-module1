class Tracklet:
    def __init__(self, track_id=None, frames=None, scores=None, bboxes=None, feats=None, roles=None):
        self.track_id = track_id
        self.parent_id = track_id
        self.scores = scores if isinstance(scores, list) else [scores] if scores is not None else []
        self.times = frames if isinstance(frames, list) else [frames] if frames is not None else []
        self.bboxes = bboxes if isinstance(bboxes, list) and bboxes and isinstance(bboxes[0], list) else [bboxes] if bboxes is not None else []
        self.features = feats if feats is not None else []
        if roles is not None:
            self.roles = roles if isinstance(roles, list) else [int(roles)]
        else:
            self.roles = []

    def append_det(self, frame, score, bbox, role=None):
        self.scores.append(score)
        self.times.append(frame)
        self.bboxes.append(bbox)
        if role is not None:
            self.roles.append(int(role))

    def append_feat(self, feat):
        self.features.append(feat)

    def extract(self, start, end):
        sub_roles = self.roles[start:end + 1] if self.roles else None
        subtrack = Tracklet(
            self.track_id,
            self.times[start:end + 1],
            self.scores[start:end + 1],
            self.bboxes[start:end + 1],
            self.features[start:end + 1] if self.features else None,
            roles=sub_roles,
        )
        return subtrack