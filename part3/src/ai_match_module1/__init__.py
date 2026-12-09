"""AI Match Coach Assistant — Module 1, Part 3.

Stages 3, 4 & 5:
- Team & Role Clustering (PRTReID ONNX + Shadow/Stripe-Safe Fallback)
- Pitch Calibration (HRNetV2-W32/W48 + Z=0 USAC_MAGSAC++ + Pitch-Polygon LK Coasting)
- 2nd-Order SL(3) Lie-Algebra Homography Stabilization
- Guarded 2D Tactical Mapping, Ballistic Ball Coasting & FOV-Masked Formations
"""

__version__ = "0.1.0"

# Canonical FIFA Pitch Dimensions (meters) in right-handed camera-aligned world frame:
# +X right [0..105], +Y top-to-bottom [0..68], +Z downward (Z=0 turf, Z=-2.44m crossbar)
PITCH_LENGTH_M: float = 105.0
PITCH_WIDTH_M: float = 68.0
GOAL_HEIGHT_M: float = 2.44

__all__ = [
    "__version__",
    "PITCH_LENGTH_M",
    "PITCH_WIDTH_M",
    "GOAL_HEIGHT_M",
]