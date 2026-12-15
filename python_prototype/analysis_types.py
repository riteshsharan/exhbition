"""Shared dataclasses and constants for the Penalty Kick Analyser.

Named `analysis_types.py` (rather than `types.py`) so it never shadows Python's
standard-library `types` module when `python_prototype/` is on `sys.path`.
Has zero imports from `pose_analyser`, `cv2`, `ultralytics`, or `numpy`, so
`scoring.py` and unit tests can import it standalone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


Point2D = Tuple[float, float]

IMPACT_FOOT_ANGLE_NOTE = (
    "Impact Foot Angle is measured from the knee-to-ankle vector relative to horizontal ground "
    "(0 deg = horizontal, 90 deg = pointing down). COCO-17 has no toe keypoint, so this is a "
    "shank-angle proxy, not true foot flexion."
)


@dataclass
class BallFrameDetection:
    frame_index: int
    timestamp_sec: float
    bbox_xyxy: Tuple[float, float, float, float]
    center_xy: Tuple[float, float]
    confidence: float
    displacement_px: Optional[float] = None
    dt_sec: Optional[float] = None
    speed_px_s: Optional[float] = None
    smoothed_speed_px_s: Optional[float] = None
    rejected_outlier: bool = False
    in_flight: bool = False
    apparent_radius_px: Optional[float] = None


@dataclass
class BallAnalysisSummary:
    detections: Dict[int, BallFrameDetection]
    detected_frames: int
    total_processed_frames: int
    peak_speed_px_s: Optional[float]
    peak_speed_frame: Optional[int]
    mean_speed_px_s: Optional[float]
    total_path_length_px: float
    used_real_timestamps: bool
    launch_frame: Optional[int] = None
    launch_time_sec: Optional[float] = None
    in_flight_frames: int = 0
    longest_flight_gap: int = 0
    shake_frame_count: int = 0
    tracking_confidence: str = "HIGH"  # "HIGH" or "LOW"
    peak_speed_flagged_low_conf: bool = False


@dataclass
class PoseFrameMetrics:
    frame_index: int
    timestamp_sec: float
    keypoints_xy: Any  # np.ndarray of shape (17, 2)
    keypoints_conf: Any  # np.ndarray of shape (17,)
    torso_inclination_deg: Optional[float]
    _left_knee_angle_deg: Optional[float]
    _right_knee_angle_deg: Optional[float]
    _left_ankle_speed_px_s: Optional[float] = None
    _right_ankle_speed_px_s: Optional[float] = None


@dataclass
class PoseAnalysisSummary:
    frames: Dict[int, PoseFrameMetrics]
    detected_frames: int
    total_processed_frames: int
    mean_torso_inclination_deg: Optional[float]
    max_torso_inclination_deg: Optional[float]
    impact_knee_min_deg: Optional[float]
    impact_knee_max_deg: Optional[float]
    plant_knee_mean_deg: Optional[float]
    impact_foot_peak_speed_px_s: Optional[float]
    impact_foot_angle_deg: Optional[float]
    impact_foot_angle_frame: Optional[int]
    plant_foot_total_shift_px: Optional[float]
    impact_foot_total_travel_px: Optional[float]
    metrics_window_frames: int = 0
    impact_leg_method: str = "launch_proximity"
    # Internal COCO slot ("left" / "right" / None) used ONLY to highlight skeleton edges;
    # NEVER displayed in UI, JSON reports, or scoring logic.
    _impact_leg_slot: Optional[str] = None


@dataclass
class GoalDetectionResult:
    status: str  # "GOAL", "NO_GOAL", "UNCERTAIN", "NOT_CALIBRATED"
    reason: str
    confidence: str  # "HIGH", "MEDIUM", "LOW", "N/A"
    spot_label: Optional[str] = None
    crossing_frame: Optional[int] = None
    crossing_xy: Optional[Point2D] = None
    crossing_uv: Optional[Point2D] = None
    entry_mode: Optional[str] = None
    limitations: List[str] = field(default_factory=list)
    diagnostics: Dict[str, object] = field(default_factory=dict)

    def to_display_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "reason": self.reason,
            "confidence": self.confidence,
            "spot_label": self.spot_label,
            "crossing_frame": self.crossing_frame,
            "crossing_xy": [round(self.crossing_xy[0], 1), round(self.crossing_xy[1], 1)]
            if self.crossing_xy is not None
            else None,
            "crossing_uv": [round(self.crossing_uv[0], 3), round(self.crossing_uv[1], 3)]
            if self.crossing_uv is not None
            else None,
            "entry_mode": self.entry_mode,
            "limitations": list(self.limitations),
            "diagnostics": dict(self.diagnostics),
        }
