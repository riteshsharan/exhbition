"""Central configuration for the Single-Player Penalty Kick Analyser (beta v2).

Football (soccer) penalties only — single stationary camera, live recording,
click-to-select ball tracking (ball_tracker.py) + YOLOv8n-Pose body analysis.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Union


@dataclass
class AnalyserConfig:
    # Live stationary camera source (never file uploads):
    # - int (e.g. 0 or 1): USB webcam, DroidCam virtual camera, or Iriun Webcam
    # - str (e.g. "http://192.168.1.50:8080/video"): IP Webcam / RTSP stream
    camera_source: Union[int, str] = 0

    # Pose estimation model (must exist locally for offline exhibition operation)
    pose_model_path: str = "yolov8n-pose.pt"

    # CPU-friendly inference knobs for Intel Core i3-1215U (8 GB RAM)
    # Default 480 balances pose accuracy and ~15 s total analysis time on CPU.
    pose_imgsz: int = 480
    device: str = "cpu"
    frame_stride: int = 1  # Pose frame stride inside kick window (ball tracker always sees every frame)

    # Automatic kick window around ball launch (stationary -> flying)
    kick_window_before_sec: float = 0.7
    kick_window_after_sec: float = 0.5

    # Tighter biomechanics aggregation sub-window around ball launch
    pose_metrics_before_sec: float = 0.3
    pose_metrics_after_sec: float = 0.1

    # Keypoint confidence threshold
    keypoint_conf_threshold: float = 0.50

    # Ball tracking quality & robustness guards
    max_ball_jump_diag_ratio: float = 0.35
    shake_fg_ratio_threshold: float = 0.40  # Flag shake/lighting shift if >40% foreground
    min_flight_frames_for_high_conf: int = 5  # LOW confidence if fewer than 5 in-flight frames
    trajectory_smooth_window: int = 5  # Short-window polynomial fit (3-5 points)
    peak_speed_initial_flight_frames: int = 8  # Compute peak launch speed over first N flying frames

    # Fallback physical scale using standard ball diameter (size 5 football = 0.22 m)
    ball_diameter_m: float = 0.22

    # Optional annotated snapshot JPEGs (launch, peak-speed, window-end); no video replay
    save_annotated_snapshots: bool = True

    # Output workspace directory & automatic housekeeping
    output_dir: Path = field(default_factory=lambda: Path("session_outputs"))
    max_saved_sessions: int = 20
    min_free_disk_gb: float = 2.0

    # Recording settings (operator controls start/stop; no fixed duration)
    record_width: int = 1280
    record_height: int = 720
    record_target_fps: float = 60.0
    min_recommended_fps: float = 25.0
    camera_open_retries: int = 3
    camera_retry_delay_sec: float = 0.35
    # Best-effort short exposure value (camera-driver dependent; negative log2 on DirectShow)
    camera_target_exposure: float = -6.0

    # PROVISIONAL scoring parameters (not scientifically validated coaching standards)
    provisional_ideal_torso_deg: float = 15.0
    provisional_torso_tolerance_deg: float = 25.0
    provisional_ideal_impact_knee_min_deg: float = 75.0
    provisional_knee_tolerance_deg: float = 45.0
    provisional_ideal_plant_knee_deg: float = 155.0
    provisional_plant_knee_tolerance_deg: float = 35.0

    # Provisional impact foot (shank proxy) angle scoring hook — DISABLED by default (display only)
    score_impact_foot_angle: bool = False
    provisional_ideal_impact_foot_angle_deg: float = 65.0
    provisional_impact_foot_angle_tolerance_deg: float = 35.0

    # Metric-only provisional ceilings (km/h); Power is omitted if no metric scale exists
    provisional_ball_speed_ref_kmh: float = 95.0
    provisional_foot_speed_ref_kmh: float = 70.0

    # Overall-only miss penalty (Form, Technique, Power and speeds are never reduced)
    miss_penalty_factor_high: float = 0.5    # HIGH confidence NO_GOAL multiplier
    miss_score_cap_high: int = 40            # HIGH confidence NO_GOAL max Overall
    miss_penalty_factor_medium: float = 0.7  # MEDIUM confidence NO_GOAL multiplier
    miss_score_cap_medium: int = 55          # MEDIUM confidence NO_GOAL max Overall
    miss_penalty_factor_low: float = 1.0     # LOW confidence NO_GOAL multiplier (1.0 = no penalty)
    miss_score_cap_low: int = 100            # LOW confidence NO_GOAL max Overall (100 = uncapped)

    def ensure_output_dir(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir


# COCO 17-keypoint index map for YOLOv8n-Pose (internal keypoint indexing only)
COCO_KEYPOINTS = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}

# Skeleton edges for annotated snapshot overlay
SKELETON_EDGES = [
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]
