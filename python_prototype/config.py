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
    # Default 320 keeps CPU pose inference fast; frame_stride > 1 skips frames in kick window.
    pose_imgsz: int = 320
    device: str = "cpu"
    frame_stride: int = 1  # Optional frame skipping inside kick window (1 = every frame, 2 = every 2nd)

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

    # --- Phase 1: Automatic camera-shift detection & goal-line correction ---
    # Downscaled width for fast CPU-only gradient/phase-correlation shift estimation
    shift_downscale_width: int = 480
    # Mask radii (in full-resolution pixels, scaled automatically) around dynamic/post regions
    shift_ball_mask_radius_px: int = 75
    shift_kicker_mask_radius_px: int = 120
    shift_post_mask_half_width_px: int = 35
    # Minimum fraction of unmasked pixels and minimum gradient energy required for bg correlation
    shift_min_valid_mask_ratio: float = 0.25
    shift_min_bg_edge_energy: float = 6.0
    # Phase correlation peak response threshold (0..1); below this, measurement is unreliable
    shift_min_phase_response: float = 0.12
    # Deadband below which tiny sub-pixel jitter is ignored (full-res px)
    shift_deadband_px: float = 1.5
    # Small shift threshold (full-res px): silently shift goal-line & scale up to this magnitude
    shift_small_max_px: float = 12.0
    # Post-template fallback patch half-size (full-res px) and search padding (full-res px)
    shift_post_patch_half_px: int = 28
    shift_post_search_pad_px: int = 40
    # Minimum normalized template match score (0..1) and max disagreement between post1 & post2
    shift_post_min_match_score: float = 0.55
    shift_post_agreement_max_px: float = 6.0

    # --- Phase 2: Validity gates & "Let's try again" ---
    # Minimum in-flight ball frames and post-launch frames required for a valid kick
    validity_min_flight_frames: int = 4
    validity_min_post_launch_frames: int = 4
    # Maximum rejected jump outliers and longest gap (frames) during flight
    validity_max_jump_outliers: int = 3
    validity_max_flight_gap_frames: int = 10
    # Maximum global shake/lighting-shift frames before flagging camera/lighting fault
    validity_max_shake_frames: int = 6
    # Maximum dropped frames or dropped-frame ratio before flagging FPS/capture fault
    validity_max_dropped_frames: int = 12
    validity_max_dropped_ratio: float = 0.25
    # Minimum pose-detected frames in kick window; below this triggers ball-only fallback
    validity_min_pose_frames: int = 3
    # Second-kick detection: cooldown after first launch (frames) and re-launch speed ratio
    validity_second_kick_cooldown_frames: int = 15
    validity_second_kick_speed_ratio: float = 0.55

    # --- Phase 3: Limited ball search (ROI, size, colour+motion+size) ---
    # Pre-kick ROI radius around the clicked ball spot (multiple of ball radius r)
    ball_roi_spot_radius_mult: float = 4.0
    # In-flight corridor half-width (pixels) along predicted flight path toward goal
    ball_roi_corridor_half_width_px: float = 160.0
    # Apparent radius bounds relative to clicked ball radius r (rejects bystanders/noise)
    ball_min_radius_ratio: float = 0.45
    ball_max_radius_ratio: float = 2.20
    # Combined scoring weights in flight: colour + motion + size + proximity
    # NOTE: If using orange/yellow cones as goalposts with an orange/yellow ball,
    # cone colour matching ball colour is a tracking risk near the goal line.
    ball_score_weight_colour: float = 0.35
    ball_score_weight_motion: float = 0.25
    ball_score_weight_size: float = 0.20
    ball_score_weight_proximity: float = 0.20

    # --- Phase 4: Operator modes, auto start/stop, pre-roll & background analysis ---
    # Default operator mode: "AUTO", "SEMI-AUTO", or "MANUAL"
    default_operator_mode: str = "AUTO"
    # Pre-roll ring buffer duration (seconds) so late Start still captures the kick
    preroll_seconds: float = 1.5
    # AUTO start conditions: ball rests on spot, kicker detected nearby, then leaves clearly
    auto_ball_rest_sec: float = 0.6
    auto_ball_rest_radius_mult: float = 1.6
    auto_kick_leave_margin_mult: float = 2.0
    auto_kick_consec_frames: int = 3
    # AUTO stop bounds (seconds)
    auto_stop_after_exit_sec: float = 0.6
    auto_stop_min_record_sec: float = 1.5
    auto_stop_max_record_sec: float = 6.0
    # Pre-warm YOLOv8n-Pose at startup so first visitor does not wait
    prewarm_pose_on_startup: bool = True

    # --- Phase 5: Health strip, reconnect, reset screen & persistent calibration ---
    camera_stall_timeout_sec: float = 2.0
    camera_reconnect_interval_sec: float = 2.0
    session_calibration_file: Path = field(
        default_factory=lambda: Path("session_outputs/session_calibration.json")
    )
    # Calibration sanity check thresholds
    cal_sanity_min_post_dist_px: float = 40.0
    cal_sanity_max_post_height_diff_ratio: float = 0.35
    cal_sanity_ball_scale_tolerance: float = 0.65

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
