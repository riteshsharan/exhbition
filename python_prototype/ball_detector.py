"""Ball detection data structures, trajectory smoothing, kick-window detection, and kinematics.

Shared by the click-to-select tracker (ball_tracker.py), pose_analyser.py
(reusing the same trajectory smoother for kicking-foot speed), and scoring.py.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math

import numpy as np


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


def smooth_trajectory_speeds(
    timestamps: Sequence[float],
    xs: Sequence[float],
    ys: Sequence[float],
    window: int = 5,
) -> List[Optional[float]]:
    """Compute smoothed instantaneous speeds (px/s) via short-window polynomial fit.

    For each sample i, fits x(u) and y(u) over a local window of up to `window`
    (3-5) neighbours with u = t - t_i:
    - Degree 2 (quadratic) when 4+ points are in the window (preserves parabolic
      projectile motion with minimal bias while suppressing pixel jitter).
    - Degree 1 (linear) when 2-3 points are in the window.
    The analytical derivative at u = 0 is the linear coefficient (vx, vy).
    """
    n = len(timestamps)
    if n == 0:
        return []
    if n == 1:
        return [None]

    win = max(3, min(int(window), 5))
    half = win // 2
    t_arr = np.asarray(timestamps, dtype=np.float64)
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)

    speeds: List[Optional[float]] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, lo + win)
        lo = max(0, hi - win)

        u = t_arr[lo:hi] - t_arr[i]
        xw = x_arr[lo:hi]
        yw = y_arr[lo:hi]

        # Skip degenerate windows with zero elapsed time
        t_span = float(u[-1] - u[0])
        if len(u) < 2 or t_span <= 1e-4:
            speeds.append(None)
            continue

        # Need distinct timestamps for stable Vandermonde matrix
        unique_t = len(np.unique(np.round(u, 6)))
        if unique_t < 2:
            speeds.append(None)
            continue

        deg = 2 if (len(u) >= 4 and unique_t >= 3) else 1
        try:
            cx = np.polyfit(u, xw, deg)
            cy = np.polyfit(u, yw, deg)
            # In np.polyfit order [c_deg, ..., c_1, c_0], index -2 is always c_1 (derivative at u=0)
            vx = float(cx[-2])
            vy = float(cy[-2])
            speeds.append(float(math.hypot(vx, vy)))
        except (np.linalg.LinAlgError, ValueError):
            speeds.append(None)

    return speeds


def _longest_gap(frame_indices: List[int]) -> int:
    if len(frame_indices) < 2:
        return 0
    max_gap = 0
    for i in range(1, len(frame_indices)):
        gap = max(0, frame_indices[i] - frame_indices[i - 1] - 1)
        if gap > max_gap:
            max_gap = gap
    return max_gap


def detect_kick_window(
    launch_frame: Optional[int],
    launch_time_sec: Optional[float],
    timestamps_sec: Optional[List[float]],
    total_frames: int,
    fps: float,
    before_sec: float = 0.7,
    after_sec: float = 0.5,
) -> Tuple[int, int]:
    """Compute [start_frame, end_frame] covering [launch - before_sec, launch + after_sec].

    Falls back to the entire clip [0, total_frames - 1] if launch was not detected.
    """
    if total_frames <= 0:
        return (0, 0)
    last_idx = total_frames - 1
    if launch_frame is None and launch_time_sec is None:
        return (0, last_idx)

    safe_fps = fps if (fps and fps > 1.0) else 30.0
    if timestamps_sec and len(timestamps_sec) >= total_frames:
        t_launch = (
            float(launch_time_sec)
            if launch_time_sec is not None
            else float(timestamps_sec[max(0, min(last_idx, int(launch_frame)))])
        )
        t_start = max(timestamps_sec[0], t_launch - max(0.0, before_sec))
        t_end = min(timestamps_sec[last_idx], t_launch + max(0.0, after_sec))
        start_idx = 0
        for i in range(total_frames):
            if timestamps_sec[i] >= t_start:
                start_idx = i
                break
        end_idx = last_idx
        for i in range(last_idx, -1, -1):
            if timestamps_sec[i] <= t_end:
                end_idx = i
                break
        return (min(start_idx, end_idx), max(start_idx, end_idx))

    center = (
        int(launch_frame)
        if launch_frame is not None
        else int(round(float(launch_time_sec) * safe_fps))
    )
    center = max(0, min(last_idx, center))
    start_idx = max(0, center - int(round(max(0.0, before_sec) * safe_fps)))
    end_idx = min(last_idx, center + int(round(max(0.0, after_sec) * safe_fps)))
    return (start_idx, end_idx)


def compute_ball_kinematics(
    raw_detections: List[BallFrameDetection],
    frame_width: int,
    frame_height: int,
    total_processed_frames: int,
    used_real_timestamps: bool,
    max_jump_diag_ratio: float = 0.35,
    smooth_window: int = 5,
    initial_flight_frames: int = 8,
    min_flight_frames: int = 5,
    launch_frame: Optional[int] = None,
    launch_time_sec: Optional[float] = None,
    shake_frame_count: int = 0,
) -> BallAnalysisSummary:
    """Compute smoothed ball kinematics, peak launch speed, and tracking quality.

    - Uses actual elapsed `dt_sec`; rejected outlier jumps never become the new anchor.
    - Smooths the trajectory with a 3-5 point polynomial fit and computes peak speed
      over the first `initial_flight_frames` frames after launch rather than raw max jumps.
    - Flags `tracking_confidence = "LOW"` if fewer than `min_flight_frames` in-flight
      points exist.
    """
    ordered = sorted(raw_detections, key=lambda d: d.frame_index)
    frame_diag = math.hypot(float(frame_width), float(frame_height))
    detections_by_frame: Dict[int, BallFrameDetection] = {}

    valid_sequence: List[BallFrameDetection] = []
    total_path_px = 0.0
    prev: Optional[BallFrameDetection] = None

    for det in ordered:
        det.rejected_outlier = False
        if prev is not None:
            dt = det.timestamp_sec - prev.timestamp_sec
            if dt > 1e-4:
                curr_vec = np.array(det.center_xy, dtype=np.float64)
                prev_vec = np.array(prev.center_xy, dtype=np.float64)
                dist_px = float(np.linalg.norm(curr_vec - prev_vec))

                intervals = max(dt / (1.0 / 30.0), 1.0)
                max_plausible_px = frame_diag * max_jump_diag_ratio * min(intervals, 4.0)

                if dist_px <= max_plausible_px:
                    det.displacement_px = dist_px
                    det.dt_sec = dt
                    det.speed_px_s = dist_px / dt
                    total_path_px += dist_px
                    valid_sequence.append(det)
                    prev = det
                else:
                    det.displacement_px = dist_px
                    det.dt_sec = dt
                    det.rejected_outlier = True
            else:
                valid_sequence.append(det)
                prev = det
        else:
            valid_sequence.append(det)
            prev = det

        detections_by_frame[det.frame_index] = det

    # Identify in-flight detections (either explicitly tagged by tracker or inferred after launch_frame)
    explicit_flight = [d for d in valid_sequence if d.in_flight]
    if explicit_flight:
        flight_dets = explicit_flight
        if launch_frame is None:
            launch_frame = flight_dets[0].frame_index
        if launch_time_sec is None:
            launch_time_sec = flight_dets[0].timestamp_sec
    elif launch_frame is not None:
        flight_dets = [d for d in valid_sequence if d.frame_index >= launch_frame]
        for d in flight_dets:
            d.in_flight = True
        if launch_time_sec is None and flight_dets:
            launch_time_sec = flight_dets[0].timestamp_sec
    else:
        # Backward-compatible fallback for simple unit tests passing only moving points
        flight_dets = list(valid_sequence)

    in_flight_count = len(flight_dets)
    longest_gap = _longest_gap([d.frame_index for d in flight_dets])

    # Smooth speeds over the flight trajectory (and also across the full valid sequence for overlays)
    if len(flight_dets) >= 2:
        smoothed_flight = smooth_trajectory_speeds(
            [d.timestamp_sec for d in flight_dets],
            [d.center_xy[0] for d in flight_dets],
            [d.center_xy[1] for d in flight_dets],
            window=smooth_window,
        )
        for d, spd in zip(flight_dets, smoothed_flight):
            d.smoothed_speed_px_s = spd
            if spd is not None:
                d.speed_px_s = spd

    low_conf = in_flight_count < int(min_flight_frames)
    tracking_confidence = "LOW" if low_conf else "HIGH"

    # Peak speed from smoothed trajectory over the first `initial_flight_frames` after launch
    launch_window_dets = flight_dets[: max(2, int(initial_flight_frames))]
    launch_speeds: List[Tuple[int, float]] = [
        (d.frame_index, d.smoothed_speed_px_s)
        for d in launch_window_dets
        if d.smoothed_speed_px_s is not None
    ]
    all_flight_speeds: List[float] = [
        d.smoothed_speed_px_s
        for d in flight_dets
        if d.smoothed_speed_px_s is not None
    ]

    peak_speed: Optional[float] = None
    peak_frame: Optional[int] = None
    mean_speed: Optional[float] = None

    if launch_speeds:
        peak_frame, peak_speed = max(launch_speeds, key=lambda item: item[1])
    elif valid_sequence:
        raw_pairs = [
            (d.frame_index, d.speed_px_s)
            for d in valid_sequence
            if d.speed_px_s is not None
        ]
        if raw_pairs:
            peak_frame, peak_speed = max(raw_pairs, key=lambda item: item[1])

    if all_flight_speeds:
        mean_speed = float(np.mean(all_flight_speeds))
    else:
        raw_vals = [d.speed_px_s for d in valid_sequence if d.speed_px_s is not None]
        mean_speed = float(np.mean(raw_vals)) if raw_vals else None

    return BallAnalysisSummary(
        detections=detections_by_frame,
        detected_frames=len(ordered),
        total_processed_frames=total_processed_frames,
        peak_speed_px_s=peak_speed,
        peak_speed_frame=peak_frame,
        mean_speed_px_s=mean_speed,
        total_path_length_px=total_path_px,
        used_real_timestamps=used_real_timestamps,
        launch_frame=launch_frame,
        launch_time_sec=launch_time_sec,
        in_flight_frames=in_flight_count,
        longest_flight_gap=longest_gap,
        shake_frame_count=int(shake_frame_count),
        tracking_confidence=tracking_confidence,
        peak_speed_flagged_low_conf=low_conf,
    )
