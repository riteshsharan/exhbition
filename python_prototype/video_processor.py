"""Stage 4 & 7: Single-attempt video processor using click-to-select ball tracking + YOLOv8n-Pose.

Hardware design for Intel Core i3-1215U (8 GB RAM, CPU-only, target <= ~15 s per kick):
- Pass 1 runs the lightweight OpenCV click-to-select ball tracker (ball_tracker.py)
  across EVERY consecutive frame so MOG2 background subtraction stays accurate.
- Automatic kick-window detection finds the ball launch frame (stationary -> flying)
  and brackets [launch - 0.7 s, launch + 0.5 s].
- Pass 2 runs YOLOv8n-Pose ONLY inside the kick window (full stride, default imgsz=480),
  keeping total CPU analysis time fast and peak RAM low.
- NO replay video or ffmpeg encoding (Operator Decision D1): the raw mp4v recording is
  used internally for analysis only. Optionally saves up to 3 annotated JPEG snapshots
  from the kick window (launch frame, peak-speed frame, window end frame).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import gc
import time

import cv2
import numpy as np

from ball_detector import (
    BallAnalysisSummary,
    BallFrameDetection,
    compute_ball_kinematics,
    detect_kick_window,
)
from ball_tracker import BallSeed, ClickedBallTracker, filter_foot_overlap_detections
from calibration import (
    CalibrationData,
    PERSPECTIVE_LIMITATION_NOTE,
    resolve_effective_calibration,
)
from camera_capture import cleanup_old_sessions, load_frame_timestamps
from camera_shift import CameraShiftReference, ShiftCheckResult, estimate_camera_shift
from config import AnalyserConfig, COCO_KEYPOINTS, SKELETON_EDGES
from goal_detector import GoalCalibrationData, GoalDetectionResult, detect_goal_crossing
from pose_analyser import (
    IMPACT_FOOT_ANGLE_NOTE,
    PoseAnalysisSummary,
    PoseAnalyser,
    PoseFrameMetrics,
    get_shared_pose_analyser,
    summarise_pose_sequence,
)
from scoring import PerformanceScorecard, apply_miss_penalty, compute_performance_scorecard
from session_state import PersonSeed
from validity_gates import ValidityGateResult, append_fault_log, evaluate_validity_gates


ProgressCallback = Callable[[float, str], None]


@dataclass
class PenaltyAnalysisReport:
    input_video_path: Path
    snapshot_items: List[Tuple[Path, str]]  # [(jpeg_path, caption), ...]
    frame_width: int
    frame_height: int
    total_video_frames: int
    processed_frames: int
    video_fps: float
    processing_time_sec: float
    ball_summary: BallAnalysisSummary
    pose_summary: PoseAnalysisSummary
    calibration: Optional[CalibrationData]
    scorecard: PerformanceScorecard
    goal_calibration: Optional[GoalCalibrationData] = None
    goal_detection: Optional[GoalDetectionResult] = None
    kick_window_frames: Tuple[int, int] = (0, 0)
    stage_timings_sec: Dict[str, float] = field(default_factory=dict)
    cleaned_old_files: int = 0
    post_kick_shift: Optional[ShiftCheckResult] = None
    validity_gate: Optional[ValidityGateResult] = None

    def to_display_dict(self) -> Dict[str, object]:
        cal = self.calibration if (self.calibration and self.calibration.is_valid) else None
        peak_px_s = self.ball_summary.peak_speed_px_s
        peak_m_s = cal.px_per_sec_to_m_per_sec(peak_px_s) if cal else None
        peak_km_h = cal.px_per_sec_to_km_per_h(peak_px_s) if cal else None

        foot_px_s = self.pose_summary.impact_foot_peak_speed_px_s
        foot_km_h = cal.px_per_sec_to_km_per_h(foot_px_s) if cal else None

        low_conf = self.scorecard.low_confidence
        kick_again = self.scorecard.kick_again

        return {
            "scorecard": {
                "overall_prototype_index": (
                    "kick again"
                    if kick_again
                    else "low confidence"
                    if low_conf
                    else self.scorecard.overall_score
                ),
                "raw_overall_score": (
                    "low confidence" if low_conf else self.scorecard.raw_overall_score
                ),
                "miss_penalty_applied": self.scorecard.miss_penalty_applied,
                "kick_again": kick_again,
                "kick_again_reason": self.scorecard.kick_again_reason,
                "form_score": "low confidence" if low_conf else self.scorecard.form_score,
                "technique_score": "low confidence" if low_conf else self.scorecard.technique_score,
                "power_score": "low confidence" if low_conf else self.scorecard.power_score,
                "low_confidence": low_conf,
                "tracking_confidence": self.scorecard.tracking_confidence,
                "scale_source": self.scorecard.scale_source,
                "impact_foot_angle_scored": self.scorecard.impact_foot_angle_scored,
                "score_mode": self.scorecard.score_mode,
                "ball_only_score": self.scorecard.ball_only_score,
                "disclaimer": self.scorecard.disclaimer,
                "notes": self.scorecard.notes,
            },
            "validity_gate": self.validity_gate.to_dict() if self.validity_gate is not None else None,
            "post_kick_shift": (
                {
                    "status": self.post_kick_shift.status,
                    "dx_px": round(self.post_kick_shift.dx_px, 2),
                    "dy_px": round(self.post_kick_shift.dy_px, 2),
                    "magnitude_px": round(self.post_kick_shift.magnitude_px, 2),
                    "method": self.post_kick_shift.method,
                    "message": self.post_kick_shift.message,
                }
                if self.post_kick_shift is not None
                else None
            ),
            "ball_metrics": {
                "detected_frames": self.ball_summary.detected_frames,
                "in_flight_frames": self.ball_summary.in_flight_frames,
                "longest_flight_gap": self.ball_summary.longest_flight_gap,
                "shake_frame_count": self.ball_summary.shake_frame_count,
                "tracking_confidence": self.ball_summary.tracking_confidence,
                "peak_speed_flagged_low_conf": self.ball_summary.peak_speed_flagged_low_conf,
                "launch_frame": self.ball_summary.launch_frame,
                "launch_time_sec": (
                    round(self.ball_summary.launch_time_sec, 3)
                    if self.ball_summary.launch_time_sec is not None
                    else None
                ),
                "processed_frames": self.ball_summary.total_processed_frames,
                "peak_speed_px_s": round(peak_px_s, 1) if peak_px_s is not None else None,
                "peak_speed_m_s": round(peak_m_s, 2) if peak_m_s is not None else None,
                "peak_speed_km_h": round(peak_km_h, 1) if peak_km_h is not None else None,
                "speed_scale_label": cal.scale_description if cal else "uncalibrated (px/s only)",
                "mean_speed_px_s": (
                    round(self.ball_summary.mean_speed_px_s, 1)
                    if self.ball_summary.mean_speed_px_s is not None
                    else None
                ),
                "total_path_length_px": round(self.ball_summary.total_path_length_px, 1),
                "used_real_timestamps": self.ball_summary.used_real_timestamps,
            },
            "pose_metrics_2d": {
                "detected_frames": self.pose_summary.detected_frames,
                "metrics_window_frames": self.pose_summary.metrics_window_frames,
                "impact_leg_selection_method": self.pose_summary.impact_leg_method,
                "mean_torso_inclination_deg": (
                    round(self.pose_summary.mean_torso_inclination_deg, 1)
                    if self.pose_summary.mean_torso_inclination_deg is not None
                    else None
                ),
                "impact_knee_min_deg": (
                    round(self.pose_summary.impact_knee_min_deg, 1)
                    if self.pose_summary.impact_knee_min_deg is not None
                    else None
                ),
                "impact_knee_max_deg": (
                    round(self.pose_summary.impact_knee_max_deg, 1)
                    if self.pose_summary.impact_knee_max_deg is not None
                    else None
                ),
                "plant_knee_mean_deg": (
                    round(self.pose_summary.plant_knee_mean_deg, 1)
                    if self.pose_summary.plant_knee_mean_deg is not None
                    else None
                ),
                "impact_foot_angle_deg": (
                    round(self.pose_summary.impact_foot_angle_deg, 1)
                    if self.pose_summary.impact_foot_angle_deg is not None
                    else None
                ),
                "impact_foot_angle_frame": self.pose_summary.impact_foot_angle_frame,
                "impact_foot_angle_note": IMPACT_FOOT_ANGLE_NOTE,
                "impact_foot_peak_speed_px_s": (
                    round(foot_px_s, 1) if foot_px_s is not None else None
                ),
                "impact_foot_peak_speed_km_h": (
                    round(foot_km_h, 1) if foot_km_h is not None else None
                ),
                "plant_foot_shift_px": (
                    round(self.pose_summary.plant_foot_total_shift_px, 1)
                    if self.pose_summary.plant_foot_total_shift_px is not None
                    else None
                ),
            },
            "calibration": (
                cal.to_summary_dict()
                if cal
                else {
                    "is_valid": False,
                    "status": "Uncalibrated — displaying px/s only",
                    "limitation_note": PERSPECTIVE_LIMITATION_NOTE,
                }
            ),
            "goal_calibration": (
                self.goal_calibration.to_summary_dict(self.frame_width, self.frame_height)
                if self.goal_calibration is not None
                else {"is_valid": False, "status": "Goalposts not calibrated"}
            ),
            "goal_detection": (
                self.goal_detection.to_display_dict()
                if self.goal_detection is not None
                else {"status": "NOT_CALIBRATED", "reason": "Goalposts not calibrated yet."}
            ),
            "kick_window_frames": list(self.kick_window_frames),
            "snapshots": [str(p) for p, _ in self.snapshot_items],
            "stage_timings_sec": self.stage_timings_sec,
            "processing_time_sec": round(self.processing_time_sec, 2),
        }


def _iter_video_frames(
    video_path: Path,
    timestamps_sec: Optional[List[float]],
    frame_stride: int,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open recorded clip: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(fps) if fps and 1.0 <= fps <= 240.0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    idx = 0
    stride = max(1, int(frame_stride))
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if end_frame is not None and idx > end_frame:
                break
            if idx >= start_frame and (idx - start_frame) % stride == 0:
                if timestamps_sec and idx < len(timestamps_sec):
                    t_sec = timestamps_sec[idx]
                else:
                    t_sec = idx / fps
                yield idx, t_sec, frame, width, height, fps
            idx += 1
    finally:
        cap.release()


def _draw_annotations(
    frame: np.ndarray,
    pose_frame: Optional[PoseFrameMetrics],
    ball_frame: Optional[BallFrameDetection],
    ball_trail: List[Tuple[int, int]],
    impact_leg_slot: Optional[str],
    impact_foot_angle_deg: Optional[float],
    conf_threshold: float,
    calibration: Optional[CalibrationData],
    banner_title: str,
    goal_calibration: Optional[GoalCalibrationData] = None,
    goal_detection: Optional[GoalDetectionResult] = None,
) -> np.ndarray:
    """Draw ball trail, goalposts, impact vs plant skeleton highlights, and telemetry."""
    canvas = frame.copy()
    fh, fw = canvas.shape[:2]

    # 0. Draw perspective-calibrated goalpost boundaries if available
    if goal_calibration is not None and goal_calibration.validate(fw, fh)[0]:
        lb, lt, rt, rb = goal_calibration.get_canonical_quad_px(fw, fh)
        ilb = (int(round(lb[0])), int(round(lb[1])))
        ilt = (int(round(lt[0])), int(round(lt[1])))
        irt = (int(round(rt[0])), int(round(rt[1])))
        irb = (int(round(rb[0])), int(round(rb[1])))
        cv2.line(canvas, ilb, ilt, (0, 215, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, irb, irt, (0, 215, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, ilt, irt, (0, 215, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, ilb, irb, (255, 200, 0), 2, cv2.LINE_AA)
        if goal_detection is not None and goal_detection.crossing_xy is not None:
            cx, cy = int(round(goal_detection.crossing_xy[0])), int(round(goal_detection.crossing_xy[1]))
            mark_col = (16, 220, 90) if goal_detection.status == "GOAL" else (0, 140, 255)
            cv2.drawMarker(canvas, (cx, cy), mark_col, cv2.MARKER_TILTED_CROSS, 16, 2, cv2.LINE_AA)

    # 1. Draw ball trajectory trail & current bounding box
    for i in range(1, len(ball_trail)):
        cv2.line(canvas, ball_trail[i - 1], ball_trail[i], (16, 185, 129), 2, cv2.LINE_AA)

    if ball_frame is not None and not ball_frame.rejected_outlier:
        x1, y1, x2, y2 = [int(round(v)) for v in ball_frame.bbox_xyxy]
        cx, cy = int(round(ball_frame.center_xy[0])), int(round(ball_frame.center_xy[1]))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (16, 185, 129), 2)
        cv2.circle(canvas, (cx, cy), 4, (16, 185, 129), -1)

        label = "Ball"
        if ball_frame.speed_px_s is not None:
            if calibration and calibration.is_valid:
                kmh = calibration.px_per_sec_to_km_per_h(ball_frame.speed_px_s)
                approx_tag = " (approx)" if calibration.is_fallback else ""
                label = f"{kmh:.1f} km/h{approx_tag}"
            else:
                label = f"{ball_frame.speed_px_s:.0f} px/s"
        cv2.putText(
            canvas,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (16, 185, 129),
            2,
            cv2.LINE_AA,
        )

    # 2. Draw pose skeleton, highlighting impact leg (amber) vs. plant leg (cobalt) without L/R text
    if pose_frame is not None:
        xy = pose_frame.keypoints_xy
        conf = pose_frame.keypoints_conf

        impact_edges = (
            {(11, 13), (13, 15)}
            if impact_leg_slot == "left"
            else {(12, 14), (14, 16)}
            if impact_leg_slot == "right"
            else set()
        )
        plant_edges = (
            {(12, 14), (14, 16)}
            if impact_leg_slot == "left"
            else {(11, 13), (13, 15)}
            if impact_leg_slot == "right"
            else set()
        )

        for a, b in SKELETON_EDGES:
            if conf[a] >= conf_threshold and conf[b] >= conf_threshold:
                pt_a = (int(round(xy[a][0])), int(round(xy[a][1])))
                pt_b = (int(round(xy[b][0])), int(round(xy[b][1])))
                if (a, b) in impact_edges:
                    color = (0, 140, 255)  # Orange-amber in BGR for impact leg
                    thickness = 3
                elif (a, b) in plant_edges:
                    color = (235, 99, 37)  # Cobalt blue in BGR for plant leg
                    thickness = 3
                else:
                    color = (240, 240, 240)
                    thickness = 2
                cv2.line(canvas, pt_a, pt_b, color, thickness, cv2.LINE_AA)

        for idx in range(5, 17):
            if conf[idx] >= conf_threshold:
                pt = (int(round(xy[idx][0])), int(round(xy[idx][1])))
                cv2.circle(canvas, pt, 4, (255, 255, 255), -1)

        if impact_leg_slot in ("left", "right"):
            plant_slot = "right" if impact_leg_slot == "left" else "left"
            impact_knee_val = (
                pose_frame._left_knee_angle_deg
                if impact_leg_slot == "left"
                else pose_frame._right_knee_angle_deg
            )
            plant_knee_val = (
                pose_frame._left_knee_angle_deg
                if plant_slot == "left"
                else pose_frame._right_knee_angle_deg
            )
            for tag, slot, val in [
                ("Impact", impact_leg_slot, impact_knee_val),
                ("Plant", plant_slot, plant_knee_val),
            ]:
                if val is not None:
                    k_idx = COCO_KEYPOINTS[f"{slot}_knee"]
                    kx, ky = int(round(xy[k_idx][0])), int(round(xy[k_idx][1]))
                    cv2.putText(
                        canvas,
                        f"{tag}:{val:.0f}deg",
                        (kx + 8, ky),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

    # 3. Compact top-left telemetry strip
    overlay = canvas.copy()
    strip_h = 142 if (goal_detection is not None and goal_detection.status != "NOT_CALIBRATED") else 118
    cv2.rectangle(overlay, (12, 12), (470, strip_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    torso_txt = (
        f"{pose_frame.torso_inclination_deg:.1f} deg"
        if (pose_frame and pose_frame.torso_inclination_deg is not None)
        else "N/A"
    )
    ball_txt = "No ball"
    if ball_frame and ball_frame.speed_px_s is not None:
        if calibration and calibration.is_valid:
            kmh = calibration.px_per_sec_to_km_per_h(ball_frame.speed_px_s)
            suffix = " approx. ball-size" if calibration.is_fallback else ""
            ball_txt = f"{kmh:.1f} km/h{suffix}"
        else:
            ball_txt = f"{ball_frame.speed_px_s:.0f} px/s (uncalibrated)"
    foot_angle_txt = (
        f"{impact_foot_angle_deg:.1f} deg (shank proxy)"
        if impact_foot_angle_deg is not None
        else "N/A"
    )

    cv2.putText(canvas, banner_title, (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (16, 185, 129), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Ball: {ball_txt}", (22, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Torso lean (2D): {torso_txt}", (22, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Impact foot angle: {foot_angle_txt}", (22, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 200, 255), 1, cv2.LINE_AA)
    if goal_detection is not None and goal_detection.status != "NOT_CALIBRATED":
        spot_txt = f" ({goal_detection.spot_label})" if goal_detection.spot_label else ""
        goal_col = (
            (16, 220, 90)
            if goal_detection.status == "GOAL"
            else (0, 200, 255)
            if goal_detection.status == "UNCERTAIN"
            else (120, 160, 255)
        )
        cv2.putText(
            canvas,
            f"Goal check: {goal_detection.status}{spot_txt}",
            (22, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            goal_col,
            1,
            cv2.LINE_AA,
        )

    return canvas


def _save_key_snapshots(
    video_path: Path,
    out_dir: Path,
    timestamps_sec: Optional[List[float]],
    win_start: int,
    win_end: int,
    ball_summary: BallAnalysisSummary,
    pose_summary: PoseAnalysisSummary,
    calibration: Optional[CalibrationData],
    conf_threshold: float,
    goal_calibration: Optional[GoalCalibrationData] = None,
    goal_detection: Optional[GoalDetectionResult] = None,
) -> List[Tuple[Path, str]]:
    """Save up to 3 annotated JPEG snapshots from the kick window (launch, peak speed, end)."""
    launch_idx = (
        ball_summary.launch_frame
        if (ball_summary.launch_frame is not None and win_start <= ball_summary.launch_frame <= win_end)
        else win_start
    )
    peak_idx = (
        ball_summary.peak_speed_frame
        if (ball_summary.peak_speed_frame is not None and win_start <= ball_summary.peak_speed_frame <= win_end)
        else min(win_end, launch_idx + 2)
    )
    end_idx = win_end

    # Deduplicate while preserving chronological order of key milestones
    targets: Dict[int, Tuple[str, str]] = {}
    for slot_key, frame_i, caption in [
        ("1_launch", launch_idx, f"Launch (frame {launch_idx})"),
        ("2_peak", peak_idx, f"Peak Speed (frame {peak_idx})"),
        ("3_end", end_idx, f"Window End (frame {end_idx})"),
    ]:
        if frame_i not in targets:
            targets[frame_i] = (slot_key, caption)

    saved: List[Tuple[Path, str]] = []
    ball_trail: List[Tuple[int, int]] = []

    for frame_idx, _, frame, _, _, _ in _iter_video_frames(
        video_path,
        timestamps_sec,
        frame_stride=1,
        start_frame=win_start,
        end_frame=win_end,
    ):
        b_det = ball_summary.detections.get(frame_idx)
        if b_det is not None and not b_det.rejected_outlier:
            ball_trail.append((int(round(b_det.center_xy[0])), int(round(b_det.center_xy[1]))))
            if len(ball_trail) > 45:
                ball_trail.pop(0)

        if frame_idx in targets:
            slot_key, caption = targets[frame_idx]
            p_det = pose_summary.frames.get(frame_idx)
            annotated = _draw_annotations(
                frame=frame,
                pose_frame=p_det,
                ball_frame=b_det,
                ball_trail=ball_trail,
                impact_leg_slot=pose_summary._impact_leg_slot,
                impact_foot_angle_deg=pose_summary.impact_foot_angle_deg,
                conf_threshold=conf_threshold,
                calibration=calibration,
                banner_title=caption,
                goal_calibration=goal_calibration,
                goal_detection=goal_detection,
            )
            snap_path = out_dir / f"{video_path.stem}_snap_{slot_key}.jpg"
            if cv2.imwrite(str(snap_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                saved.append((snap_path, caption))

    return saved


def analyse_penalty_video(
    video_path: Path,
    config: AnalyserConfig,
    ball_seed: BallSeed,
    calibration: Optional[CalibrationData] = None,
    timestamps_path: Optional[Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
    goal_calibration: Optional[GoalCalibrationData] = None,
    person_seed: Optional[PersonSeed] = None,
    shift_reference: Optional[CameraShiftReference] = None,
    measured_fps: Optional[float] = None,
    dropped_frames: int = 0,
    prewarmed_pose_analyser: Optional[PoseAnalyser] = None,
    log_faults: bool = True,
) -> PenaltyAnalysisReport:
    """Run full single-kick analysis (kick-window pose + optional 3 annotated JPEG snapshots)."""

    def _report(frac: float, desc: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(frac, desc)
            except Exception:
                pass

    t_start = time.perf_counter()
    stage_timings: Dict[str, float] = {}
    video_path = Path(video_path)
    out_dir = config.ensure_output_dir()

    timestamps_sec = load_frame_timestamps(timestamps_path)
    used_real_ts = timestamps_sec is not None and len(timestamps_sec) > 1

    probe = cv2.VideoCapture(str(video_path))
    if not probe.isOpened():
        raise RuntimeError(f"Could not open recorded clip: {video_path}")
    est_total_frames = max(1, int(probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    probe.release()

    # ------------------------------------------------------------------
    # Pass 1: Click-selected ball tracker on EVERY consecutive frame
    # ------------------------------------------------------------------
    _report(0.05, "Stage 1/4: Tracking clicked ball across clip...")
    t_ball_start = time.perf_counter()
    raw_ball_dets: List[BallFrameDetection] = []
    width, height, fps = 0, 0, 30.0
    processed_count = 0
    tracker: Optional[ClickedBallTracker] = None
    last_frame_bgr: Optional[np.ndarray] = None

    for idx, t_sec, frame, w, h, v_fps in _iter_video_frames(video_path, timestamps_sec, 1):
        width, height, fps = w, h, v_fps
        last_frame_bgr = frame
        if tracker is None:
            goal_center_xy = None
            if goal_calibration is not None and goal_calibration.is_valid:
                posts = goal_calibration.get_posts_px(w, h)
                goal_center_xy = (
                    0.25
                    * (
                        posts["post1_bottom"][0]
                        + posts["post1_top"][0]
                        + posts["post2_bottom"][0]
                        + posts["post2_top"][0]
                    ),
                    0.25
                    * (
                        posts["post1_bottom"][1]
                        + posts["post1_top"][1]
                        + posts["post2_bottom"][1]
                        + posts["post2_top"][1]
                    ),
                )
            tracker = ClickedBallTracker(
                seed=ball_seed,
                frame_width=w,
                frame_height=h,
                shake_fg_ratio_threshold=config.shake_fg_ratio_threshold,
                min_flight_frames_for_high_conf=config.min_flight_frames_for_high_conf,
                goal_center_xy=goal_center_xy,
                roi_spot_radius_mult=config.ball_roi_spot_radius_mult,
                roi_corridor_half_width_px=config.ball_roi_corridor_half_width_px,
                min_radius_ratio=config.ball_min_radius_ratio,
                max_radius_ratio=config.ball_max_radius_ratio,
                score_weights=(
                    config.ball_score_weight_colour,
                    config.ball_score_weight_motion,
                    config.ball_score_weight_size,
                    config.ball_score_weight_proximity,
                ),
            )
        processed_count += 1
        det = tracker.update(frame, idx, t_sec)
        if det is not None:
            raw_ball_dets.append(det)
        if processed_count % 15 == 0:
            frac = 0.05 + 0.25 * min(1.0, processed_count / float(max(est_total_frames, processed_count)))
            _report(frac, f"Stage 1/4: Ball tracking ({processed_count} frames)...")

    stage_timings["ball_tracking_sec"] = round(time.perf_counter() - t_ball_start, 2)

    if processed_count == 0 or width == 0 or height == 0 or tracker is None:
        raise RuntimeError(f"Video contained no readable frames: {video_path}")

    # Detect kick window around launch (stationary -> flying): [-0.7 s, +0.5 s]
    win_start, win_end = detect_kick_window(
        launch_frame=tracker.launch_frame,
        launch_time_sec=tracker.launch_time_sec,
        timestamps_sec=timestamps_sec,
        total_frames=processed_count,
        fps=fps,
        before_sec=config.kick_window_before_sec,
        after_sec=config.kick_window_after_sec,
    )
    window_len = max(1, win_end - win_start + 1)

    # ------------------------------------------------------------------
    # Pass 2: YOLOv8n-Pose ONLY inside the kick window (full stride)
    # ------------------------------------------------------------------
    _report(0.32, f"Stage 2/4: Running YOLOv8n-Pose on kick window (frames {win_start}-{win_end})...")
    t_pose_start = time.perf_counter()
    pose_analyser: Optional[PoseAnalyser] = None
    if prewarmed_pose_analyser is not None:
        pose_analyser = PoseAnalyser(
            model_path=config.pose_model_path,
            conf_threshold=config.keypoint_conf_threshold,
            imgsz=config.pose_imgsz,
            device=config.device,
            model=prewarmed_pose_analyser.model,
        )
    else:
        try:
            pose_analyser = get_shared_pose_analyser(
                model_path=config.pose_model_path,
                conf_threshold=config.keypoint_conf_threshold,
                imgsz=config.pose_imgsz,
                device=config.device,
            )
        except Exception as exc:
            _report(0.75, f"Stage 2/4: Pose unavailable ({exc}); keeping ball & goal tracking active.")
            pose_analyser = None

    raw_pose_frames: List[PoseFrameMetrics] = []
    pose_done = 0
    scaled_person_xy = person_seed.scaled_xy(width, height) if person_seed is not None else None
    if pose_analyser is not None:
        for idx, t_sec, frame, _, _, _ in _iter_video_frames(
            video_path,
            timestamps_sec,
            frame_stride=config.frame_stride,
            start_frame=win_start,
            end_frame=win_end,
        ):
            try:
                pf = pose_analyser.detect_frame(
                    frame,
                    idx,
                    t_sec,
                    ball_seed_xy=tracker.lock_pos,
                    person_seed_xy=scaled_person_xy,
                )
            except Exception:
                pf = None
            if pf is not None:
                raw_pose_frames.append(pf)
            pose_done += 1
            if pose_done % 4 == 0:
                frac = 0.32 + 0.48 * min(1.0, pose_done / float(max(1, window_len // max(1, config.frame_stride))))
                _report(frac, f"Stage 2/4: YOLOv8n-Pose ({pose_done}/{window_len} window frames)...")

    gc.collect()
    stage_timings["pose_estimation_sec"] = round(time.perf_counter() - t_pose_start, 2)

    # ------------------------------------------------------------------
    # Stage 3: Foot-overlap filtering, smoothed kinematics, pose summary & scoring
    # ------------------------------------------------------------------
    _report(0.82, "Stage 3/4: Smoothing trajectory & computing scorecard...")
    t_score_start = time.perf_counter()

    pose_by_idx = {pf.frame_index: pf for pf in raw_pose_frames}
    filtered_ball_dets = filter_foot_overlap_detections(
        raw_ball_dets=raw_ball_dets,
        pose_frames_by_idx=pose_by_idx,
        ball_radius_px=tracker.r,
        conf_threshold=config.keypoint_conf_threshold,
        launch_frame=tracker.launch_frame,
    )

    ball_summary = compute_ball_kinematics(
        raw_detections=filtered_ball_dets,
        frame_width=width,
        frame_height=height,
        total_processed_frames=processed_count,
        used_real_timestamps=used_real_ts,
        max_jump_diag_ratio=config.max_ball_jump_diag_ratio,
        smooth_window=config.trajectory_smooth_window,
        initial_flight_frames=config.peak_speed_initial_flight_frames,
        min_flight_frames=config.min_flight_frames_for_high_conf,
        launch_frame=tracker.launch_frame,
        launch_time_sec=tracker.launch_time_sec,
        shake_frame_count=tracker.shake_frame_count,
    )

    ball_at_launch_xy = tracker.lock_pos
    if ball_summary.launch_frame is not None and ball_summary.launch_frame in ball_summary.detections:
        ball_at_launch_xy = ball_summary.detections[ball_summary.launch_frame].center_xy

    pose_summary = summarise_pose_sequence(
        raw_frames=raw_pose_frames,
        total_processed_frames=window_len,
        conf_threshold=config.keypoint_conf_threshold,
        launch_frame=ball_summary.launch_frame,
        launch_time_sec=ball_summary.launch_time_sec,
        ball_pos_at_launch=ball_at_launch_xy,
        metrics_before_sec=config.pose_metrics_before_sec,
        metrics_after_sec=config.pose_metrics_after_sec,
        smooth_window=config.trajectory_smooth_window,
    )

    # Effective physical scale: operator calibration takes priority, else ball-size fallback
    effective_cal = resolve_effective_calibration(
        operator_calibration=calibration,
        ball_radius_px=tracker.r,
        ball_diameter_m=config.ball_diameter_m,
    )

    scorecard = compute_performance_scorecard(
        pose_summary=pose_summary,
        ball_summary=ball_summary,
        config=config,
        calibration=effective_cal,
    )
    goal_detection = detect_goal_crossing(
        detections=list(ball_summary.detections.values()),
        goal_cal=goal_calibration,
        frame_width=width,
        frame_height=height,
        ball_seed_xy=ball_seed.point_xy,
        ball_seed_radius_px=ball_seed.radius_px,
        ball_seed_frame_size=ball_seed.frame_size,
        ball_diameter_m=config.ball_diameter_m,
    )
    scorecard = apply_miss_penalty(scorecard, goal_detection, config)

    # Post-kick camera-shift check (goal line remains frozen during kick)
    post_kick_shift: Optional[ShiftCheckResult] = None
    if shift_reference is not None and last_frame_bgr is not None:
        post_kick_shift = estimate_camera_shift(
            shift_reference,
            last_frame_bgr,
            config,
            is_rgb=False,
            frozen=True,
        )

    validity_gate = evaluate_validity_gates(
        ball_summary=ball_summary,
        pose_summary=pose_summary,
        scorecard=scorecard,
        config=config,
        video_fps=fps,
        measured_fps=measured_fps,
        dropped_frames=dropped_frames,
        post_kick_shift=post_kick_shift,
    )
    if not validity_gate.passed and log_faults:
        append_fault_log(out_dir, validity_gate, video_path=video_path)
    stage_timings["scoring_sec"] = round(time.perf_counter() - t_score_start, 2)

    # ------------------------------------------------------------------
    # Stage 4: Optional annotated JPEG snapshots (launch, peak speed, window end)
    # ------------------------------------------------------------------
    snapshot_items: List[Tuple[Path, str]] = []
    if config.save_annotated_snapshots:
        _report(0.90, "Stage 4/4: Saving annotated kick snapshots...")
        t_snap_start = time.perf_counter()
        try:
            snapshot_items = _save_key_snapshots(
                video_path=video_path,
                out_dir=out_dir,
                timestamps_sec=timestamps_sec,
                win_start=win_start,
                win_end=win_end,
                ball_summary=ball_summary,
                pose_summary=pose_summary,
                calibration=effective_cal,
                conf_threshold=config.keypoint_conf_threshold,
                goal_calibration=goal_calibration,
                goal_detection=goal_detection,
            )
        except Exception:
            snapshot_items = []
        stage_timings["snapshots_sec"] = round(time.perf_counter() - t_snap_start, 2)

    # Automatic housekeeping: keep only the newest N sessions (raw clips + snapshots)
    cleaned_files = cleanup_old_sessions(out_dir, keep_last=config.max_saved_sessions)

    elapsed = time.perf_counter() - t_start
    stage_timings["total_sec"] = round(elapsed, 2)
    _report(1.0, f"Done in {elapsed:.1f}s.")

    return PenaltyAnalysisReport(
        input_video_path=video_path,
        snapshot_items=snapshot_items,
        frame_width=width,
        frame_height=height,
        total_video_frames=processed_count,
        processed_frames=window_len,
        video_fps=fps,
        processing_time_sec=elapsed,
        ball_summary=ball_summary,
        pose_summary=pose_summary,
        calibration=effective_cal,
        scorecard=scorecard,
        goal_calibration=goal_calibration,
        goal_detection=goal_detection,
        kick_window_frames=(win_start, win_end),
        stage_timings_sec=stage_timings,
        cleaned_old_files=cleaned_files,
        post_kick_shift=post_kick_shift,
        validity_gate=validity_gate,
    )
