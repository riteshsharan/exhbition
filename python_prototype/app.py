"""Stage 7: Gradio operator interface for the Single-Player Penalty Kick Analyser.

Live-recording workflow (stationary camera, NO file uploads, NO replay video):
1. Startup preflight check verifies local yolov8n-pose.pt, free disk space, and camera.
2. Operator scans or enters the camera source and clicks "Test Camera & Grab Frame".
   If the camera cannot be opened: "Camera failed to open".
3. Operator clicks directly on the brightly coloured football inside the gridded frame.
4. Visitor steps up; operator clicks Start Recording (~1 s before kick) -> ONE kick -> Stop.
5. Operator clicks Analyse Penalty Kick (ball tracker on all frames -> kick window
   YOLOv8n-Pose at imgsz=480 -> smoothed speed, impact foot angle & scoring ->
   3 annotated JPEG snapshots).
6. Operator clicks Reset for Next Visitor (ball selection and calibration are kept).
"""

import argparse
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np

from ball_tracker import BallSeed, check_goalpost_ball_colour_overlap, create_ball_seed
from booth_controller import (
    MODE_AUTO,
    MODE_MANUAL,
    MODE_SEMI_AUTO,
    STATE_ANALYSING,
    STATE_ARMED,
    STATE_ERROR,
    STATE_RECORDING,
    STATE_RESULT,
    STATE_WAITING,
    AutoTriggerMonitor,
    BackgroundAnalysisQueue,
    format_health_strip_html,
)
from calibration import (
    BALL_SIZE_FALLBACK_LABEL,
    CalibrationData,
    PERSPECTIVE_LIMITATION_NOTE,
    build_calibration_from_points,
)
from camera_capture import (
    LiveCameraBuffer,
    OperatorVideoRecorder,
    format_camera_settings_summary,
    get_free_disk_space_gb,
    list_working_cameras,
    parse_camera_source,
    test_camera_source,
)
from camera_shift import CameraShiftReference, ShiftCheckResult, build_shift_reference, estimate_camera_shift
from config import AnalyserConfig
from goal_detector import GoalCalibrationData, build_goal_calibration_from_points
from pose_analyser import (
    AsyncPoseWorker,
    IMPACT_FOOT_ANGLE_NOTE,
    PoseAnalyser,
    draw_pose_skeleton,
    get_shared_pose_analyser,
)
from preflight import format_preflight_markdown, print_preflight_report, run_preflight_checks
from session_state import (
    PersonSeed,
    check_calibration_sanity,
    load_session_calibration,
    save_session_calibration,
    validate_and_build_session_calibration,
)
from video_processor import PenaltyAnalysisReport, analyse_penalty_video


CONFIG = AnalyserConfig()
RECORDER = OperatorVideoRecorder(
    output_dir=CONFIG.ensure_output_dir(),
    target_fps=CONFIG.record_target_fps,
    width=CONFIG.record_width,
    height=CONFIG.record_height,
    target_exposure=CONFIG.camera_target_exposure,
    retries=CONFIG.camera_open_retries,
    retry_delay_sec=CONFIG.camera_retry_delay_sec,
    min_recommended_fps=CONFIG.min_recommended_fps,
)
LIVE_BUFFER = LiveCameraBuffer(
    width=CONFIG.record_width,
    height=CONFIG.record_height,
    target_fps=CONFIG.record_target_fps,
    target_exposure=CONFIG.camera_target_exposure,
    preroll_seconds=CONFIG.preroll_seconds,
    stall_timeout_sec=CONFIG.camera_stall_timeout_sec,
    reconnect_interval_sec=CONFIG.camera_reconnect_interval_sec,
)
AUTO_MONITOR = AutoTriggerMonitor(CONFIG)
ANALYSIS_QUEUE = BackgroundAnalysisQueue()
PREWARMED_POSE: Optional[PoseAnalyser] = None
LIVE_POSE_WORKER: Optional[AsyncPoseWorker] = None
POSE_STATUS_MESSAGE: str = "Pose model not initialised yet."
_POSE_INIT_LOCK = threading.Lock()
_LIVE_POSE_FRAME_ID: int = 0


def initialize_pose_once() -> str:
    """Lazily import ultralytics and load yolov8n-pose.pt ONCE at startup (never per frame)."""
    global PREWARMED_POSE, LIVE_POSE_WORKER, POSE_STATUS_MESSAGE
    with _POSE_INIT_LOCK:
        if LIVE_POSE_WORKER is not None and PREWARMED_POSE is not None:
            return POSE_STATUS_MESSAGE
        live_imgsz = min(416, max(320, int(CONFIG.pose_imgsz)))
        live_stride = 3  # Tuned for i3-1215U CPU live preview without blocking capture
        try:
            PREWARMED_POSE = get_shared_pose_analyser(
                model_path=CONFIG.pose_model_path,
                conf_threshold=CONFIG.keypoint_conf_threshold,
                imgsz=int(CONFIG.pose_imgsz),
                device=CONFIG.device,
            )
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            PREWARMED_POSE.detect_frame(dummy, 0, 0.0)
            LIVE_POSE_WORKER = AsyncPoseWorker(
                model_path=CONFIG.pose_model_path,
                conf_threshold=CONFIG.keypoint_conf_threshold,
                imgsz=live_imgsz,
                device=CONFIG.device,
                frame_stride=live_stride,
                analyser=PREWARMED_POSE,
            )
            POSE_STATUS_MESSAGE = (
                f"YOLOv8n-pose loaded once at startup (live imgsz={live_imgsz}, "
                f"every {live_stride} frames, CPU)."
            )
        except Exception as exc:
            PREWARMED_POSE = None
            LIVE_POSE_WORKER = None
            POSE_STATUS_MESSAGE = (
                f"Pose unavailable (app & ball/goal tracking remain active): {exc}"
            )
        return POSE_STATUS_MESSAGE


def _extract_first_frame_rgb(video_path: str) -> Optional[np.ndarray]:
    if not video_path:
        return None
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _draw_grid_overlay(
    image_rgb: Optional[np.ndarray],
    cols: int = 12,
    rows: int = 8,
) -> Optional[np.ndarray]:
    """Draw a crisp coordinate grid directly inside the camera frame."""
    if image_rgb is None:
        return None
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    overlay = canvas.copy()

    for c in range(1, cols):
        x = int(round(w * c / cols))
        cv2.line(overlay, (x, 0), (x, h), (226, 232, 240), 1, cv2.LINE_AA)
    for r in range(1, rows):
        y = int(round(h * r / rows))
        cv2.line(overlay, (0, y), (w, y), (226, 232, 240), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)

    for c in range(cols):
        label = chr(ord("A") + c)
        x = int(round(w * (c + 0.08) / cols))
        cv2.putText(canvas, label, (x, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (248, 250, 252), 1, cv2.LINE_AA)
    for r in range(rows):
        y = int(round(h * (r + 0.25) / rows))
        cv2.putText(canvas, str(r + 1), (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (248, 250, 252), 1, cv2.LINE_AA)
    return canvas


def _draw_calibration_overlay(
    image_rgb: Optional[np.ndarray],
    points: List[Tuple[float, float]],
) -> Optional[np.ndarray]:
    if image_rgb is None:
        return None
    canvas = image_rgb.copy()
    for idx, (x, y) in enumerate(points):
        pt = (int(round(x)), int(round(y)))
        cv2.circle(canvas, pt, 7, (5, 150, 105), -1)
        cv2.putText(
            canvas,
            "P1" if idx == 0 else "P2",
            (pt[0] + 10, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (5, 150, 105),
            2,
            cv2.LINE_AA,
        )
    if len(points) == 2:
        p1 = (int(round(points[0][0])), int(round(points[0][1])))
        p2 = (int(round(points[1][0])), int(round(points[1][1])))
        cv2.line(canvas, p1, p2, (5, 150, 105), 2, cv2.LINE_AA)
    return canvas


def _draw_ball_seed(image_rgb: Optional[np.ndarray], seed: Optional[BallSeed]) -> Optional[np.ndarray]:
    """Green target marker showing the locked ball on the gridded camera frame."""
    if image_rgb is None or seed is None:
        return image_rgb
    canvas = image_rgb.copy()
    cx, cy = int(round(seed.point_xy[0])), int(round(seed.point_xy[1]))
    cv2.circle(canvas, (cx, cy), max(4, int(round(seed.radius_px))), (0, 220, 60), 2, cv2.LINE_AA)
    cv2.drawMarker(canvas, (cx, cy), (0, 220, 60), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "BALL",
        (cx + int(seed.radius_px) + 6, cy - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 220, 60),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _draw_person_seed(image_rgb: Optional[np.ndarray], person_seed: Optional[PersonSeed]) -> Optional[np.ndarray]:
    """Amber target marker showing the selected person (kicker) on the gridded camera frame."""
    if image_rgb is None or person_seed is None:
        return image_rgb
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    px, py = person_seed.scaled_xy(w, h)
    cx, cy = int(round(px)), int(round(py))
    cv2.circle(canvas, (cx, cy), 18, (245, 158, 11), 2, cv2.LINE_AA)
    cv2.drawMarker(canvas, (cx, cy), (245, 158, 11), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "PERSON",
        (cx + 22, max(22, cy - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (245, 158, 11),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _empty_goalposts() -> Dict[str, List[Tuple[float, float]]]:
    return {"post1": [], "post2": []}


def _draw_goal_overlay(
    image_rgb: Optional[np.ndarray],
    goal_posts_norm: Optional[Dict[str, List[Tuple[float, float]]]],
    goal_cal: Optional[GoalCalibrationData] = None,
) -> Optional[np.ndarray]:
    """Draw the 2 operator-selected goalposts & perspective goal mouth on the preview frame."""
    if image_rgb is None or not goal_posts_norm:
        return image_rgb
    p1_list = goal_posts_norm.get("post1") or []
    p2_list = goal_posts_norm.get("post2") or []
    if not p1_list and not p2_list and goal_cal is None:
        return image_rgb

    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]

    def _to_px(norm_pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(norm_pt[0] * w)), int(round(norm_pt[1] * h)))

    # Draw calibrated perspective goal mouth first if valid
    if goal_cal is not None and goal_cal.validate(w, h)[0]:
        lb, lt, rt, rb = goal_cal.get_canonical_quad_px(w, h)
        pts_poly = np.array(
            [
                [int(round(lb[0])), int(round(lb[1]))],
                [int(round(lt[0])), int(round(lt[1]))],
                [int(round(rt[0])), int(round(rt[1]))],
                [int(round(rb[0])), int(round(rb[1]))],
            ],
            dtype=np.int32,
        )
        tint = canvas.copy()
        cv2.fillPoly(tint, [pts_poly], (14, 165, 233))
        cv2.addWeighted(tint, 0.16, canvas, 0.84, 0, canvas)
        # Posts and crossbar in cyan-blue (RGB), ground goal-line in amber-gold (RGB)
        cv2.line(canvas, tuple(pts_poly[0]), tuple(pts_poly[1]), (14, 165, 233), 3, cv2.LINE_AA)
        cv2.line(canvas, tuple(pts_poly[3]), tuple(pts_poly[2]), (14, 165, 233), 3, cv2.LINE_AA)
        cv2.line(canvas, tuple(pts_poly[1]), tuple(pts_poly[2]), (14, 165, 233), 2, cv2.LINE_AA)
        cv2.line(canvas, tuple(pts_poly[0]), tuple(pts_poly[3]), (245, 158, 11), 3, cv2.LINE_AA)
    else:
        if len(p1_list) == 2:
            cv2.line(canvas, _to_px(p1_list[0]), _to_px(p1_list[1]), (14, 165, 233), 3, cv2.LINE_AA)
        if len(p2_list) == 2:
            cv2.line(canvas, _to_px(p2_list[0]), _to_px(p2_list[1]), (14, 165, 233), 3, cv2.LINE_AA)

    for label, pts_list in [("Post 1", p1_list), ("Post 2", p2_list)]:
        if not pts_list:
            continue
        px_pts = [_to_px(pt) for pt in pts_list]
        for pt in px_pts:
            cv2.circle(canvas, pt, 5, (14, 165, 233), -1)
            cv2.circle(canvas, pt, 7, (255, 255, 255), 1)
        # Label each goalpost cleanly near its top-most clicked endpoint
        anchor = min(px_pts, key=lambda p: p[1])
        tx = min(w - 64, anchor[0] + 9)
        ty = max(20, anchor[1] - 8)
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (14, 165, 233), 1, cv2.LINE_AA)

    return canvas


def _evaluate_goal_posts(
    goal_posts_norm: Optional[Dict[str, List[Tuple[float, float]]]],
    base_img: Optional[np.ndarray],
    post1_length_m: Optional[float],
    post2_length_m: Optional[float],
) -> Tuple[Optional[GoalCalibrationData], str]:
    posts = goal_posts_norm or _empty_goalposts()
    p1_list = posts.get("post1") or []
    p2_list = posts.get("post2") or []

    if post1_length_m is not None and float(post1_length_m) <= 0.0:
        return None, "Post 1 length must be > 0 m."
    if post2_length_m is not None and float(post2_length_m) <= 0.0:
        return None, "Post 2 length must be > 0 m."

    if len(p1_list) < 2 or len(p2_list) < 2:
        if len(p1_list) == 0 and len(p2_list) == 0:
            return None, "Goalposts not set yet. Select 'Goalpost 1' and click its bottom and top, then 'Goalpost 2'."
        return (
            None,
            f"Post 1: {len(p1_list)}/2 pts · Post 2: {len(p2_list)}/2 pts. "
            f"Click the bottom and top of both goalposts to complete calibration.",
        )

    if base_img is not None:
        h, w = base_img.shape[:2]
    else:
        w, h = CONFIG.record_width, CONFIG.record_height

    p1_a = (p1_list[0][0] * w, p1_list[0][1] * h)
    p1_b = (p1_list[1][0] * w, p1_list[1][1] * h)
    p2_a = (p2_list[0][0] * w, p2_list[0][1] * h)
    p2_b = (p2_list[1][0] * w, p2_list[1][1] * h)

    cal, msg = build_goal_calibration_from_points(
        p1_a,
        p1_b,
        p2_a,
        p2_b,
        w,
        h,
        post1_length_m=post1_length_m,
        post2_length_m=post2_length_m,
    )
    if cal is None:
        return None, f"Invalid goalpost selection: {msg} Re-click either goalpost to fix."

    geom = cal.post_geometry_summary(w, h)
    len_parts: List[str] = []
    if cal.post1_length_m is not None:
        len_parts.append(f"P1 {cal.post1_length_m:.2f} m")
    if cal.post2_length_m is not None:
        len_parts.append(f"P2 {cal.post2_length_m:.2f} m")
    gh_txt = f" | {' / '.join(len_parts)}" if len_parts else " | Post lengths not set"
    status = (
        f"2 Goalposts calibrated: Post 1={geom['post1_height_px']} px (tilt {geom['post1_tilt_deg']} deg), "
        f"Post 2={geom['post2_height_px']} px (tilt {geom['post2_tilt_deg']} deg), "
        f"height ratio={geom['perspective_height_ratio']}x{gh_txt}."
    )
    return cal, status


def _render_gridded_frame(
    base_img: Optional[np.ndarray],
    seed: Optional[BallSeed],
    points: List[Tuple[float, float]],
    goal_posts_norm: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    goal_cal: Optional[GoalCalibrationData] = None,
    person_seed: Optional[PersonSeed] = None,
) -> Optional[np.ndarray]:
    if base_img is None:
        return None
    gridded = _draw_grid_overlay(base_img)
    gridded = _draw_goal_overlay(gridded, goal_posts_norm, goal_cal)
    gridded = _draw_person_seed(gridded, person_seed)
    gridded = _draw_ball_seed(gridded, seed)
    if points:
        gridded = _draw_calibration_overlay(gridded, points)
    return gridded


def _scale_ball_seed_xy(seed: Optional[BallSeed], width: int, height: int) -> Optional[Tuple[float, float]]:
    if seed is None:
        return None
    sx = width / float(seed.frame_size[0] or width or 1)
    sy = height / float(seed.frame_size[1] or height or 1)
    return (seed.point_xy[0] * sx, seed.point_xy[1] * sy)


def _render_live_frame_with_overlays(
    frame_bgr: Optional[np.ndarray],
    seed: Optional[BallSeed],
    points: List[Tuple[float, float]],
    goal_posts_norm: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    goal_cal: Optional[GoalCalibrationData] = None,
    person_seed: Optional[PersonSeed] = None,
    submit_pose: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    """Overlay decoupled live YOLOv8n-pose skeleton + existing grid/goal/seed overlays.

    Returns `(raw_rgb, annotated_rgb, person_detected)`.
    """
    global _LIVE_POSE_FRAME_ID
    if frame_bgr is None:
        return None, None, False

    raw_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    display_bgr = frame_bgr.copy()
    person_detected = False

    if LIVE_POSE_WORKER is not None and LIVE_POSE_WORKER.is_ready:
        fh, fw = display_bgr.shape[:2]
        b_xy = _scale_ball_seed_xy(seed, fw, fh)
        p_xy = person_seed.scaled_xy(fw, fh) if person_seed is not None else None
        if submit_pose:
            _LIVE_POSE_FRAME_ID += 1
            try:
                LIVE_POSE_WORKER.submit(
                    display_bgr,
                    _LIVE_POSE_FRAME_ID,
                    time.perf_counter(),
                    ball_seed_xy=b_xy,
                    person_seed_xy=p_xy,
                )
            except Exception:
                pass
        live_pose = LIVE_POSE_WORKER.get_latest_pose()
        if live_pose is not None:
            person_detected = True
            display_bgr = draw_pose_skeleton(
                display_bgr,
                live_pose,
                conf_threshold=CONFIG.keypoint_conf_threshold,
            )

    display_rgb = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)
    annotated = _render_gridded_frame(display_rgb, seed, points, goal_posts_norm, goal_cal, person_seed)
    return raw_rgb, annotated, person_detected


def _disk_warning_suffix() -> str:
    free_gb = get_free_disk_space_gb(CONFIG.output_dir)
    if free_gb < CONFIG.min_free_disk_gb:
        return f" | WARNING: Low disk space ({free_gb:.2f} GB free, under {CONFIG.min_free_disk_gb:.1f} GB)."
    return ""


def _apply_small_shift_to_calibration(
    shift_res: ShiftCheckResult,
    goal_cal: Optional[GoalCalibrationData],
    goal_posts: Optional[Dict[str, List[Tuple[float, float]]]],
    cal: Optional[CalibrationData],
) -> Tuple[Optional[GoalCalibrationData], Dict[str, List[Tuple[float, float]]], Optional[CalibrationData]]:
    """Silently shift goal-line points and calibration endpoints on a small camera shift."""
    new_goal_cal = goal_cal.shifted_by(shift_res.dx_px, shift_res.dy_px) if goal_cal is not None else None
    new_cal = cal.shifted_by(shift_res.dx_px, shift_res.dy_px) if cal is not None else None
    new_posts = {
        "post1": list((goal_posts or {}).get("post1") or []),
        "post2": list((goal_posts or {}).get("post2") or []),
    }
    if new_goal_cal is not None:
        w = float(new_goal_cal.ref_frame_size[0] or 1)
        h = float(new_goal_cal.ref_frame_size[1] or 1)
        pts = new_goal_cal.get_posts_px()
        new_posts = {
            "post1": [
                (pts["post1_bottom"][0] / w, pts["post1_bottom"][1] / h),
                (pts["post1_top"][0] / w, pts["post1_top"][1] / h),
            ],
            "post2": [
                (pts["post2_bottom"][0] / w, pts["post2_bottom"][1] / h),
                (pts["post2_top"][0] / w, pts["post2_top"][1] / h),
            ],
        }
    return new_goal_cal, new_posts, new_cal


def _format_report_outputs(report: PenaltyAnalysisReport):
    """Format PenaltyAnalysisReport into gallery, markdown, json, status, and retake visibility."""
    data = report.to_display_dict()
    sc = data["scorecard"]
    bm = data["ball_metrics"]
    pm = data["pose_metrics_2d"]
    timings = data["stage_timings_sec"]
    gate = report.validity_gate

    if gate is not None and not gate.passed:
        reasons_md = "\n".join(f"- {r}" for r in gate.fault_reasons)
        retake_md = (
            "### Let's try again!\n"
            "A technical glitch affected this clip, so we didn't score it:\n"
            f"{reasons_md}\n\n"
            "*Press **Confirm Retake (Let's Try Again)** to reset for another kick.*"
        )
        gallery_items = [(str(p), caption) for p, caption in report.snapshot_items]
        status_msg = f"Technical fault detected ({', '.join(gate.fault_codes)}). Confirm retake to try again."
        return gallery_items, retake_md, data, status_msg, True

    def _fmt_score(val) -> str:
        if sc["low_confidence"]:
            return "Low confidence"
        return f"{val} / 100" if val is not None else "N/A"

    if bm["peak_speed_km_h"] is not None:
        scale_note = f" *({bm['speed_scale_label']})*"
        low_tag = " **[LOW CONFIDENCE: <5 flight frames]**" if bm["peak_speed_flagged_low_conf"] else ""
        ball_speed_line = (
            f"**{bm['peak_speed_km_h']} km/h** ({bm['peak_speed_m_s']} m/s · {bm['peak_speed_px_s']} px/s)"
            f"{scale_note}{low_tag}"
        )
    elif bm["peak_speed_px_s"] is not None:
        ball_speed_line = f"**{bm['peak_speed_px_s']} px/s** *(no metric scale)*"
    else:
        ball_speed_line = "Not detected"

    if pm["impact_foot_peak_speed_km_h"] is not None:
        foot_speed_line = f"{pm['impact_foot_peak_speed_km_h']} km/h ({pm['impact_foot_peak_speed_px_s']} px/s)"
    elif pm["impact_foot_peak_speed_px_s"] is not None:
        foot_speed_line = f"{pm['impact_foot_peak_speed_px_s']} px/s"
    else:
        foot_speed_line = "N/A"

    if pm["impact_foot_angle_deg"] is not None:
        foot_angle_line = f"**{pm['impact_foot_angle_deg']} deg** *(0 deg = horizontal, 90 deg = pointing down)*"
    else:
        foot_angle_line = "Unavailable at launch frame"

    stage_str = " · ".join(f"{k.replace('_sec', '')}: {v}s" for k, v in timings.items())
    gd = data.get("goal_detection", {})
    gd_status = gd.get("status", "NOT_CALIBRATED")
    if gd_status == "NOT_CALIBRATED":
        goal_md_block = "**Goal Detection:** *Goalposts not calibrated* (select Goalpost 1 and Goalpost 2 to enable)."
    else:
        spot_part = f" — **{gd.get('spot_label')}**" if gd.get("spot_label") else ""
        lim_list = gd.get("limitations") or []
        lim_text = f"  \n  *Limitations:* {' '.join(lim_list)}" if lim_list else ""
        goal_md_block = (
            f"**Goal Detection:** **{gd_status}**{spot_part} "
            f"(Confidence: `{gd.get('confidence', 'N/A')}`) — {gd.get('reason', '')}{lim_text}"
        )

    if sc.get("score_mode") == "ball_only":
        header_line = (
            f"### BALL-ONLY SCORE: **{sc.get('ball_only_score')} / 100** "
            "*(Pose unavailable — scored from ball speed only)*\n"
        )
    else:
        header_line = f"### Prototype Performance Index: **{_fmt_score(sc['overall_prototype_index'])}**\n"

    md = (
        f"{header_line}"
        f"- **Form:** {_fmt_score(sc['form_score'])}\n"
        f"- **Technique:** {_fmt_score(sc['technique_score'])}\n"
        f"- **Power:** {_fmt_score(sc['power_score'])}\n\n"
        f"{goal_md_block}\n\n"
        f"**Peak Ball Speed (smoothed launch):** {ball_speed_line}  \n"
        f"**Impact Foot Angle (at launch):** {foot_angle_line}  \n"
        f"> *{IMPACT_FOOT_ANGLE_NOTE}*\n\n"
        f"**Tracking Quality:** Confidence `{bm['tracking_confidence']}` · "
        f"In-flight frames: `{bm['in_flight_frames']}` · Longest gap: `{bm['longest_flight_gap']}` frames · "
        f"Camera shake/lighting frames: `{bm['shake_frame_count']}`  \n"
        f"**Mean Torso Lean (2D kick sub-window):** {pm['mean_torso_inclination_deg']} deg  \n"
        f"**Impact Knee Min / Max:** {pm['impact_knee_min_deg']} deg / {pm['impact_knee_max_deg']} deg  \n"
        f"**Plant Knee Mean:** {pm['plant_knee_mean_deg']} deg  \n"
        f"**Impact-Leg Ankle Peak Speed (smoothed):** {foot_speed_line}  \n"
        f"**Kick Window Analysed:** frames `{data['kick_window_frames'][0]}`–`{data['kick_window_frames'][1]}` "
        f"(out of {report.total_video_frames})  \n"
        f"**Stage Timings:** {stage_str}\n\n"
        f"*{sc['disclaimer']}*"
    )

    gallery_items = [(str(p), caption) for p, caption in report.snapshot_items]
    status_msg = f"Analysis complete in {data['processing_time_sec']}s ({stage_str}).{_disk_warning_suffix()}"
    return gallery_items, md, data, status_msg, False


def build_gradio_app(preflight_md: str = "") -> gr.Blocks:
    pose_status_msg = initialize_pose_once()

    with gr.Blocks(title="Football Penalty Kick Analyser — Beta v2") as demo:
        gr.Markdown(
            "# Football Penalty Kick Analyser (Beta v2)\n"
            "Single stationary camera, live recording only. Click the orange/yellow football on the gridded camera frame; "
            "a colour+motion tracker follows only that ball, and YOLOv8n-Pose analyses the kick window on CPU."
        )
        if preflight_md:
            gr.Markdown(preflight_md)
        pose_status_md = gr.Markdown(f"**Pose Model:** {pose_status_msg}")

        saved_cal = load_session_calibration(CONFIG.session_calibration_file)
        init_cal_pts = [tuple(pt) for pt in saved_cal["cal_points"]] if saved_cal else []
        init_ref_label = saved_cal.get("reference_label", "") if saved_cal else ""
        init_known_len = saved_cal.get("known_length_m") if saved_cal else None
        init_p1_len = saved_cal.get("post1_length_m") if saved_cal else None
        init_p2_len = saved_cal.get("post2_length_m") if saved_cal else None
        init_goal_posts = (
            {
                "post1": [tuple(pt) for pt in (saved_cal.get("goal_posts", {}).get("post1") or [])],
                "post2": [tuple(pt) for pt in (saved_cal.get("goal_posts", {}).get("post2") or [])],
            }
            if saved_cal
            else _empty_goalposts()
        )

        health_strip_html = gr.HTML(
            value=format_health_strip_html(
                camera_alive=False,
                reconnecting=False,
                fps=0.0,
                shift_result=None,
                ball_on_spot=False,
                kicker_detected=False,
                operator_mode=CONFIG.default_operator_mode,
                queue_size=0,
                output_dir=CONFIG.output_dir,
                min_recommended_fps=CONFIG.min_recommended_fps,
                min_free_disk_gb=CONFIG.min_free_disk_gb,
            )
        )
        booth_state_md = gr.Markdown(f"**Booth State:** `{STATE_WAITING}`")
        reset_error_btn = gr.Button("Something went wrong - press to reset", variant="stop", visible=False)

        recorded_video_state = gr.State(value=None)
        timestamps_path_state = gr.State(value=None)
        cal_base_image_state = gr.State(value=None)
        cal_points_state = gr.State(value=init_cal_pts)
        calibration_state = gr.State(value=None)
        ball_seed_state = gr.State(value=None)
        person_seed_state = gr.State(value=None)
        goal_posts_state = gr.State(value=init_goal_posts)
        goal_calibration_state = gr.State(value=None)
        session_active_state = gr.State(value=False)
        shift_reference_state = gr.State(value=None)
        booth_state_val = gr.State(value=STATE_WAITING)
        last_shift_state = gr.State(value=None)
        last_rec_stats_state = gr.State(value={"measured_fps": None, "dropped_frames": 0})

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Live Stationary Camera")
                camera_source_input = gr.Textbox(
                    label="Camera Source (index 0 / 1 / 2, or phone stream URL e.g. DroidCam / Iriun / IP Webcam)",
                    value=str(CONFIG.camera_source),
                    placeholder="0, 1, 2 or http://192.168.1.50:8080/video",
                )
                camera_error_md = gr.Markdown(value="", visible=False)
                operator_mode_radio = gr.Radio(
                    choices=[MODE_AUTO, MODE_SEMI_AUTO, MODE_MANUAL],
                    value=CONFIG.default_operator_mode,
                    label="Operator Mode (AUTO / SEMI-AUTO / MANUAL)",
                )
                with gr.Row():
                    scan_cam_btn = gr.Button("Scan Cameras (0-4)")
                    test_cam_btn = gr.Button("Connect / Test Camera")
                with gr.Row():
                    arm_btn = gr.Button("Arm Visitor (Semi-Auto)")
                    start_rec_btn = gr.Button("Start", variant="primary")
                    stop_rec_btn = gr.Button("Stop & Analyse", variant="stop")
                    reset_booth_btn = gr.Button("Reset")
                    discard_btn = gr.Button("Discard Attempt")

                operator_status = gr.Textbox(
                    label="Operator Status & Warnings",
                    value="Ready. Enter the camera source and click Connect / Test Camera.",
                    interactive=False,
                    lines=3,
                )
                camera_settings_box = gr.Textbox(
                    label="Camera Hardware Controls (best-effort locks)",
                    value="Not tested yet.",
                    interactive=False,
                )

                gr.Markdown("### 2. Session & Individual Calibration")
                gr.Markdown(
                    "**Session Setup (fixed throughout session):** select *Calibrate length* (Reference Object + Known Length) and *Goalpost 1* / *Goalpost 2* + Post 1 & Post 2 lengths, then click **Start Session**.  \n"
                    "**Individual Calibration (per person):** select *Select person* and *Select ball* before each kick."
                )
                with gr.Row():
                    start_session_btn = gr.Button("Start Session", variant="primary")
                    end_session_btn = gr.Button("End Session")
                session_status = gr.Textbox(
                    label="Session Status",
                    value="Session setup: select Reference Object, enter Known Length, Post 1 Length, and Post 2 Length, then click Start Session.",
                    interactive=False,
                    lines=2,
                )
                click_mode = gr.Radio(
                    choices=["Select ball", "Select person (optional override)", "Goalpost 1", "Goalpost 2", "Calibrate length"],
                    value="Calibrate length",
                    label="Click mode",
                )
                live_preview_chk = gr.Checkbox(
                    label="Live Camera + Pose Skeleton Preview (uncheck to freeze frame for clicking)",
                    value=True,
                )
                cal_image = gr.Image(
                    label="Live Camera Frame with Pose Skeleton & Overlays (click ball, person, goalposts, or calibration points)",
                    interactive=False,
                )
                with gr.Accordion("2-Goalpost Calibration (Post 1 & Post 2)", open=True):
                    with gr.Row():
                        post1_len_input = gr.Number(
                            label="Post 1 Length (m)",
                            value=init_p1_len,
                            precision=3,
                            placeholder="e.g. 2.44",
                        )
                        post2_len_input = gr.Number(
                            label="Post 2 Length (m)",
                            value=init_p2_len,
                            precision=3,
                            placeholder="e.g. 2.44",
                        )
                    with gr.Row():
                        clear_post1_btn = gr.Button("Clear Post 1")
                        clear_post2_btn = gr.Button("Clear Post 2")
                        clear_goal_btn = gr.Button("Clear Both Posts")
                    goal_cal_status = gr.Textbox(
                        label="Goalpost Calibration Status",
                        value="Goalposts not set yet. Select 'Goalpost 1' and click its bottom and top, then 'Goalpost 2'.",
                        interactive=False,
                        lines=2,
                    )
                with gr.Row():
                    known_len_input = gr.Number(
                        label="Known Reference Object Length (metres)",
                        value=init_known_len,
                        precision=3,
                        placeholder="e.g. 2.44",
                    )
                    ref_label_input = gr.Textbox(
                        label="Reference Object",
                        value=init_ref_label,
                        placeholder="e.g. Goalpost height or 1m floor strip",
                    )
                with gr.Row():
                    apply_cal_btn = gr.Button("Apply Calibration")
                    clear_cal_btn = gr.Button("Clear Calibration")
                cal_status = gr.Textbox(
                    label="Calibration Status",
                    value=f"No operator calibration — will fall back to ball diameter ({CONFIG.ball_diameter_m:.2f} m: {BALL_SIZE_FALLBACK_LABEL}).",
                    interactive=False,
                    lines=2,
                )

            with gr.Column(scale=1):
                gr.Markdown("### 3. Analysis & Exhibition Scorecard")
                with gr.Row():
                    imgsz_dropdown = gr.Dropdown(
                        label="Pose model input size (default 480 for ~15 s on i3 CPU)",
                        choices=[640, 480, 320],
                        value=CONFIG.pose_imgsz,
                    )
                    stride_slider = gr.Slider(
                        label="Pose frame stride inside kick window (1 = every frame)",
                        minimum=1,
                        maximum=3,
                        step=1,
                        value=CONFIG.frame_stride,
                    )
                with gr.Row():
                    analyse_btn = gr.Button("Analyse Penalty Kick", variant="primary")
                    retake_btn = gr.Button("Confirm Retake (Let's Try Again)", variant="stop", visible=False)
                    reset_btn = gr.Button("Next Visitor")

                snapshots_gallery = gr.Gallery(
                    label="Key Kick Snapshots (Launch · Peak Speed · Window End)",
                    columns=3,
                    height="auto",
                )
                scorecard_md = gr.Markdown("No kick analysed yet.")
                raw_json_out = gr.JSON(label="Extracted Computer-Vision Measurements")

        def on_scan_cameras():
            found = list_working_cameras(max_index=4)
            if not found:
                return "No working cameras found on indices 0-4. Check USB cable or DroidCam/Iriun."
            summary = ", ".join(
                f"index {c['index']} ({c['width']}x{c['height']} @ {c['reported_fps']} FPS)"
                for c in found
            )
            return f"Working cameras found: {summary}"

        def on_test_camera(
            raw_src: str,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            goal_pts,
            goal_cal,
            person_seed: Optional[PersonSeed],
        ):
            if RECORDER.is_recording:
                return (
                    gr.update(),
                    gr.update(),
                    points,
                    "Recording is currently active. Click Stop & Analyse or Reset before switching camera sources.",
                    gr.update(),
                    gr.update(visible=False),
                )
            LIVE_BUFFER.stop()
            if LIVE_POSE_WORKER is not None:
                LIVE_POSE_WORKER.clear_latest_pose()
            cleaned = str(raw_src or "").strip()
            if not cleaned:
                err_msg = "Camera source is empty. Enter an index (0, 1, 2) or a stream URL."
                return (
                    None,
                    None,
                    points,
                    err_msg,
                    "Camera not opened.",
                    gr.update(value=f"**Camera Error:** {err_msg}", visible=True),
                )
            src = parse_camera_source(cleaned)
            res = test_camera_source(
                src,
                width=CONFIG.record_width,
                height=CONFIG.record_height,
                target_fps=CONFIG.record_target_fps,
                target_exposure=CONFIG.camera_target_exposure,
                retries=CONFIG.camera_open_retries,
                retry_delay_sec=CONFIG.camera_retry_delay_sec,
                min_recommended_fps=CONFIG.min_recommended_fps,
            )
            if not res["ok"]:
                err_text = f"{res['error']}. Check the index/URL, USB cable, or phone stream app, then try again."
                return (
                    None,
                    None,
                    points,
                    err_text,
                    "Camera not opened.",
                    gr.update(value=f"**Camera Error:** {err_text}", visible=True),
                )
            LIVE_BUFFER.start(src)
            frame = res["preview_frame_rgb"]
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            _, shown, _ = _render_live_frame_with_overlays(
                frame_bgr,
                seed,
                points,
                goal_pts,
                goal_cal,
                person_seed,
                submit_pose=True,
            )
            fps_val = res["reported_fps"]
            warn = (
                f" WARNING: Actual FPS ({fps_val:.1f}) is below {CONFIG.min_recommended_fps:.0f} FPS — "
                "fast kicks may blur or have too few in-flight frames."
                if res.get("low_fps_warning")
                else ""
            )
            msg = (
                f"Camera active ({res['width']}x{res['height']}, actual reported FPS: {fps_val:.1f}). "
                f"Configure session calibration or select Ball.{warn}{_disk_warning_suffix()}"
            )
            return frame, shown, points, msg, res.get("camera_settings_summary", ""), gr.update(value="", visible=False)

        def on_start_recording(
            raw_src: str,
            seed: Optional[BallSeed],
            person_seed: Optional[PersonSeed],
            session_active: bool,
            shift_ref: Optional[CameraShiftReference],
            goal_cal: Optional[GoalCalibrationData],
            goal_pts,
            cal: Optional[CalibrationData],
        ):
            if not session_active:
                return (
                    "Start a session first: select Reference Object, enter Known Length, Post 1 Length, and Post 2 Length, then click Start Session.",
                    gr.update(),
                    goal_cal,
                    goal_pts,
                    cal,
                    gr.update(),
                    gr.update(),
                )
            if seed is None:
                return (
                    "Select the ball centre first: switch to 'Select ball' and click the ball on the grid. (Recording not started.)",
                    gr.update(),
                    goal_cal,
                    goal_pts,
                    cal,
                    gr.update(),
                    gr.update(),
                )

            # Phase 1: Pre-arm / pre-start camera-shift check
            shift_res: Optional[ShiftCheckResult] = None
            live_bgr = LIVE_BUFFER.get_latest_bgr()
            if shift_ref is not None and live_bgr is not None:
                shift_res = estimate_camera_shift(shift_ref, live_bgr, CONFIG, is_rgb=False, frozen=False)
                if shift_res.arming_blocked:
                    return (
                        shift_res.message,
                        gr.update(),
                        goal_cal,
                        goal_pts,
                        cal,
                        STATE_WAITING,
                        f"**Booth State:** `{STATE_WAITING}` — {shift_res.message}",
                    )
                if shift_res.should_update_goal_line:
                    goal_cal, goal_pts, cal = _apply_small_shift_to_calibration(shift_res, goal_cal, goal_pts, cal)

            try:
                preroll = LIVE_BUFFER.pause_for_recording()
                info = RECORDER.start(parse_camera_source(raw_src), preroll_frames=preroll)
                AUTO_MONITOR.mark_recording_started()
                warn = (
                    f" WARNING: Camera FPS ({info['reported_fps']:.1f}) < {CONFIG.min_recommended_fps:.0f} FPS."
                    if info.get("low_fps_warning")
                    else ""
                )
                shift_note = f" [{shift_res.message}]" if (shift_res and shift_res.status == "SMALL_SHIFT") else ""
                return (
                    f"Recording ({info['width']}x{info['height']} @ {info['reported_fps']:.1f} FPS, "
                    f"pre-roll: {len(preroll)} frames)...{shift_note} "
                    f"Take ONE penalty kick, then click Stop Recording.{warn}{_disk_warning_suffix()}",
                    info.get("camera_settings_summary", ""),
                    goal_cal,
                    goal_pts,
                    cal,
                    STATE_RECORDING,
                    f"**Booth State:** `{STATE_RECORDING}`",
                )
            except Exception as exc:
                LIVE_BUFFER.start(parse_camera_source(raw_src))
                if str(exc).startswith("Camera failed to open"):
                    return (
                        f"{exc}. Check the cable / phone app and the camera source, then try again.",
                        "Camera failed to open.",
                        goal_cal,
                        goal_pts,
                        cal,
                        STATE_WAITING,
                        f"**Booth State:** `{STATE_WAITING}`",
                    )
                return (
                    f"Could not start recording: {exc}",
                    gr.update(),
                    goal_cal,
                    goal_pts,
                    cal,
                    STATE_WAITING,
                    f"**Booth State:** `{STATE_WAITING}`",
                )

        def on_stop_recording(
            raw_src: str,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            goal_pts,
            goal_cal,
            person_seed: Optional[PersonSeed],
            cal: Optional[CalibrationData],
            imgsz: int,
            stride: int,
            shift_ref: Optional[CameraShiftReference],
            op_mode: str,
        ):
            try:
                rec = RECORDER.stop()
                LIVE_BUFFER.start(parse_camera_source(raw_src))
                first_rgb = _extract_first_frame_rgb(str(rec.video_path))
                shown = _render_gridded_frame(first_rgb, seed, points, goal_pts, goal_cal, person_seed)
                fps_warn = (
                    f" WARNING: Measured FPS ({rec.measured_fps:.1f}) is below {CONFIG.min_recommended_fps:.0f} FPS."
                    if rec.low_fps_warning
                    else ""
                )
                msg = (
                    f"Recorded {rec.frame_count} frames in {rec.duration_sec:.2f}s "
                    f"(measured {rec.measured_fps:.1f} FPS, timestamps: {rec.timestamp_source}, "
                    f"dropped: {rec.dropped_frames}, duplicated: {rec.duplicated_frames}). "
                    f"Analysing in background...{fps_warn}{_disk_warning_suffix()}"
                )
                rec_stats = {"measured_fps": rec.measured_fps, "dropped_frames": rec.dropped_frames}

                # Phase 4: Auto-submit analysis to background queue so operator can prep next visitor
                if seed is not None:
                    cfg = AnalyserConfig(pose_imgsz=int(imgsz), frame_stride=int(stride))
                    ANALYSIS_QUEUE.submit(
                        lambda: analyse_penalty_video(
                            video_path=Path(rec.video_path),
                            config=cfg,
                            ball_seed=seed,
                            calibration=cal,
                            timestamps_path=Path(rec.timestamps_path),
                            goal_calibration=goal_cal,
                            person_seed=person_seed,
                            shift_reference=shift_ref,
                            measured_fps=rec.measured_fps,
                            dropped_frames=rec.dropped_frames,
                            prewarmed_pose_analyser=PREWARMED_POSE,
                        )
                    )
                    next_state = STATE_ANALYSING
                else:
                    next_state = STATE_WAITING

                return (
                    str(rec.video_path),
                    str(rec.timestamps_path),
                    first_rgb,
                    shown,
                    points,
                    msg,
                    format_camera_settings_summary(rec.camera_settings),
                    rec_stats,
                    next_state,
                    f"**Booth State:** `{next_state}`",
                )
            except Exception as exc:
                LIVE_BUFFER.start(parse_camera_source(raw_src))
                return (
                    None,
                    None,
                    None,
                    None,
                    points,
                    f"Stop recording failed: {exc}",
                    gr.update(),
                    {"measured_fps": None, "dropped_frames": 0},
                    STATE_ERROR,
                    f"**Booth State:** `{STATE_ERROR}`",
                )

        def on_cal_image_click(
            evt: gr.SelectData,
            base_img,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            person_seed: Optional[PersonSeed],
            mode: str,
            goal_posts: Optional[Dict[str, List[Tuple[float, float]]]],
            goal_cal: Optional[GoalCalibrationData],
            post1_len_m: Optional[float],
            post2_len_m: Optional[float],
            session_active: bool,
        ):
            posts_copy = {
                "post1": list((goal_posts or {}).get("post1") or []),
                "post2": list((goal_posts or {}).get("post2") or []),
            }
            if base_img is None:
                live_bgr = LIVE_BUFFER.get_latest_bgr()
                if live_bgr is not None:
                    base_img = cv2.cvtColor(live_bgr, cv2.COLOR_BGR2RGB)
            if base_img is None:
                return (
                    gr.update(),
                    points,
                    seed,
                    person_seed,
                    "Grab a camera frame first (Connect / Test Camera).",
                    gr.update(),
                    posts_copy,
                    goal_cal,
                    gr.update(),
                    gr.update(),
                )

            if mode in ("Select person", "Select person (optional override)"):
                fh, fw = base_img.shape[:2]
                click_x = max(0.0, min(float(fw - 1), float(evt.index[0])))
                click_y = max(0.0, min(float(fh - 1), float(evt.index[1])))
                new_person = PersonSeed(point_xy=(click_x, click_y), frame_size=(fw, fh))
                shown = _render_gridded_frame(base_img, seed, points, posts_copy, goal_cal, new_person)
                next_mode = "Select ball" if seed is None else gr.update()
                return (
                    shown,
                    points,
                    seed,
                    new_person,
                    f"Person override selected at ({click_x:.0f}, {click_y:.0f}).",
                    gr.update(),
                    posts_copy,
                    goal_cal,
                    gr.update(),
                    next_mode,
                )

            if mode == "Select ball":
                bgr = cv2.cvtColor(base_img, cv2.COLOR_RGB2BGR)
                new_seed, msg = create_ball_seed(
                    bgr,
                    (float(evt.index[0]), float(evt.index[1])),
                )
                if new_seed is None:
                    return gr.update(), points, seed, person_seed, msg, gr.update(), posts_copy, goal_cal, gr.update(), gr.update()
                cone_warn = check_goalpost_ball_colour_overlap(bgr, new_seed, posts_copy)
                if cone_warn:
                    msg = f"{msg} | {cone_warn}"
                shown = _render_gridded_frame(base_img, new_seed, points, posts_copy, goal_cal, person_seed)
                return shown, points, new_seed, person_seed, msg, gr.update(), posts_copy, goal_cal, gr.update(), gr.update()

            if session_active:
                return (
                    gr.update(),
                    points,
                    seed,
                    person_seed,
                    "Session calibration is locked while a session is active. Use 'Select person' or 'Select ball', or click End Session.",
                    gr.update(),
                    posts_copy,
                    goal_cal,
                    gr.update(),
                    gr.update(),
                )

            if mode in ("Goalpost 1", "Goalpost 2"):
                fh, fw = base_img.shape[:2]
                click_x = max(0.0, min(float(fw - 1), float(evt.index[0])))
                click_y = max(0.0, min(float(fh - 1), float(evt.index[1])))
                post_key = "post1" if mode == "Goalpost 1" else "post2"

                if len(posts_copy[post_key]) >= 2:
                    posts_copy[post_key] = []
                posts_copy[post_key].append((click_x / float(fw), click_y / float(fh)))

                new_goal_cal, goal_msg = _evaluate_goal_posts(posts_copy, base_img, post1_len_m, post2_len_m)
                shown = _render_gridded_frame(base_img, seed, points, posts_copy, new_goal_cal, person_seed)

                next_mode = (
                    "Goalpost 2"
                    if (post_key == "post1" and len(posts_copy["post1"]) == 2 and len(posts_copy["post2"]) == 0)
                    else gr.update()
                )
                return (
                    shown,
                    points,
                    seed,
                    person_seed,
                    f"{mode} point {len(posts_copy[post_key])}/2 set at ({click_x:.0f}, {click_y:.0f}).",
                    gr.update(),
                    posts_copy,
                    new_goal_cal,
                    goal_msg,
                    next_mode,
                )

            updated = list(points)
            if len(updated) >= 2:
                updated = []
            updated.append((float(evt.index[0]), float(evt.index[1])))
            annotated = _render_gridded_frame(base_img, seed, updated, posts_copy, goal_cal, person_seed)
            if len(updated) == 1:
                status = f"Point 1 set at ({updated[0][0]:.0f}, {updated[0][1]:.0f}). Click Point 2."
            else:
                dx = updated[1][0] - updated[0][0]
                dy = updated[1][1] - updated[0][1]
                dist_px = (dx * dx + dy * dy) ** 0.5
                status = f"Two points selected ({dist_px:.1f} px). Enter Known Length & Post 1/2 Lengths, then Start Session."
            return annotated, updated, seed, person_seed, gr.update(), status, posts_copy, goal_cal, gr.update(), gr.update()

        def on_start_session(
            base_img,
            points: List[Tuple[float, float]],
            ref_label: str,
            known_m: Optional[float],
            post1_len_m: Optional[float],
            post2_len_m: Optional[float],
            goal_posts: Optional[Dict[str, List[Tuple[float, float]]]],
            seed: Optional[BallSeed],
            person_seed: Optional[PersonSeed],
        ):
            if base_img is not None:
                fh, fw = base_img.shape[:2]
            else:
                fw, fh = CONFIG.record_width, CONFIG.record_height

            ok, msg, cal, goal_cal = validate_and_build_session_calibration(
                reference_label=ref_label,
                cal_points=points,
                known_length_m=known_m,
                post1_length_m=post1_len_m,
                post2_length_m=post2_len_m,
                goal_posts=goal_posts,
                frame_width=fw,
                frame_height=fh,
            )
            if not ok:
                return (
                    False,
                    None,
                    gr.update(),
                    gr.update(),
                    msg,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    None,
                )

            # Phase 1: Build static-background shift reference from calibration frame
            shift_ref = None
            if base_img is not None:
                shift_ref = build_shift_reference(
                    base_img,
                    CONFIG,
                    ball_xy=seed.point_xy if seed is not None else None,
                    person_xy=person_seed.point_xy if person_seed is not None else None,
                    goal_posts_norm=goal_posts,
                    is_rgb=True,
                )

            # Phase 5: Save session calibration to disk + run sanity checks
            save_session_calibration(
                CONFIG.session_calibration_file,
                reference_label=ref_label,
                cal_points=points,
                known_length_m=float(known_m),
                post1_length_m=float(post1_len_m),
                post2_length_m=float(post2_len_m),
                goal_posts=goal_posts or _empty_goalposts(),
                frame_width=fw,
                frame_height=fh,
            )
            sanity_warnings = check_calibration_sanity(
                cal,
                goal_cal,
                fw,
                fh,
                config=CONFIG,
                ball_radius_px=seed.radius_px if seed is not None else None,
            )
            sanity_suffix = (" | SANITY WARNING: " + " ".join(sanity_warnings)) if sanity_warnings else ""

            shown = _render_gridded_frame(base_img, seed, points, goal_posts, goal_cal, person_seed)
            cal_msg = (
                f"Locked: {cal.reference_label} ({cal.known_length_m:.3f} m / {cal.reference_length_px:.1f} px "
                f"= {cal.pixel_to_metre_ratio:.5f} m/px)"
            )
            goal_msg = (
                f"Post 1: {float(post1_len_m):.2f} m · Post 2: {float(post2_len_m):.2f} m (locked for session)"
            )
            session_msg = (
                f"Session active · Ref: {cal.reference_label} ({cal.known_length_m:.2f} m) · "
                f"Post 1: {float(post1_len_m):.2f} m · Post 2: {float(post2_len_m):.2f} m{sanity_suffix}"
            )
            return (
                True,
                cal,
                goal_cal,
                shown,
                session_msg,
                cal_msg,
                goal_msg,
                "Select ball",
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                shift_ref,
            )

        def on_end_session(
            base_img,
            points: List[Tuple[float, float]],
            goal_posts: Optional[Dict[str, List[Tuple[float, float]]]],
            goal_cal: Optional[GoalCalibrationData],
        ):
            shown = _render_gridded_frame(base_img, None, points, goal_posts, goal_cal, None)
            return (
                False,
                None,
                None,
                None,
                None,
                [],
                "Session ended. Adjust session-level calibration if needed, then click Start Session.",
                {},
                shown,
                "Session ended — session-level parameters unlocked for editing.",
                f"Ready for new session setup.{_disk_warning_suffix()}",
                "Calibrate length",
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=True),
            )

        def on_clear_post(
            post_key: str,
            base_img,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            person_seed: Optional[PersonSeed],
            goal_posts: Optional[Dict[str, List[Tuple[float, float]]]],
            post1_len_m: Optional[float],
            post2_len_m: Optional[float],
            session_active: bool,
        ):
            if session_active:
                return gr.update(), goal_posts, gr.update(), "Session is active — Post calibration is locked."
            posts_copy = {
                "post1": list((goal_posts or {}).get("post1") or []),
                "post2": list((goal_posts or {}).get("post2") or []),
            }
            posts_copy[post_key] = []
            new_goal_cal, goal_msg = _evaluate_goal_posts(posts_copy, base_img, post1_len_m, post2_len_m)
            shown = _render_gridded_frame(base_img, seed, points, posts_copy, new_goal_cal, person_seed)
            return shown, posts_copy, new_goal_cal, goal_msg

        def on_clear_goal(
            base_img,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            person_seed: Optional[PersonSeed],
            goal_posts: Optional[Dict[str, List[Tuple[float, float]]]],
            goal_cal: Optional[GoalCalibrationData],
            session_active: bool,
        ):
            if session_active:
                return gr.update(), goal_posts, goal_cal, "Session is active — Post calibration is locked."
            empty = _empty_goalposts()
            shown = _render_gridded_frame(base_img, seed, points, empty, None, person_seed)
            return (
                shown,
                empty,
                None,
                "Goalposts cleared. Select 'Goalpost 1' and click its bottom & top, then 'Goalpost 2'.",
            )

        def on_post_lengths_change(
            post1_len_m: Optional[float],
            post2_len_m: Optional[float],
            base_img,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            person_seed: Optional[PersonSeed],
            goal_posts: Optional[Dict[str, List[Tuple[float, float]]]],
        ):
            new_goal_cal, goal_msg = _evaluate_goal_posts(goal_posts, base_img, post1_len_m, post2_len_m)
            shown = _render_gridded_frame(base_img, seed, points, goal_posts, new_goal_cal, person_seed)
            return shown, new_goal_cal, goal_msg

        def on_apply_calibration(points, known_m, ref_label, session_active: bool):
            if session_active:
                return gr.update(), "Session is active — Reference object calibration is locked."
            if len(points) != 2:
                return None, "Select exactly two points on the gridded camera frame first."
            cal = build_calibration_from_points(points[0], points[1], known_m, ref_label or "")
            if cal is None:
                return None, "Invalid calibration: enter a positive length in metres (> 0) and two distinct points."
            return (
                cal,
                f"Operator calibrated: {cal.known_length_m:.3f} m / {cal.reference_length_px:.1f} px "
                f"= {cal.pixel_to_metre_ratio:.5f} m/px. {PERSPECTIVE_LIMITATION_NOTE}",
            )

        def on_clear_calibration(
            base_img,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            person_seed: Optional[PersonSeed],
            goal_pts,
            goal_cal,
            existing_cal,
            session_active: bool,
        ):
            if session_active:
                return gr.update(), points, existing_cal, "Session is active — Reference object calibration is locked."
            shown = _render_gridded_frame(base_img, seed, [], goal_pts, goal_cal, person_seed)
            return (
                shown,
                [],
                None,
                f"Operator calibration cleared — will fall back to ball diameter ({CONFIG.ball_diameter_m:.2f} m: {BALL_SIZE_FALLBACK_LABEL}).",
            )

        def on_analyse(
            video_path,
            ts_path,
            cal: Optional[CalibrationData],
            imgsz: int,
            stride: int,
            seed: Optional[BallSeed],
            goal_cal: Optional[GoalCalibrationData],
            person_seed: Optional[PersonSeed],
            shift_ref: Optional[CameraShiftReference],
            rec_stats: Optional[dict],
            progress=gr.Progress(),
        ):
            if not video_path:
                return [], "No recorded penalty video available.", {}, "Please record a kick first.", gr.update(visible=False), STATE_WAITING, f"**Booth State:** `{STATE_WAITING}`"
            if seed is None:
                return [], "No ball selected.", {}, "Click the ball centre on the gridded camera frame first, then analyse.", gr.update(visible=False), STATE_WAITING, f"**Booth State:** `{STATE_WAITING}`"

            cfg = AnalyserConfig(
                pose_imgsz=int(imgsz),
                frame_stride=int(stride),
            )
            stats = rec_stats or {}
            try:
                report = analyse_penalty_video(
                    video_path=Path(video_path),
                    config=cfg,
                    ball_seed=seed,
                    calibration=cal,
                    timestamps_path=Path(ts_path) if ts_path else None,
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                    goal_calibration=goal_cal,
                    person_seed=person_seed,
                    shift_reference=shift_ref,
                    measured_fps=stats.get("measured_fps"),
                    dropped_frames=int(stats.get("dropped_frames") or 0),
                    prewarmed_pose_analyser=PREWARMED_POSE,
                )
            except Exception as exc:
                return [], f"Analysis failed: {exc}", {}, f"Analysis failed: {exc}", gr.update(visible=False), STATE_ERROR, f"**Booth State:** `{STATE_ERROR}`"

            gallery_items, md, data, status_msg, show_retake = _format_report_outputs(report)
            return (
                gallery_items,
                md,
                data,
                status_msg,
                gr.update(visible=show_retake),
                STATE_RESULT,
                f"**Booth State:** `{STATE_RESULT}`",
            )

        def on_next_person(
            base_img,
            points: List[Tuple[float, float]],
            goal_posts: Optional[Dict[str, List[Tuple[float, float]]]],
            goal_cal: Optional[GoalCalibrationData],
            seed: Optional[BallSeed],
        ):
            """Reset individual attempt results while keeping session-level calibration (and ball seed if unchanged)."""
            AUTO_MONITOR.reset_start_state()
            AUTO_MONITOR.reset_stop_state()
            if LIVE_POSE_WORKER is not None:
                LIVE_POSE_WORKER.clear_latest_pose()
            live_bgr = LIVE_BUFFER.get_latest_bgr()
            if live_bgr is not None:
                base_img, shown, _ = _render_live_frame_with_overlays(
                    live_bgr, seed, points, goal_posts, goal_cal, None, submit_pose=False
                )
            else:
                shown = _render_gridded_frame(base_img, seed, points, goal_posts, goal_cal, None)
            return (
                None,
                None,
                None,
                [],
                "Ready for next visitor. Session calibration retained.",
                {},
                shown,
                "Select ball",
                f"Next visitor ready. Confirm ball spot or step up to kick.{_disk_warning_suffix()}",
                gr.update(visible=False),
                STATE_WAITING,
                f"**Booth State:** `{STATE_WAITING}`",
            )

        def on_arm_visitor(
            session_active: bool,
            seed: Optional[BallSeed],
            shift_ref: Optional[CameraShiftReference],
            goal_cal: Optional[GoalCalibrationData],
            goal_pts,
            cal: Optional[CalibrationData],
        ):
            if not session_active or seed is None:
                return (
                    STATE_WAITING,
                    f"**Booth State:** `{STATE_WAITING}`",
                    "Start session and select the ball before arming.",
                    goal_cal,
                    goal_pts,
                    cal,
                )
            live_bgr = LIVE_BUFFER.get_latest_bgr()
            if shift_ref is not None and live_bgr is not None:
                shift_res = estimate_camera_shift(shift_ref, live_bgr, CONFIG, is_rgb=False, frozen=False)
                if shift_res.arming_blocked:
                    return (
                        STATE_WAITING,
                        f"**Booth State:** `{STATE_WAITING}` — {shift_res.message}",
                        shift_res.message,
                        goal_cal,
                        goal_pts,
                        cal,
                    )
                if shift_res.should_update_goal_line:
                    goal_cal, goal_pts, cal = _apply_small_shift_to_calibration(shift_res, goal_cal, goal_pts, cal)
            AUTO_MONITOR.reset_start_state()
            return (
                STATE_ARMED,
                f"**Booth State:** `{STATE_ARMED}`",
                "Visitor armed! Waiting for kick...",
                goal_cal,
                goal_pts,
                cal,
            )

        def on_discard_attempt(raw_src: str):
            if RECORDER.is_recording:
                try:
                    RECORDER.stop()
                except Exception:
                    pass
                LIVE_BUFFER.start(parse_camera_source(raw_src))
            AUTO_MONITOR.reset_start_state()
            AUTO_MONITOR.reset_stop_state()
            return (
                STATE_WAITING,
                f"**Booth State:** `{STATE_WAITING}`",
                "Attempt discarded (clip kept on disk). Ready for next kick.",
                gr.update(visible=False),
            )

        def on_confirm_retake():
            AUTO_MONITOR.reset_start_state()
            AUTO_MONITOR.reset_stop_state()
            return (
                [],
                "Retake ready — step up and take the kick again.",
                {},
                gr.update(visible=False),
                STATE_ARMED,
                f"**Booth State:** `{STATE_ARMED}`",
                "Retake confirmed. Waiting for kick...",
            )

        def on_error_reset(raw_src: str):
            try:
                if RECORDER.is_recording:
                    RECORDER.stop()
            except Exception:
                pass
            LIVE_BUFFER.start(parse_camera_source(raw_src))
            AUTO_MONITOR.reset_start_state()
            AUTO_MONITOR.reset_stop_state()
            if LIVE_POSE_WORKER is not None:
                LIVE_POSE_WORKER.clear_latest_pose()
            return (
                STATE_WAITING,
                f"**Booth State:** `{STATE_WAITING}`",
                gr.update(visible=False),
                "Recovered from error — session calibration and visitor log retained.",
            )

        def on_reset_booth(
            raw_src: str,
            base_img,
            points: List[Tuple[float, float]],
            goal_posts: Optional[Dict[str, List[Tuple[float, float]]]],
            goal_cal: Optional[GoalCalibrationData],
            seed: Optional[BallSeed],
            person_seed: Optional[PersonSeed],
        ):
            """Reset active recording / transient attempt state back to WAITING while keeping session calibration."""
            try:
                if RECORDER.is_recording:
                    RECORDER.stop()
            except Exception:
                pass
            cleaned = str(raw_src or "").strip()
            if cleaned:
                LIVE_BUFFER.start(parse_camera_source(cleaned))
            AUTO_MONITOR.reset_start_state()
            AUTO_MONITOR.reset_stop_state()
            if LIVE_POSE_WORKER is not None:
                LIVE_POSE_WORKER.clear_latest_pose()
            live_bgr = LIVE_BUFFER.get_latest_bgr()
            if live_bgr is not None:
                base_out, shown, _ = _render_live_frame_with_overlays(
                    live_bgr, seed, points, goal_posts, goal_cal, person_seed, submit_pose=False
                )
            else:
                base_out = base_img
                shown = _render_gridded_frame(base_img, seed, points, goal_posts, goal_cal, person_seed)
            return (
                None,
                None,
                {"measured_fps": None, "dropped_frames": 0},
                [],
                "No kick analysed yet.",
                {},
                base_out if base_out is not None else gr.update(),
                shown if shown is not None else gr.update(),
                "Booth reset — ready for kick.",
                gr.update(visible=False),
                gr.update(visible=False),
                STATE_WAITING,
                f"**Booth State:** `{STATE_WAITING}`",
            )

        def on_page_load(raw_src: str):
            """Start non-blocking live camera stream on page open so live feed & pose appear right away."""
            cleaned = str(raw_src or "").strip()
            if cleaned and not RECORDER.is_recording and not LIVE_BUFFER.is_alive:
                LIVE_BUFFER.start(parse_camera_source(cleaned))
            return f"**Pose Model:** {POSE_STATUS_MESSAGE}"

        def on_tick(
            raw_src: str,
            op_mode: str,
            booth_state: str,
            session_active: bool,
            seed: Optional[BallSeed],
            person_seed: Optional[PersonSeed],
            shift_ref: Optional[CameraShiftReference],
            goal_cal: Optional[GoalCalibrationData],
            goal_pts,
            cal: Optional[CalibrationData],
            points: List[Tuple[float, float]],
            imgsz: int,
            stride: int,
            last_shift: Optional[ShiftCheckResult],
            rec_video,
            rec_ts,
            rec_stats,
            live_preview_enabled: bool,
        ):
            try:
                live_bgr = LIVE_BUFFER.get_latest_bgr()
                rec_preview_bgr = None
                if booth_state == STATE_RECORDING and RECORDER.is_recording:
                    rec_rgb = RECORDER.get_latest_preview_rgb()
                    if rec_rgb is not None:
                        rec_preview_bgr = cv2.cvtColor(rec_rgb, cv2.COLOR_RGB2BGR)

                active_bgr = rec_preview_bgr if rec_preview_bgr is not None else live_bgr
                shift_res = last_shift

                # Phase 5: Re-run camera-shift check automatically after a camera reconnect
                if LIVE_BUFFER.consume_reconnected_flag() and shift_ref is not None and live_bgr is not None:
                    shift_res = estimate_camera_shift(shift_ref, live_bgr, CONFIG, is_rgb=False, frozen=(booth_state == STATE_RECORDING))
                    if shift_res.should_update_goal_line:
                        goal_cal, goal_pts, cal = _apply_small_shift_to_calibration(shift_res, goal_cal, goal_pts, cal)

                # Phase 1: Idle shift check when not recording
                if booth_state in (STATE_WAITING, STATE_ARMED) and shift_ref is not None and live_bgr is not None:
                    shift_res = estimate_camera_shift(shift_ref, live_bgr, CONFIG, is_rgb=False, frozen=False)
                    if shift_res.should_update_goal_line:
                        goal_cal, goal_pts, cal = _apply_small_shift_to_calibration(shift_res, goal_cal, goal_pts, cal)

                ball_on_spot = False
                kicker_detected = False
                status_update = gr.update()
                gallery_up = gr.update()
                md_up = gr.update()
                json_up = gr.update()
                retake_up = gr.update()
                base_up = gr.update()
                img_up = gr.update()
                cam_err_up = gr.update()

                if RECORDER.is_recording:
                    cam_err_up = gr.update(value="", visible=False)
                elif LIVE_BUFFER.is_alive:
                    cam_err_up = gr.update(value="", visible=False)
                elif LIVE_BUFFER.last_error:
                    cam_err_up = gr.update(
                        value=(
                            f"**Camera Error:** `{LIVE_BUFFER.last_error}` for source `{raw_src}`. "
                            "Check the camera index (0/1/2), USB cable, or phone stream URL and click Connect / Test Camera."
                        ),
                        visible=True,
                    )

                # Decoupled live YOLOv8n-pose + live feed rendering (only during active/idle live states to save i3 CPU)
                live_pose_detected = False
                if active_bgr is not None and booth_state in (STATE_WAITING, STATE_ARMED, STATE_RECORDING):
                    raw_rgb, annotated_live, live_pose_detected = _render_live_frame_with_overlays(
                        active_bgr,
                        seed,
                        points,
                        goal_pts,
                        goal_cal,
                        person_seed,
                        submit_pose=True,
                    )
                    if live_preview_enabled and booth_state in (STATE_WAITING, STATE_ARMED, STATE_RECORDING):
                        img_up = annotated_live
                        if booth_state != STATE_RECORDING and raw_rgb is not None:
                            base_up = raw_rgb

                # Check background analysis completion
                rep, err = ANALYSIS_QUEUE.pop_result()
                if rep is not None:
                    gallery_up, md_up, json_up, status_update, show_retake = _format_report_outputs(rep)
                    retake_up = gr.update(visible=show_retake)
                    booth_state = STATE_RESULT
                elif err is not None:
                    status_update = f"Background analysis failed: {err}"
                    booth_state = STATE_ERROR

                # Phase 4: AUTO / SEMI-AUTO start & stop
                if session_active and seed is not None and live_bgr is not None and booth_state in (STATE_WAITING, STATE_ARMED):
                    is_armed = (op_mode == MODE_AUTO) or (op_mode == MODE_SEMI_AUTO and booth_state == STATE_ARMED)
                    blocked = shift_res is not None and shift_res.arming_blocked
                    kicker_override = True if live_pose_detected else None
                    dec = AUTO_MONITOR.step_auto_start(
                        live_bgr,
                        seed,
                        armed=(is_armed and not blocked),
                        kicker_override=kicker_override,
                    )
                    ball_on_spot = dec.ball_on_spot
                    kicker_detected = bool(dec.kicker_detected or live_pose_detected)
                    if dec.should_start and not RECORDER.is_recording:
                        preroll = LIVE_BUFFER.pause_for_recording()
                        RECORDER.start(parse_camera_source(raw_src), preroll_frames=preroll)
                        AUTO_MONITOR.mark_recording_started()
                        booth_state = STATE_RECORDING
                        status_update = f"AUTO-RECORDING started (pre-roll: {len(preroll)} frames)..."

                if booth_state == STATE_RECORDING and RECORDER.is_recording and op_mode in (MODE_AUTO, MODE_SEMI_AUTO):
                    goal_x = None
                    if goal_cal is not None and goal_cal.is_valid:
                        pts = goal_cal.get_posts_px()
                        goal_x = 0.5 * (pts["post1_bottom"][0] + pts["post2_bottom"][0])
                    latest_rec_rgb = RECORDER.get_latest_preview_rgb()
                    latest_rec_bgr = cv2.cvtColor(latest_rec_rgb, cv2.COLOR_RGB2BGR) if latest_rec_rgb is not None else None
                    stop_dec = AUTO_MONITOR.step_auto_stop(latest_rec_bgr, seed, goal_x_px=goal_x)
                    if stop_dec.should_stop:
                        rec = RECORDER.stop()
                        LIVE_BUFFER.start(parse_camera_source(raw_src))
                        rec_video = str(rec.video_path)
                        rec_ts = str(rec.timestamps_path)
                        rec_stats = {"measured_fps": rec.measured_fps, "dropped_frames": rec.dropped_frames}
                        first_rgb = _extract_first_frame_rgb(rec_video)
                        base_up = first_rgb
                        img_up = _render_gridded_frame(first_rgb, seed, points, goal_pts, goal_cal, person_seed)
                        cfg = AnalyserConfig(pose_imgsz=int(imgsz), frame_stride=int(stride))
                        ANALYSIS_QUEUE.submit(
                            lambda vp=rec_video, tp=rec_ts, mf=rec.measured_fps, df=rec.dropped_frames: analyse_penalty_video(
                                video_path=Path(vp),
                                config=cfg,
                                ball_seed=seed,
                                calibration=cal,
                                timestamps_path=Path(tp),
                                goal_calibration=goal_cal,
                                person_seed=person_seed,
                                shift_reference=shift_ref,
                                measured_fps=mf,
                                dropped_frames=df,
                                prewarmed_pose_analyser=PREWARMED_POSE,
                            )
                        )
                        booth_state = STATE_ANALYSING
                        status_update = f"Auto-stopped ({stop_dec.reason}). Analysing in background..."

                health_html = format_health_strip_html(
                    camera_alive=LIVE_BUFFER.is_alive or RECORDER.is_recording,
                    reconnecting=LIVE_BUFFER.is_reconnecting,
                    fps=RECORDER.last_reported_fps if RECORDER.is_recording else LIVE_BUFFER.live_fps,
                    shift_result=shift_res,
                    ball_on_spot=ball_on_spot,
                    kicker_detected=bool(kicker_detected or live_pose_detected),
                    operator_mode=op_mode,
                    queue_size=ANALYSIS_QUEUE.queue_size,
                    output_dir=CONFIG.output_dir,
                    min_recommended_fps=CONFIG.min_recommended_fps,
                    min_free_disk_gb=CONFIG.min_free_disk_gb,
                )
                return (
                    health_html,
                    booth_state,
                    f"**Booth State:** `{booth_state}`",
                    gr.update(visible=(booth_state == STATE_ERROR)),
                    shift_res,
                    goal_cal,
                    goal_pts,
                    cal,
                    rec_video,
                    rec_ts,
                    rec_stats,
                    base_up,
                    img_up,
                    gallery_up,
                    md_up,
                    json_up,
                    retake_up,
                    status_update,
                    cam_err_up,
                )
            except Exception as exc:
                return (
                    gr.update(),
                    STATE_ERROR,
                    f"**Booth State:** `{STATE_ERROR}` — {exc}",
                    gr.update(visible=True),
                    last_shift,
                    goal_cal,
                    goal_pts,
                    cal,
                    rec_video,
                    rec_ts,
                    rec_stats,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    f"Unexpected error: {exc}",
                    gr.update(),
                )

        scan_cam_btn.click(on_scan_cameras, outputs=[operator_status])
        test_cam_btn.click(
            on_test_camera,
            inputs=[
                camera_source_input,
                cal_points_state,
                ball_seed_state,
                goal_posts_state,
                goal_calibration_state,
                person_seed_state,
            ],
            outputs=[
                cal_base_image_state,
                cal_image,
                cal_points_state,
                operator_status,
                camera_settings_box,
                camera_error_md,
            ],
        )
        camera_source_input.submit(
            on_test_camera,
            inputs=[
                camera_source_input,
                cal_points_state,
                ball_seed_state,
                goal_posts_state,
                goal_calibration_state,
                person_seed_state,
            ],
            outputs=[
                cal_base_image_state,
                cal_image,
                cal_points_state,
                operator_status,
                camera_settings_box,
                camera_error_md,
            ],
        )
        start_rec_btn.click(
            on_start_recording,
            inputs=[
                camera_source_input,
                ball_seed_state,
                person_seed_state,
                session_active_state,
                shift_reference_state,
                goal_calibration_state,
                goal_posts_state,
                calibration_state,
            ],
            outputs=[
                operator_status,
                camera_settings_box,
                goal_calibration_state,
                goal_posts_state,
                calibration_state,
                booth_state_val,
                booth_state_md,
            ],
        )
        stop_rec_btn.click(
            on_stop_recording,
            inputs=[
                camera_source_input,
                cal_points_state,
                ball_seed_state,
                goal_posts_state,
                goal_calibration_state,
                person_seed_state,
                calibration_state,
                imgsz_dropdown,
                stride_slider,
                shift_reference_state,
                operator_mode_radio,
            ],
            outputs=[
                recorded_video_state,
                timestamps_path_state,
                cal_base_image_state,
                cal_image,
                cal_points_state,
                operator_status,
                camera_settings_box,
                last_rec_stats_state,
                booth_state_val,
                booth_state_md,
            ],
        )
        arm_btn.click(
            on_arm_visitor,
            inputs=[
                session_active_state,
                ball_seed_state,
                shift_reference_state,
                goal_calibration_state,
                goal_posts_state,
                calibration_state,
            ],
            outputs=[
                booth_state_val,
                booth_state_md,
                operator_status,
                goal_calibration_state,
                goal_posts_state,
                calibration_state,
            ],
        )
        discard_btn.click(
            on_discard_attempt,
            inputs=[camera_source_input],
            outputs=[booth_state_val, booth_state_md, operator_status, retake_btn],
        )
        retake_btn.click(
            on_confirm_retake,
            outputs=[
                snapshots_gallery,
                scorecard_md,
                raw_json_out,
                retake_btn,
                booth_state_val,
                booth_state_md,
                operator_status,
            ],
        )
        reset_error_btn.click(
            on_error_reset,
            inputs=[camera_source_input],
            outputs=[booth_state_val, booth_state_md, reset_error_btn, operator_status],
        )
        cal_image.select(
            on_cal_image_click,
            inputs=[
                cal_base_image_state,
                cal_points_state,
                ball_seed_state,
                person_seed_state,
                click_mode,
                goal_posts_state,
                goal_calibration_state,
                post1_len_input,
                post2_len_input,
                session_active_state,
            ],
            outputs=[
                cal_image,
                cal_points_state,
                ball_seed_state,
                person_seed_state,
                operator_status,
                cal_status,
                goal_posts_state,
                goal_calibration_state,
                goal_cal_status,
                click_mode,
            ],
        )
        start_session_btn.click(
            on_start_session,
            inputs=[
                cal_base_image_state,
                cal_points_state,
                ref_label_input,
                known_len_input,
                post1_len_input,
                post2_len_input,
                goal_posts_state,
                ball_seed_state,
                person_seed_state,
            ],
            outputs=[
                session_active_state,
                calibration_state,
                goal_calibration_state,
                cal_image,
                session_status,
                cal_status,
                goal_cal_status,
                click_mode,
                ref_label_input,
                known_len_input,
                post1_len_input,
                post2_len_input,
                clear_post1_btn,
                clear_post2_btn,
                clear_goal_btn,
                apply_cal_btn,
                clear_cal_btn,
                shift_reference_state,
            ],
        )
        end_session_btn.click(
            on_end_session,
            inputs=[
                cal_base_image_state,
                cal_points_state,
                goal_posts_state,
                goal_calibration_state,
            ],
            outputs=[
                session_active_state,
                person_seed_state,
                ball_seed_state,
                recorded_video_state,
                timestamps_path_state,
                snapshots_gallery,
                scorecard_md,
                raw_json_out,
                cal_image,
                session_status,
                operator_status,
                click_mode,
                ref_label_input,
                known_len_input,
                post1_len_input,
                post2_len_input,
                clear_post1_btn,
                clear_post2_btn,
                clear_goal_btn,
                apply_cal_btn,
                clear_cal_btn,
                shift_reference_state,
            ],
        )
        clear_post1_btn.click(
            lambda base, pts, seed, pseed, gposts, p1_m, p2_m, s_act: on_clear_post(
                "post1", base, pts, seed, pseed, gposts, p1_m, p2_m, s_act
            ),
            inputs=[
                cal_base_image_state,
                cal_points_state,
                ball_seed_state,
                person_seed_state,
                goal_posts_state,
                post1_len_input,
                post2_len_input,
                session_active_state,
            ],
            outputs=[cal_image, goal_posts_state, goal_calibration_state, goal_cal_status],
        )
        clear_post2_btn.click(
            lambda base, pts, seed, pseed, gposts, p1_m, p2_m, s_act: on_clear_post(
                "post2", base, pts, seed, pseed, gposts, p1_m, p2_m, s_act
            ),
            inputs=[
                cal_base_image_state,
                cal_points_state,
                ball_seed_state,
                person_seed_state,
                goal_posts_state,
                post1_len_input,
                post2_len_input,
                session_active_state,
            ],
            outputs=[cal_image, goal_posts_state, goal_calibration_state, goal_cal_status],
        )
        clear_goal_btn.click(
            on_clear_goal,
            inputs=[
                cal_base_image_state,
                cal_points_state,
                ball_seed_state,
                person_seed_state,
                goal_posts_state,
                goal_calibration_state,
                session_active_state,
            ],
            outputs=[cal_image, goal_posts_state, goal_calibration_state, goal_cal_status],
        )
        post1_len_input.change(
            on_post_lengths_change,
            inputs=[
                post1_len_input,
                post2_len_input,
                cal_base_image_state,
                cal_points_state,
                ball_seed_state,
                person_seed_state,
                goal_posts_state,
            ],
            outputs=[cal_image, goal_calibration_state, goal_cal_status],
        )
        post2_len_input.change(
            on_post_lengths_change,
            inputs=[
                post1_len_input,
                post2_len_input,
                cal_base_image_state,
                cal_points_state,
                ball_seed_state,
                person_seed_state,
                goal_posts_state,
            ],
            outputs=[cal_image, goal_calibration_state, goal_cal_status],
        )
        apply_cal_btn.click(
            on_apply_calibration,
            inputs=[cal_points_state, known_len_input, ref_label_input, session_active_state],
            outputs=[calibration_state, cal_status],
        )
        clear_cal_btn.click(
            on_clear_calibration,
            inputs=[
                cal_base_image_state,
                cal_points_state,
                ball_seed_state,
                person_seed_state,
                goal_posts_state,
                goal_calibration_state,
                calibration_state,
                session_active_state,
            ],
            outputs=[cal_image, cal_points_state, calibration_state, cal_status],
        )
        analyse_btn.click(
            on_analyse,
            inputs=[
                recorded_video_state,
                timestamps_path_state,
                calibration_state,
                imgsz_dropdown,
                stride_slider,
                ball_seed_state,
                goal_calibration_state,
                person_seed_state,
                shift_reference_state,
                last_rec_stats_state,
            ],
            outputs=[
                snapshots_gallery,
                scorecard_md,
                raw_json_out,
                operator_status,
                retake_btn,
                booth_state_val,
                booth_state_md,
            ],
        )
        reset_booth_btn.click(
            on_reset_booth,
            inputs=[
                camera_source_input,
                cal_base_image_state,
                cal_points_state,
                goal_posts_state,
                goal_calibration_state,
                ball_seed_state,
                person_seed_state,
            ],
            outputs=[
                recorded_video_state,
                timestamps_path_state,
                last_rec_stats_state,
                snapshots_gallery,
                scorecard_md,
                raw_json_out,
                cal_base_image_state,
                cal_image,
                operator_status,
                retake_btn,
                reset_error_btn,
                booth_state_val,
                booth_state_md,
            ],
        )
        reset_btn.click(
            on_next_person,
            inputs=[
                cal_base_image_state,
                cal_points_state,
                goal_posts_state,
                goal_calibration_state,
                ball_seed_state,
            ],
            outputs=[
                person_seed_state,
                recorded_video_state,
                timestamps_path_state,
                snapshots_gallery,
                scorecard_md,
                raw_json_out,
                cal_image,
                click_mode,
                operator_status,
                retake_btn,
                booth_state_val,
                booth_state_md,
            ],
        )

        demo.load(
            on_page_load,
            inputs=[camera_source_input],
            outputs=[pose_status_md],
        )

        poll_timer = gr.Timer(0.25)
        poll_timer.tick(
            on_tick,
            inputs=[
                camera_source_input,
                operator_mode_radio,
                booth_state_val,
                session_active_state,
                ball_seed_state,
                person_seed_state,
                shift_reference_state,
                goal_calibration_state,
                goal_posts_state,
                calibration_state,
                cal_points_state,
                imgsz_dropdown,
                stride_slider,
                last_shift_state,
                recorded_video_state,
                timestamps_path_state,
                last_rec_stats_state,
                live_preview_chk,
            ],
            outputs=[
                health_strip_html,
                booth_state_val,
                booth_state_md,
                reset_error_btn,
                last_shift_state,
                goal_calibration_state,
                goal_posts_state,
                calibration_state,
                recorded_video_state,
                timestamps_path_state,
                last_rec_stats_state,
                cal_base_image_state,
                cal_image,
                snapshots_gallery,
                scorecard_md,
                raw_json_out,
                retake_btn,
                operator_status,
                camera_error_md,
            ],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Football Penalty Kick Analyser (Gradio Live Booth)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start the local server without auto-opening a browser tab.",
    )
    cli_args = parser.parse_args()

    startup_report = run_preflight_checks(CONFIG, check_camera=True)
    print_preflight_report(startup_report)
    if CONFIG.prewarm_pose_on_startup:
        print(initialize_pose_once())
    app = build_gradio_app(preflight_md=format_preflight_markdown(startup_report))
    try:
        app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=(not cli_args.no_browser))
    finally:
        LIVE_BUFFER.stop()
        if LIVE_POSE_WORKER is not None:
            LIVE_POSE_WORKER.stop()
