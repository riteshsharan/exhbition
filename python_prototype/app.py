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

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np

from ball_tracker import BallSeed, create_ball_seed
from calibration import (
    BALL_SIZE_FALLBACK_LABEL,
    CalibrationData,
    PERSPECTIVE_LIMITATION_NOTE,
    build_calibration_from_points,
)
from camera_capture import (
    OperatorVideoRecorder,
    format_camera_settings_summary,
    get_free_disk_space_gb,
    list_working_cameras,
    parse_camera_source,
    test_camera_source,
)
from config import AnalyserConfig
from goal_detector import GoalCalibrationData, build_goal_calibration_from_points
from pose_analyser import IMPACT_FOOT_ANGLE_NOTE
from preflight import format_preflight_markdown, print_preflight_report, run_preflight_checks
from video_processor import analyse_penalty_video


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


GOAL_HANDLE_CHOICES = [
    "Auto (next / nearest point)",
    "Post 1 — Boundary 1",
    "Post 1 — Boundary 2",
    "Post 2 — Boundary 1",
    "Post 2 — Boundary 2",
]
GOAL_HANDLE_KEYS = ["p1_a", "p1_b", "p2_a", "p2_b"]
GOAL_HANDLE_LABELS = {
    "p1_a": "Post 1 — Boundary 1",
    "p1_b": "Post 1 — Boundary 2",
    "p2_a": "Post 2 — Boundary 1",
    "p2_b": "Post 2 — Boundary 2",
}


def _draw_goal_overlay(
    image_rgb: Optional[np.ndarray],
    goal_points_norm: Optional[Dict[str, Tuple[float, float]]],
    goal_cal: Optional[GoalCalibrationData] = None,
) -> Optional[np.ndarray]:
    """Draw operator-selected goalpost boundaries & perspective quad on the preview frame."""
    if image_rgb is None or not goal_points_norm:
        return image_rgb
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]

    def _to_px(norm_pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(norm_pt[0] * w)), int(round(norm_pt[1] * h)))

    # Draw calibrated perspective quad first if valid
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
        # Crossbar (top) and posts in bright cyan-blue (RGB), ground goal-line in amber-gold (RGB)
        cv2.line(canvas, tuple(pts_poly[0]), tuple(pts_poly[1]), (14, 165, 233), 2, cv2.LINE_AA)
        cv2.line(canvas, tuple(pts_poly[3]), tuple(pts_poly[2]), (14, 165, 233), 2, cv2.LINE_AA)
        cv2.line(canvas, tuple(pts_poly[1]), tuple(pts_poly[2]), (14, 165, 233), 2, cv2.LINE_AA)
        cv2.line(canvas, tuple(pts_poly[0]), tuple(pts_poly[3]), (245, 158, 11), 2, cv2.LINE_AA)
    else:
        # Draw partial posts while operator is still clicking
        if "p1_a" in goal_points_norm and "p1_b" in goal_points_norm:
            cv2.line(canvas, _to_px(goal_points_norm["p1_a"]), _to_px(goal_points_norm["p1_b"]), (14, 165, 233), 2, cv2.LINE_AA)
        if "p2_a" in goal_points_norm and "p2_b" in goal_points_norm:
            cv2.line(canvas, _to_px(goal_points_norm["p2_a"]), _to_px(goal_points_norm["p2_b"]), (14, 165, 233), 2, cv2.LINE_AA)

    short_tags = {"p1_a": "P1-A", "p1_b": "P1-B", "p2_a": "P2-A", "p2_b": "P2-B"}
    for key in GOAL_HANDLE_KEYS:
        if key not in goal_points_norm:
            continue
        pt = _to_px(goal_points_norm[key])
        cv2.circle(canvas, pt, 6, (14, 165, 233), -1)
        cv2.circle(canvas, pt, 8, (255, 255, 255), 1)
        cv2.putText(
            canvas,
            short_tags[key],
            (pt[0] + 9, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            short_tags[key],
            (pt[0] + 9, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (14, 165, 233),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _evaluate_goal_points(
    goal_points_norm: Optional[Dict[str, Tuple[float, float]]],
    base_img: Optional[np.ndarray],
    goal_height_m: Optional[float],
) -> Tuple[Optional[GoalCalibrationData], str]:
    pts = goal_points_norm or {}
    missing = [GOAL_HANDLE_LABELS[k] for k in GOAL_HANDLE_KEYS if k not in pts]
    if missing:
        done = 4 - len(missing)
        return None, f"Goalpost points selected: {done}/4. Next: click {missing[0]}."

    if base_img is not None:
        h, w = base_img.shape[:2]
    else:
        w, h = CONFIG.record_width, CONFIG.record_height

    p1_a = (pts["p1_a"][0] * w, pts["p1_a"][1] * h)
    p1_b = (pts["p1_b"][0] * w, pts["p1_b"][1] * h)
    p2_a = (pts["p2_a"][0] * w, pts["p2_a"][1] * h)
    p2_b = (pts["p2_b"][0] * w, pts["p2_b"][1] * h)

    cal, msg = build_goal_calibration_from_points(
        p1_a, p1_b, p2_a, p2_b, w, h, goal_height_m=goal_height_m
    )
    if cal is None:
        return None, f"Invalid goalpost selection: {msg} Adjust points to fix."

    geom = cal.post_geometry_summary(w, h)
    gh_txt = f" | Goal height: {cal.goal_height_m:.2f} m" if cal.goal_height_m else " | Goal height: not set (optional)"
    status = (
        f"Goal calibrated (perspective-aware): Post 1={geom['post1_height_px']} px (tilt {geom['post1_tilt_deg']} deg), "
        f"Post 2={geom['post2_height_px']} px (tilt {geom['post2_tilt_deg']} deg), "
        f"height ratio={geom['perspective_height_ratio']}x{gh_txt}."
    )
    return cal, status


def _render_gridded_frame(
    base_img: Optional[np.ndarray],
    seed: Optional[BallSeed],
    points: List[Tuple[float, float]],
    goal_points_norm: Optional[Dict[str, Tuple[float, float]]] = None,
    goal_cal: Optional[GoalCalibrationData] = None,
) -> Optional[np.ndarray]:
    if base_img is None:
        return None
    gridded = _draw_grid_overlay(base_img)
    gridded = _draw_goal_overlay(gridded, goal_points_norm, goal_cal)
    gridded = _draw_ball_seed(gridded, seed)
    if points:
        gridded = _draw_calibration_overlay(gridded, points)
    return gridded


def _disk_warning_suffix() -> str:
    free_gb = get_free_disk_space_gb(CONFIG.output_dir)
    if free_gb < CONFIG.min_free_disk_gb:
        return f" | WARNING: Low disk space ({free_gb:.2f} GB free, under {CONFIG.min_free_disk_gb:.1f} GB)."
    return ""


def build_gradio_app(preflight_md: str = "") -> gr.Blocks:
    with gr.Blocks(title="Football Penalty Kick Analyser — Beta v2") as demo:
        gr.Markdown(
            "# Football Penalty Kick Analyser (Beta v2)\n"
            "Single stationary camera, live recording only. Click the orange/yellow football on the gridded camera frame; "
            "a colour+motion tracker follows only that ball, and YOLOv8n-Pose analyses the kick window on CPU."
        )
        if preflight_md:
            gr.Markdown(preflight_md)

        recorded_video_state = gr.State(value=None)
        timestamps_path_state = gr.State(value=None)
        cal_base_image_state = gr.State(value=None)
        cal_points_state = gr.State(value=[])
        calibration_state = gr.State(value=None)
        ball_seed_state = gr.State(value=None)
        goal_points_state = gr.State(value={})
        goal_calibration_state = gr.State(value=None)
        goal_last_key_state = gr.State(value=None)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Live Stationary Camera")
                camera_source_input = gr.Textbox(
                    label="Camera Source (index like 0 / 1, or Smartphone IP URL)",
                    value=str(CONFIG.camera_source),
                    placeholder="0 or http://192.168.1.50:8080/video",
                )
                with gr.Row():
                    scan_cam_btn = gr.Button("Scan Cameras (0-4)")
                    test_cam_btn = gr.Button("Test Camera & Grab Frame")
                with gr.Row():
                    start_rec_btn = gr.Button("Start Recording", variant="primary")
                    stop_rec_btn = gr.Button("Stop Recording", variant="stop")

                operator_status = gr.Textbox(
                    label="Operator Status & Warnings",
                    value="Ready. Enter the camera source and click Test Camera & Grab Frame.",
                    interactive=False,
                    lines=3,
                )
                camera_settings_box = gr.Textbox(
                    label="Camera Hardware Controls (best-effort locks)",
                    value="Not tested yet.",
                    interactive=False,
                )

                gr.Markdown("### 2. Ball, Goalpost & Scale Setup on Gridded Frame")
                gr.Markdown(
                    "1) Keep **Click mode** on *Select ball* and click the football. "
                    "2) Switch to *Calibrate goal* and click both boundaries (bottom & top) of **Post 1** and **Post 2** (4 points total). "
                    "3) Optionally use *Calibrate length* for physical km/h."
                )
                click_mode = gr.Radio(
                    choices=["Select ball", "Calibrate goal", "Calibrate length"],
                    value="Select ball",
                    label="Click mode",
                )
                cal_image = gr.Image(
                    label="Gridded Camera Frame (click ball, goalposts, or length points)",
                    interactive=False,
                )
                with gr.Accordion("Goalpost Calibration & Adjustment (4 boundary points)", open=True):
                    with gr.Row():
                        goal_handle_dropdown = gr.Dropdown(
                            choices=GOAL_HANDLE_CHOICES,
                            value=GOAL_HANDLE_CHOICES[0],
                            label="Point to place / adjust on click",
                        )
                        goal_height_input = gr.Number(
                            label="Goal Height (m, optional)",
                            value=None,
                            precision=3,
                            placeholder="Leave blank if unknown",
                        )
                    with gr.Row():
                        nudge_left_btn = gr.Button("◀ 3px")
                        nudge_right_btn = gr.Button("▶ 3px")
                        nudge_up_btn = gr.Button("▲ 3px")
                        nudge_down_btn = gr.Button("▼ 3px")
                        undo_goal_btn = gr.Button("Undo Goal Point")
                        clear_goal_btn = gr.Button("Clear Goal")
                    goal_cal_status = gr.Textbox(
                        label="Goalpost Calibration Status",
                        value="Goalposts not calibrated yet (select 4 post boundary points in 'Calibrate goal' mode).",
                        interactive=False,
                        lines=2,
                    )
                with gr.Row():
                    known_len_input = gr.Number(
                        label="Known Physical Length (metres)",
                        value=None,
                        precision=3,
                        placeholder="e.g. 2.44",
                    )
                    ref_label_input = gr.Textbox(
                        label="Reference Object Label",
                        value="",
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
                    reset_btn = gr.Button("Reset for Next Visitor")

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

        def on_test_camera(raw_src: str, seed: Optional[BallSeed], goal_pts, goal_cal):
            res = test_camera_source(
                parse_camera_source(raw_src),
                width=CONFIG.record_width,
                height=CONFIG.record_height,
                target_fps=CONFIG.record_target_fps,
                target_exposure=CONFIG.camera_target_exposure,
                retries=CONFIG.camera_open_retries,
                retry_delay_sec=CONFIG.camera_retry_delay_sec,
                min_recommended_fps=CONFIG.min_recommended_fps,
            )
            if not res["ok"]:
                return (
                    None,
                    None,
                    [],
                    f"{res['error']}. Check the cable / phone app and the camera source, then try again.",
                    "Camera not opened.",
                )
            frame = res["preview_frame_rgb"]
            shown = _render_gridded_frame(frame, seed, [], goal_pts, goal_cal)
            fps_val = res["reported_fps"]
            warn = (
                f" WARNING: Actual FPS ({fps_val:.1f}) is below {CONFIG.min_recommended_fps:.0f} FPS — "
                "fast kicks may blur or have too few in-flight frames."
                if res.get("low_fps_warning")
                else ""
            )
            msg = (
                f"Camera active ({res['width']}x{res['height']}, actual reported FPS: {fps_val:.1f}). "
                f"Click the ball on the gridded frame.{warn}{_disk_warning_suffix()}"
            )
            return frame, shown, [], msg, res.get("camera_settings_summary", "")

        def on_start_recording(raw_src: str, seed: Optional[BallSeed]):
            if seed is None:
                return (
                    "Select the ball first: grab a frame, then click the ball on the grid. (Recording not started.)",
                    gr.update(),
                )
            try:
                info = RECORDER.start(parse_camera_source(raw_src))
                warn = (
                    f" WARNING: Camera FPS ({info['reported_fps']:.1f}) < {CONFIG.min_recommended_fps:.0f} FPS."
                    if info.get("low_fps_warning")
                    else ""
                )
                return (
                    f"Recording ({info['width']}x{info['height']} @ {info['reported_fps']:.1f} FPS)... "
                    f"Wait ~1 s, take ONE penalty kick, then click Stop Recording.{warn}{_disk_warning_suffix()}",
                    info.get("camera_settings_summary", ""),
                )
            except Exception as exc:
                if str(exc).startswith("Camera failed to open"):
                    return (
                        f"{exc}. Check the cable / phone app and the camera source, then try again.",
                        "Camera failed to open.",
                    )
                return f"Could not start recording: {exc}", gr.update()

        def on_stop_recording(seed: Optional[BallSeed], goal_pts, goal_cal):
            try:
                rec = RECORDER.stop()
                first_rgb = _extract_first_frame_rgb(str(rec.video_path))
                shown = _render_gridded_frame(first_rgb, seed, [], goal_pts, goal_cal)
                fps_warn = (
                    f" WARNING: Measured FPS ({rec.measured_fps:.1f}) is below {CONFIG.min_recommended_fps:.0f} FPS."
                    if rec.low_fps_warning
                    else ""
                )
                msg = (
                    f"Recorded {rec.frame_count} frames in {rec.duration_sec:.2f}s "
                    f"(measured {rec.measured_fps:.1f} FPS, timestamps: {rec.timestamp_source}, "
                    f"dropped: {rec.dropped_frames}, duplicated: {rec.duplicated_frames}). "
                    f"Ready to analyse.{fps_warn}{_disk_warning_suffix()}"
                )
                return (
                    str(rec.video_path),
                    str(rec.timestamps_path),
                    first_rgb,
                    shown,
                    [],
                    msg,
                    format_camera_settings_summary(rec.camera_settings),
                )
            except Exception as exc:
                return None, None, None, None, [], f"Stop recording failed: {exc}", gr.update()

        def on_cal_image_click(
            evt: gr.SelectData,
            base_img,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            mode: str,
            goal_pts: Optional[Dict[str, Tuple[float, float]]],
            goal_cal: Optional[GoalCalibrationData],
            goal_handle: str,
            goal_height_m: Optional[float],
            last_goal_key: Optional[str],
        ):
            if base_img is None:
                return (
                    gr.update(),
                    points,
                    seed,
                    "Grab a camera frame first (Test Camera & Grab Frame).",
                    gr.update(),
                    goal_pts or {},
                    goal_cal,
                    last_goal_key,
                    gr.update(),
                )

            if mode == "Select ball":
                bgr = cv2.cvtColor(base_img, cv2.COLOR_RGB2BGR)
                new_seed, msg = create_ball_seed(
                    bgr,
                    (float(evt.index[0]), float(evt.index[1])),
                )
                if new_seed is None:
                    return gr.update(), points, seed, msg, gr.update(), goal_pts or {}, goal_cal, last_goal_key, gr.update()
                shown = _render_gridded_frame(base_img, new_seed, points, goal_pts, goal_cal)
                return shown, points, new_seed, msg, gr.update(), goal_pts or {}, goal_cal, last_goal_key, gr.update()

            if mode == "Calibrate goal":
                fh, fw = base_img.shape[:2]
                click_x = max(0.0, min(float(fw - 1), float(evt.index[0])))
                click_y = max(0.0, min(float(fh - 1), float(evt.index[1])))
                updated_goal = dict(goal_pts or {})

                if goal_handle == GOAL_HANDLE_CHOICES[0]:
                    missing = [k for k in GOAL_HANDLE_KEYS if k not in updated_goal]
                    if missing:
                        target_key = missing[0]
                    else:
                        # Adjust the closest existing boundary corner to the operator's click
                        target_key = min(
                            GOAL_HANDLE_KEYS,
                            key=lambda k: (
                                (updated_goal[k][0] * fw - click_x) ** 2
                                + (updated_goal[k][1] * fh - click_y) ** 2
                            ),
                        )
                else:
                    idx = GOAL_HANDLE_CHOICES.index(goal_handle) - 1
                    target_key = GOAL_HANDLE_KEYS[max(0, min(3, idx))]

                updated_goal[target_key] = (click_x / float(fw), click_y / float(fh))
                new_goal_cal, goal_msg = _evaluate_goal_points(updated_goal, base_img, goal_height_m)
                shown = _render_gridded_frame(base_img, seed, points, updated_goal, new_goal_cal)
                return (
                    shown,
                    points,
                    seed,
                    f"Updated {GOAL_HANDLE_LABELS[target_key]} at ({click_x:.0f}, {click_y:.0f}).",
                    gr.update(),
                    updated_goal,
                    new_goal_cal,
                    target_key,
                    goal_msg,
                )

            updated = list(points)
            if len(updated) >= 2:
                updated = []
            updated.append((float(evt.index[0]), float(evt.index[1])))
            annotated = _render_gridded_frame(base_img, seed, updated, goal_pts, goal_cal)
            if len(updated) == 1:
                status = f"Point 1 set at ({updated[0][0]:.0f}, {updated[0][1]:.0f}). Click Point 2."
            else:
                dx = updated[1][0] - updated[0][0]
                dy = updated[1][1] - updated[0][1]
                dist_px = (dx * dx + dy * dy) ** 0.5
                status = f"Two points selected ({dist_px:.1f} px). Enter known metres and click Apply Calibration."
            return annotated, updated, seed, gr.update(), status, goal_pts or {}, goal_cal, last_goal_key, gr.update()

        def _nudge_goal_point(
            dx_px: float,
            dy_px: float,
            base_img,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            goal_pts: Optional[Dict[str, Tuple[float, float]]],
            goal_handle: str,
            goal_height_m: Optional[float],
            last_goal_key: Optional[str],
        ):
            if base_img is None or not goal_pts:
                return gr.update(), goal_pts or {}, None, last_goal_key, "Select goalpost points on the frame first."
            fh, fw = base_img.shape[:2]
            updated_goal = dict(goal_pts)
            if goal_handle == GOAL_HANDLE_CHOICES[0]:
                target_key = last_goal_key if (last_goal_key in updated_goal) else None
                if target_key is None:
                    set_keys = [k for k in GOAL_HANDLE_KEYS if k in updated_goal]
                    target_key = set_keys[-1] if set_keys else None
            else:
                idx = GOAL_HANDLE_CHOICES.index(goal_handle) - 1
                cand = GOAL_HANDLE_KEYS[max(0, min(3, idx))]
                target_key = cand if cand in updated_goal else None

            if target_key is None:
                return gr.update(), updated_goal, None, last_goal_key, "That goalpost point has not been placed yet."

            nx, ny = updated_goal[target_key]
            px = max(0.0, min(float(fw - 1), nx * fw + dx_px))
            py = max(0.0, min(float(fh - 1), ny * fh + dy_px))
            updated_goal[target_key] = (px / float(fw), py / float(fh))
            new_goal_cal, goal_msg = _evaluate_goal_points(updated_goal, base_img, goal_height_m)
            shown = _render_gridded_frame(base_img, seed, points, updated_goal, new_goal_cal)
            return shown, updated_goal, new_goal_cal, target_key, goal_msg

        def on_undo_goal_point(
            base_img,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            goal_pts: Optional[Dict[str, Tuple[float, float]]],
            goal_height_m: Optional[float],
            last_goal_key: Optional[str],
        ):
            updated_goal = dict(goal_pts or {})
            if not updated_goal:
                return gr.update(), {}, None, None, "Goalposts not calibrated yet (select 4 post boundary points in 'Calibrate goal' mode)."
            remove_key = last_goal_key if (last_goal_key in updated_goal) else None
            if remove_key is None:
                for k in reversed(GOAL_HANDLE_KEYS):
                    if k in updated_goal:
                        remove_key = k
                        break
            if remove_key is not None:
                updated_goal.pop(remove_key, None)
            new_goal_cal, goal_msg = _evaluate_goal_points(updated_goal, base_img, goal_height_m)
            shown = _render_gridded_frame(base_img, seed, points, updated_goal, new_goal_cal)
            return shown, updated_goal, new_goal_cal, None, goal_msg

        def on_clear_goal(
            base_img,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
        ):
            shown = _render_gridded_frame(base_img, seed, points, {}, None)
            return (
                shown,
                {},
                None,
                None,
                "Goal calibration cleared. Switch Click mode to 'Calibrate goal' to select both posts.",
            )

        def on_goal_height_change(
            goal_height_m: Optional[float],
            base_img,
            points: List[Tuple[float, float]],
            seed: Optional[BallSeed],
            goal_pts: Optional[Dict[str, Tuple[float, float]]],
        ):
            if not goal_pts:
                return gr.update(), None, "Goalposts not calibrated yet (select 4 post boundary points in 'Calibrate goal' mode)."
            new_goal_cal, goal_msg = _evaluate_goal_points(goal_pts, base_img, goal_height_m)
            shown = _render_gridded_frame(base_img, seed, points, goal_pts, new_goal_cal)
            return shown, new_goal_cal, goal_msg

        def on_apply_calibration(points, known_m, ref_label):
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

        def on_clear_calibration(base_img, seed: Optional[BallSeed], goal_pts, goal_cal):
            shown = _render_gridded_frame(base_img, seed, [], goal_pts, goal_cal)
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
            progress=gr.Progress(),
        ):
            if not video_path:
                return [], "No recorded penalty video available.", {}, "Please record a kick first."
            if seed is None:
                return [], "No ball selected.", {}, "Click the ball on the gridded camera frame first, then analyse."

            cfg = AnalyserConfig(
                pose_imgsz=int(imgsz),
                frame_stride=int(stride),
            )
            try:
                report = analyse_penalty_video(
                    video_path=Path(video_path),
                    config=cfg,
                    ball_seed=seed,
                    calibration=cal,
                    timestamps_path=Path(ts_path) if ts_path else None,
                    progress_cb=lambda frac, desc: progress(frac, desc=desc),
                    goal_calibration=goal_cal,
                )
            except Exception as exc:
                return [], f"Analysis failed: {exc}", {}, f"Analysis failed: {exc}"

            data = report.to_display_dict()
            sc = data["scorecard"]
            bm = data["ball_metrics"]
            pm = data["pose_metrics_2d"]
            timings = data["stage_timings_sec"]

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
                foot_speed_line = (
                    f"{pm['impact_foot_peak_speed_km_h']} km/h ({pm['impact_foot_peak_speed_px_s']} px/s)"
                )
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
                goal_md_block = "**Goal Detection:** *Goalposts not calibrated* (select 4 goalpost boundary points to enable)."
            else:
                spot_part = f" — **{gd.get('spot_label')}**" if gd.get("spot_label") else ""
                lim_list = gd.get("limitations") or []
                lim_text = f"  \n  *Limitations:* {' '.join(lim_list)}" if lim_list else ""
                goal_md_block = (
                    f"**Goal Detection:** **{gd_status}**{spot_part} "
                    f"(Confidence: `{gd.get('confidence', 'N/A')}`) — {gd.get('reason', '')}{lim_text}"
                )

            md = (
                f"### Prototype Performance Index: **{_fmt_score(sc['overall_prototype_index'])}**\n"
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
            return gallery_items, md, data, status_msg

        def on_reset_visitor():
            return (
                None,
                None,
                [],
                "Session reset for next visitor. Ball selection, goalpost calibration, and scale calibration kept.",
                {},
                f"Ready for next penalty kick.{_disk_warning_suffix()}",
            )

        scan_cam_btn.click(on_scan_cameras, outputs=[operator_status])
        test_cam_btn.click(
            on_test_camera,
            inputs=[camera_source_input, ball_seed_state, goal_points_state, goal_calibration_state],
            outputs=[cal_base_image_state, cal_image, cal_points_state, operator_status, camera_settings_box],
        )
        start_rec_btn.click(
            on_start_recording,
            inputs=[camera_source_input, ball_seed_state],
            outputs=[operator_status, camera_settings_box],
        )
        stop_rec_btn.click(
            on_stop_recording,
            inputs=[ball_seed_state, goal_points_state, goal_calibration_state],
            outputs=[
                recorded_video_state,
                timestamps_path_state,
                cal_base_image_state,
                cal_image,
                cal_points_state,
                operator_status,
                camera_settings_box,
            ],
        )
        cal_image.select(
            on_cal_image_click,
            inputs=[
                cal_base_image_state,
                cal_points_state,
                ball_seed_state,
                click_mode,
                goal_points_state,
                goal_calibration_state,
                goal_handle_dropdown,
                goal_height_input,
                goal_last_key_state,
            ],
            outputs=[
                cal_image,
                cal_points_state,
                ball_seed_state,
                operator_status,
                cal_status,
                goal_points_state,
                goal_calibration_state,
                goal_last_key_state,
                goal_cal_status,
            ],
        )
        nudge_left_btn.click(
            lambda base, pts, seed, gpts, gh, gh_m, lk: _nudge_goal_point(-3.0, 0.0, base, pts, seed, gpts, gh, gh_m, lk),
            inputs=[cal_base_image_state, cal_points_state, ball_seed_state, goal_points_state, goal_handle_dropdown, goal_height_input, goal_last_key_state],
            outputs=[cal_image, goal_points_state, goal_calibration_state, goal_last_key_state, goal_cal_status],
        )
        nudge_right_btn.click(
            lambda base, pts, seed, gpts, gh, gh_m, lk: _nudge_goal_point(3.0, 0.0, base, pts, seed, gpts, gh, gh_m, lk),
            inputs=[cal_base_image_state, cal_points_state, ball_seed_state, goal_points_state, goal_handle_dropdown, goal_height_input, goal_last_key_state],
            outputs=[cal_image, goal_points_state, goal_calibration_state, goal_last_key_state, goal_cal_status],
        )
        nudge_up_btn.click(
            lambda base, pts, seed, gpts, gh, gh_m, lk: _nudge_goal_point(0.0, -3.0, base, pts, seed, gpts, gh, gh_m, lk),
            inputs=[cal_base_image_state, cal_points_state, ball_seed_state, goal_points_state, goal_handle_dropdown, goal_height_input, goal_last_key_state],
            outputs=[cal_image, goal_points_state, goal_calibration_state, goal_last_key_state, goal_cal_status],
        )
        nudge_down_btn.click(
            lambda base, pts, seed, gpts, gh, gh_m, lk: _nudge_goal_point(0.0, 3.0, base, pts, seed, gpts, gh, gh_m, lk),
            inputs=[cal_base_image_state, cal_points_state, ball_seed_state, goal_points_state, goal_handle_dropdown, goal_height_input, goal_last_key_state],
            outputs=[cal_image, goal_points_state, goal_calibration_state, goal_last_key_state, goal_cal_status],
        )
        undo_goal_btn.click(
            on_undo_goal_point,
            inputs=[cal_base_image_state, cal_points_state, ball_seed_state, goal_points_state, goal_height_input, goal_last_key_state],
            outputs=[cal_image, goal_points_state, goal_calibration_state, goal_last_key_state, goal_cal_status],
        )
        clear_goal_btn.click(
            on_clear_goal,
            inputs=[cal_base_image_state, cal_points_state, ball_seed_state],
            outputs=[cal_image, goal_points_state, goal_calibration_state, goal_last_key_state, goal_cal_status],
        )
        goal_height_input.change(
            on_goal_height_change,
            inputs=[goal_height_input, cal_base_image_state, cal_points_state, ball_seed_state, goal_points_state],
            outputs=[cal_image, goal_calibration_state, goal_cal_status],
        )
        apply_cal_btn.click(
            on_apply_calibration,
            inputs=[cal_points_state, known_len_input, ref_label_input],
            outputs=[calibration_state, cal_status],
        )
        clear_cal_btn.click(
            on_clear_calibration,
            inputs=[cal_base_image_state, ball_seed_state, goal_points_state, goal_calibration_state],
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
            ],
            outputs=[snapshots_gallery, scorecard_md, raw_json_out, operator_status],
        )
        reset_btn.click(
            on_reset_visitor,
            outputs=[
                recorded_video_state,
                timestamps_path_state,
                snapshots_gallery,
                scorecard_md,
                raw_json_out,
                operator_status,
            ],
        )

    return demo


if __name__ == "__main__":
    startup_report = run_preflight_checks(CONFIG, check_camera=True)
    print_preflight_report(startup_report)
    app = build_gradio_app(preflight_md=format_preflight_markdown(startup_report))
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
