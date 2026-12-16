"""
Football Penalty-Kick Exhibition Booth (Single Side Camera, CPU-Only)
=====================================================================
Complete single-file OpenCV + NumPy program for a football (soccer) penalty-kick
exhibition booth using ONE stationary camera behind the kicker and facing the goal.
The measured post centre-lines, goal width, camera intrinsics, and ball size define
the metric goal plane; no booth layout dimensions are assumed.

Key features:
- Drag a box around each post; --goal-width sets their measured real separation.
- Calibrated camera intrinsics and apparent ball radius recover the 3D crossing.
- Visitor-facing outcomes are GOAL, WIDE, and MISS (indoor/tent setup, no crossbar).
- Click or drag-box the ball; downscaled CSRT + colour-verified + motion/colour
  flight-corridor tracking follows fast kicks (60+ km/h) at 30-60 FPS on CPU.
- Camera-distance-independent rest arming & kick trigger, jump-gate glitch
  rejection, robust median peak speed, 0-100 score with sub-scores, speed word,
  coaching tip, hype overlay, CSV + PNGs.
- Supports local camera indices (MJPG preferred) and IP/RTSP URLs via --camera.

No GPU, no video uploads, and strictly football penalties only.

requirements.txt:
    opencv-contrib-python>=4.8.0   # Needed for CSRT tracker (cv2.legacy.TrackerCSRT_create)
    numpy>=1.24.0
    # Note: Plain opencv-python>=4.8.0 also works; BallTracker automatically falls back
    # to its built-in HSV colour-histogram + CamShift / motion-corridor tracker built
    # from the clicked region.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Deque, Dict, List, NamedTuple, Optional, Tuple, Union

try:
    import cv2
    import numpy as np
except ImportError as exc:  # Allows --selftest to run even without cv2/numpy installed
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    _CV_IMPORT_ERROR: Optional[Exception] = exc
else:
    _CV_IMPORT_ERROR = None


# =============================================================================
# CONFIG — All tunable weights, thresholds, and parameters in one place
# =============================================================================
CONFIG = {
    # --- Camera & Display ---
    "CAMERA_WIDTH": 1280,
    "CAMERA_HEIGHT": 720,
    "CAMERA_PREFERRED_FPS": 60,        # Requests 60 FPS first (after MJPG), falls back to 30 FPS
    "CAMERA_FALLBACK_FPS": 30,
    "CAMERA_READ_TIMEOUT_SEC": 2.0,    # Show error screen if stream stalls this long
    "CAMERA_AUTO_RETRY_SEC": 3.0,      # Automatic recovery retry interval after camera failure/stall
    "CAMERA_MAX_CONSECUTIVE_FAILS": 15,
    "CAMERA_SCAN_MAX_INDEX": 5,        # --list-cameras checks indices 0..CAMERA_SCAN_MAX_INDEX
    "LOW_FPS_WARNING_THRESHOLD": 25.0, # Show always-visible warning if measured camera FPS < 25
    "LOW_FPS_WARMUP_SEC": 1.5,         # Wait briefly after stream opens before triggering low-FPS warning
    "WINDOW_NAME": "Football Penalty Booth",
    "ERROR_FRAME_WIDTH": 1280,
    "ERROR_FRAME_HEIGHT": 720,

    # --- Ball Tracking (Downscaled CSRT + Motion/Colour Corridor + CamShift) ---
    "TRACK_WIDTH": 640,                # Downscaled frame width used for tracking (coords scaled back)
    "TRACK_HEIGHT": 360,               # Downscaled frame height used for tracking
    "TRAIL_MAX_SAMPLES": 60,           # Rolling deque of recent ball samples
    "BALL_INIT_RADIUS_PX": 24,         # Fallback radius around a single click (full-res px)
    "MIN_BALL_RADIUS_PX": 8,
    "MAX_BALL_RADIUS_PX": 85,
    "RADIUS_EMA_ALPHA": 0.25,          # Smoothing for apparent ball radius
    "LOST_PREDICT_TRIGGER_FRAMES": 8,  # After >8 missed detections, coast on constant velocity
    "LOST_PREDICT_WINDOW_FRAMES": 6,   # Predict for this many frames before marking ball lost
    "PREDICT_VELOCITY_DAMPING": 0.96,  # Gentle velocity decay per predicted frame
    "HSV_HUE_MARGIN": 18,              # HSV hue margin around coloured ball (supports red 0/179 wrap)
    "HSV_SAT_MARGIN": 55,              # HSV saturation margin around clicked/boxed ball region
    "HSV_VAL_MARGIN": 65,              # HSV value margin around clicked/boxed ball region
    "WHITE_BALL_MAX_SAT": 45.0,        # Balls with median S below this ignore hue (full H 0..179)
    "CSRT_MIN_COLOUR_MATCH_RATIO": 0.14,  # Min fraction of ball-colour pixels inside CSRT box
    "MOTION_DIFF_THRESHOLD": 22,       # Frame-difference grayscale threshold for fast flight search
    "FLIGHT_CORRIDOR_PAD_RADII": 3.5,  # Lateral padding around predicted flight path (in ball radii)
    "FLIGHT_CORRIDOR_LOOKAHEAD": 1.8,  # Lookahead multiplier along predicted displacement v*dt
    "LAUNCH_SEARCH_RADII": 8.0,        # Radial motion+colour search around last spot on sudden kick
    "FAST_FLIGHT_SPEED_RADII_S": 6.0,  # Above this speed (radii/s), prioritise motion+colour corridor
    "CAMSHIFT_SEARCH_PADDING_PX": 55,  # Base local ROI padding around predicted ball centre (full-res)

    # --- Jump Gate & Speed Sanity Checks ---
    "MAX_REALISTIC_SPEED_KMH": 150.0,  # Hard realistic upper cap on reported shot speed (km/h)
    "PEAK_SPEED_TOP_N": 3,             # Robust peak speed = median of top N speed readings
    "JUMP_GATE_MIN_PX": 55.0,          # Minimum allowed single-frame jump distance (full-res px)
    "JUMP_GATE_RADII_MARGIN": 3.5,     # Extra margin in ball radii for jump-gate tolerance
    "JUMP_GATE_VEL_FRAC": 0.75,        # Allowed deviation fraction of v*dt during steady flight
    "JUMP_GATE_SPEED_SLACK": 1.25,     # Multiplier on MAX_REALISTIC_SPEED_KMH for single-frame step cap
    "JUMP_GATE_FALLBACK_RADII_S": 28.0,# Fallback max speed (radii/s) if goal scale not yet set

    # --- Kick Arming & Detection (in ball-radii so camera distance does not matter) ---
    "SPEED_SMOOTH_WINDOW": 5,          # Number of recent frames used to smooth ball speed
    "REST_SPEED_RADII_S": 2.5,         # Smoothed speed <= 2.5 radii/s counts as resting
    "REST_HYSTERESIS_RADII_S": 4.0,    # Before armed, only reset rest timer if speed > 4.0 radii/s
    "REST_HOLD_SEC": 1.0,              # Ball must stay resting for 1.0 s before arming
    "KICK_DISPLACEMENT_RADII": 1.5,    # Once armed, moving >= 1.5 radii from rest spot triggers kick
    "KICK_SPEED_RADII_S": 9.0,         # Secondary high-speed trigger while armed (radii/s)
    "KICK_TIMEOUT_SEC": 4.0,           # No crossing within 4.0 s -> MISS

    # --- Goal-Line Geometry & Crossing Detection ---
    "GOAL_LEFT_CORNER_MAX_T": 0.30,    # Crossing t <= 0.30 -> Left corner
    "GOAL_RIGHT_CORNER_MIN_T": 0.70,   # Crossing t >= 0.70 -> Right corner
    "POST_MIN_BOX_PX": 8,              # Minimum drag-box width/height (px) for each post/cone
    "GOAL_LINE_AREA_HEIGHT_FRAC": 0.25,# Legacy image-mode timeout proximity; not used by calibrated verdicts
    "NET_OCCLUSION_HEIGHT_FRAC": 0.25, # Legacy image-mode occlusion proximity
    "MIN_GOAL_PLANE_DEPTH_M": 0.05,    # Clamp noisy radius-based depth estimates in front of camera
    "MAX_GOAL_PLANE_DEPTH_M": 1000.0,
    "POST_BOX_EDGE_TOLERANCE_FRAC": 0.08,  # Maximum orthogonality residual accepted by the plane fit
    "PLANE_CROSSING_EPSILON_M": 1e-5,

    # --- Simple 0-100 Score Weights & Thresholds (tune freely) ---
    # 1) Outcome sub-score (0..100)
    "SCORE_OUTCOME_GOAL": 100.0,
    "SCORE_OUTCOME_WIDE_OVER": 30.0,
    "SCORE_OUTCOME_MISS": 0.0,

    # 2) Power sub-score: linear map from MIN_SPEED (0 pts) to PRO_SPEED (100 pts)
    "SCORE_MIN_SPEED_KMH": 15.0,
    "SCORE_PRO_SPEED_KMH": 95.0,

    # 3) Accuracy sub-score (0..100): corners score highest, dead centre scores lowest
    "SCORE_ACCURACY_CENTRE_MIN": 35.0,  # Dead-centre GOAL accuracy sub-score
    "SCORE_ACCURACY_CORNER_MAX": 100.0, # Corner GOAL accuracy sub-score
    "SCORE_ACCURACY_CLOSE_MAX": 40.0,   # Max accuracy points for WIDE right near post

    # Average weights across Outcome, Power, Accuracy (each sub-score is 0..100)
    "WEIGHT_OUTCOME": 1.0,
    "WEIGHT_POWER": 1.0,
    "WEIGHT_ACCURACY": 1.0,

    # Guarantee that a MISS always finishes strictly below 40
    "SCORE_MISS_MAX_FINAL": 39,

    # --- Result Screen Speed Bands, Titles, Tips & Optional Daily Rank ---
    # Speed bands: (upper_kmh_exclusive, label); speeds >= last edge use SPEED_BAND_TOP_WORD
    "SPEED_BANDS": [
        (35.0, "Gentle"),               # Under 35 km/h
        (55.0, "Solid"),                # 35 to under 55 km/h
        (75.0, "Powerful"),             # 55 to under 75 km/h
    ],
    "SPEED_BAND_TOP_WORD": "Rocket",    # 75 km/h and above
    "TITLE_WIDE": "SO CLOSE",           # Rank title shown for WIDE outcomes
    "TITLE_MISS": "TRY AGAIN",          # Rank title shown for MISS outcomes
    "TIP_HIGH_SCORE_THRESHOLD": 75.0,   # GOAL tip switches to max-score tip when Power & Accuracy >= this
    "RESULT_TIPS": [                    # Editable tip strings keyed by outcome/strength rule
        ("WIDE", "Point your standing foot at your target and keep your head still."),
        ("MISS", "Try again: pick your corner before the run-up and aim inside the posts."),
        ("GOAL_POWER", "Strike through the middle of the ball and follow through."),
        ("GOAL_ACCURACY", "Aim for the corners. The keeper covers the middle."),
        ("GOAL_BOTH_HIGH", "Now go for the very corner for the maximum score."),
    ],
    "SHOW_RANK_TODAY": False,           # If True, show "#N of M today" on GOAL result screens

    # --- Hype Result Screen & Outputs ---
    "RESULT_OVERLAY_DURATION_SEC": 6.0, # Full-frame hype screen duration & GOAL border pulse
    "SCORE_COUNTUP_SEC": 1.5,           # Score counting-up animation from 0 to final score
    "GOAL_FLASH_HZ": 4.5,               # Border flash frequency on GOAL
    "RESULTS_CSV_PATH": "results.csv",
    "SNAPSHOT_DIR": "snapshots",

    # --- Live YOLOv8n-Pose (CPU-only, decoupled background worker) ---
    "POSE_MODEL_PATH": "yolov8n-pose.pt",
    "POSE_IMGSZ": 320,
    "POSE_FRAME_STRIDE": 3,
    "POSE_CONF_THRESHOLD": 0.50,
}


# =============================================================================
# Data structures
# =============================================================================
@dataclass
class BallSample:
    x: float
    y: float
    radius: float
    timestamp: float
    speed_px_s: float = 0.0
    predicted: bool = False


@dataclass
class CrossingResult:
    verdict: str                                 # "GOAL", "WIDE", or "MISS"
    crossing_point: Optional[Tuple[float, float]]
    t_along_line: Optional[float]                # 0.0 = left post (A), 1.0 = right post (B)
    detail_label: str                            # Short corner/location label for result screen


class ScoreBreakdown(NamedTuple):
    final: int
    outcome: float
    power: float
    accuracy: float


@dataclass
class PenaltyRecord:
    timestamp_iso: str
    result: str                                  # "GOAL", "WIDE", or "MISS"
    speed_kmh: float
    score: int
    rank_title: str
    detail_line: str
    crossing_point: Optional[Tuple[float, float]]
    trail: List[Tuple[float, float]]
    outcome_score: float = 0.0
    power_score: float = 0.0
    accuracy_score: float = 0.0
    speed_word: str = ""
    tip_line: str = ""
    rank_today_text: str = ""


def _draw_text(
    img: "np.ndarray",
    text: str,
    org: Tuple[int, int],
    scale: float = 0.56,
    color: Tuple[int, int, int] = (240, 244, 248),
    thickness: int = 1,
    font: Optional[int] = None,
) -> None:
    face = cv2.FONT_HERSHEY_SIMPLEX if font is None else font
    cv2.putText(img, text, org, face, scale, color, thickness, cv2.LINE_AA)


def _draw_centered_box_text(
    img: "np.ndarray",
    text: str,
    center_y: int,
    scale: float,
    color: Tuple[int, int, int],
    thickness: int,
    pad_x: int = 28,
    pad_y: int = 14,
    bg_alpha: float = 0.80,
    font: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """Draw large high-contrast text centred horizontally over a dark translucent box."""
    h, w = img.shape[:2]
    face = cv2.FONT_HERSHEY_DUPLEX if font is None else font
    (tw, th), baseline = cv2.getTextSize(text, face, scale, thickness)
    tx = max(12, (w - tw) // 2)
    ty = max(th + pad_y + 4, min(h - baseline - pad_y - 4, center_y))

    x1 = max(8, tx - pad_x)
    y1 = max(8, ty - th - pad_y)
    x2 = min(w - 8, tx + tw + pad_x)
    y2 = min(h - 8, ty + baseline + pad_y)

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (12, 16, 24), -1)
    cv2.addWeighted(overlay, bg_alpha, img, 1.0 - bg_alpha, 0, img)
    cv2.putText(img, text, (tx, ty), face, scale, color, thickness, cv2.LINE_AA)
    return (x1, y1, x2, y2)


def wrap_text_to_lines(text: str, max_chars: int = 56, max_lines: int = 2) -> List[str]:
    """Wrap short text on word boundaries to at most max_lines lines."""
    words = text.strip().split()
    if not words:
        return []
    if max_lines <= 1:
        return [" ".join(words)]
    lines: List[str] = []
    curr = words[0]
    for word in words[1:]:
        cand = f"{curr} {word}"
        if len(cand) <= max_chars or len(lines) >= max_lines - 1:
            curr = cand
        else:
            lines.append(curr)
            curr = word
    lines.append(curr)
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [" ".join(lines[max_lines - 1 :])]
    return lines


def _draw_centered_wrapped_box_text(
    img: "np.ndarray",
    text: str,
    center_y: int,
    scale: float,
    color: Tuple[int, int, int],
    thickness: int,
    pad_x: int = 20,
    pad_y: int = 8,
    bg_alpha: float = 0.78,
    font: Optional[int] = None,
    max_lines: int = 2,
) -> None:
    """Draw 1-2 wrapped lines centred horizontally, scaling down if needed to guarantee fit."""
    if not text.strip():
        return
    h, w = img.shape[:2]
    face = cv2.FONT_HERSHEY_SIMPLEX if font is None else font
    max_text_w = max(80, w - 2 * pad_x - 36)

    # First check if a single line fits at requested scale
    (tw_single, _), _ = cv2.getTextSize(text, face, scale, thickness)
    if tw_single <= max_text_w or max_lines <= 1:
        lines = [text]
    else:
        # Estimate target character width and split cleanly into <= 2 balanced lines
        avg_char_w = max(4.0, tw_single / max(1, len(text)))
        target_chars = max(16, int(max_text_w / avg_char_w))
        lines = wrap_text_to_lines(text, max_chars=target_chars, max_lines=max_lines)
        if len(lines) == 2 and len(lines[1]) > len(lines[0]) * 1.35:
            # Balance two lines near the midpoint so neither line overflows unnecessarily
            mid_chars = max(16, (len(text) + 1) // 2 + 4)
            lines = wrap_text_to_lines(text, max_chars=mid_chars, max_lines=max_lines)

    # Shrink font scale if the longest line still exceeds available width
    adj_scale = scale
    for _ in range(12):
        widths = [cv2.getTextSize(ln, face, adj_scale, thickness)[0][0] for ln in lines]
        if max(widths) <= max_text_w or adj_scale <= 0.34:
            break
        adj_scale = max(0.34, adj_scale * (max_text_w / max(1, max(widths))) * 0.96)

    metrics = [cv2.getTextSize(ln, face, adj_scale, thickness) for ln in lines]
    max_w = max(m[0][0] for m in metrics)
    line_h = max(m[0][1] for m in metrics)
    max_base = max(m[1] for m in metrics)
    line_gap = max(6, int(round(line_h * 0.45)))
    total_h = len(lines) * line_h + (len(lines) - 1) * line_gap + max_base

    top_y = max(8 + pad_y, min(h - total_h - pad_y - 8, center_y - total_h // 2))
    x1 = max(8, (w - max_w) // 2 - pad_x)
    y1 = max(8, top_y - pad_y)
    x2 = min(w - 8, (w + max_w) // 2 + pad_x)
    y2 = min(h - 8, top_y + total_h + pad_y)

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (12, 16, 24), -1)
    cv2.addWeighted(overlay, bg_alpha, img, 1.0 - bg_alpha, 0, img)

    curr_y = top_y + line_h
    for ln, ((lw, _), _) in zip(lines, metrics):
        tx = max(x1 + 6, (w - lw) // 2)
        cv2.putText(img, ln, (tx, curr_y), face, adj_scale, color, thickness, cv2.LINE_AA)
        curr_y += line_h + line_gap


# =============================================================================
# Helper: Parse camera source & list available cameras (--list-cameras)
# =============================================================================
def parse_camera_source(raw: str) -> Union[int, str]:
    """Accept either an integer camera index ('0', '1') or a stream URL (RTSP/HTTP)."""
    text = str(raw).strip()
    if text and (text.isdigit() or (text.startswith("-") and text[1:].isdigit())):
        return int(text)
    return text


def list_available_cameras(max_index: int = CONFIG["CAMERA_SCAN_MAX_INDEX"]) -> List[int]:
    """Probe camera indices 0..max_index and print those that open and deliver frames."""
    if cv2 is None:
        print("OpenCV is not installed. Run: pip install opencv-contrib-python numpy")
        return []

    available: List[int] = []
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    print(f"Scanning camera indices 0 to {max_index}...")
    for idx in range(0, max_index + 1):
        cap = None
        try:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    print(f"  [OK] Camera index {idx}: {w}x{h} @ {fps:.1f} FPS")
                    available.append(idx)
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()

    if not available:
        print(f"  No working cameras found in indices 0-{max_index}.")
    return available


# =============================================================================
# 1. CameraStream — Threaded live camera reader with non-crashing recovery
# =============================================================================
class CameraStream:
    """Reads live camera frames on a background thread with MJPG, URL support, and frame IDs."""

    ERROR_MESSAGE = "Camera failed to open. Check the cable or camera index."

    def __init__(self, camera_source: Union[int, str]) -> None:
        self.camera_source: Union[int, str] = camera_source
        self._cap: Optional["cv2.VideoCapture"] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._latest_frame: Optional["np.ndarray"] = None
        self._latest_timestamp: float = 0.0
        self._frame_id: int = 0
        self._fps_estimate: float = 0.0
        self._started_at: float = 0.0
        self._failed: bool = False
        self._reported_error: bool = False
        self._last_retry_attempt: float = 0.0

    def start(self) -> bool:
        """Open camera (index or URL) and start background reader thread without raising."""
        self.stop()
        self._stop_event = threading.Event()
        now = time.perf_counter()
        self._last_retry_attempt = now
        with self._lock:
            self._failed = False
            self._reported_error = False
            self._latest_frame = None
            self._latest_timestamp = 0.0
            self._fps_estimate = 0.0
            self._started_at = now

        cap = self._open_capture(self.camera_source)
        if cap is None:
            self._mark_failed()
            return False

        self._cap = cap
        stop_ev = self._stop_event
        self._thread = threading.Thread(
            target=self._capture_loop, args=(cap, stop_ev), daemon=True
        )
        self._thread.start()
        return True

    def retry(self) -> bool:
        """Re-attempt camera open when operator presses 'r' or auto-retry triggers."""
        print(f"Retrying camera source {self.camera_source}...")
        return self.start()

    def maybe_auto_retry(self, now: float) -> bool:
        """Periodically retry opening the camera after a failure or >2 s stall."""
        with self._lock:
            is_failed = self._failed
        if not is_failed:
            return False
        if (now - self._last_retry_attempt) < float(CONFIG["CAMERA_AUTO_RETRY_SEC"]):
            return False
        return self.retry()

    def stop(self) -> None:
        """Signal reader thread to exit; never release VideoCapture while thread is in cap.read()."""
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        # Only release here if the worker thread was never started; otherwise the
        # worker thread owns `cap` and releases it in its own finally block.
        if thread is None and self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = None

    def read(self) -> Tuple[bool, Optional["np.ndarray"], float, int]:
        """Return (ok, frame_copy, timestamp, frame_id) immediately without blocking on camera I/O."""
        now = time.perf_counter()
        with self._lock:
            if self._failed or self._latest_frame is None:
                return False, None, now, self._frame_id
            if (now - self._latest_timestamp) > CONFIG["CAMERA_READ_TIMEOUT_SEC"]:
                self._failed = True
                self._last_retry_attempt = now - float(CONFIG["CAMERA_AUTO_RETRY_SEC"])
                if not self._reported_error:
                    print(self.ERROR_MESSAGE)
                    self._reported_error = True
                return False, None, now, self._frame_id
            return True, self._latest_frame.copy(), self._latest_timestamp, self._frame_id

    @property
    def fps(self) -> float:
        return self._fps_estimate

    @property
    def uptime_sec(self) -> float:
        if self._started_at <= 0.0:
            return 0.0
        return max(0.0, time.perf_counter() - self._started_at)

    @property
    def is_low_fps(self) -> bool:
        return (
            not self._failed
            and self.uptime_sec >= float(CONFIG["LOW_FPS_WARMUP_SEC"])
            and 0.0 < self._fps_estimate < float(CONFIG["LOW_FPS_WARNING_THRESHOLD"])
        )

    def _mark_failed(self) -> None:
        with self._lock:
            self._failed = True
            self._latest_frame = None
        if not self._reported_error:
            print(self.ERROR_MESSAGE)
            self._reported_error = True

    def _open_capture(self, source: Union[int, str]) -> Optional["cv2.VideoCapture"]:
        is_url = isinstance(source, str)
        if is_url:
            backends = [cv2.CAP_FFMPEG, cv2.CAP_ANY] if hasattr(cv2, "CAP_FFMPEG") else [cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]

        for backend in backends:
            cap = None
            try:
                cap = cv2.VideoCapture(source, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not is_url:
                    # Request MJPG BEFORE width, height, and FPS to avoid DirectShow YUY2 10-FPS cap
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["CAMERA_WIDTH"])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["CAMERA_HEIGHT"])
                    cap.set(cv2.CAP_PROP_FPS, CONFIG["CAMERA_PREFERRED_FPS"])
                    reported_fps = cap.get(cv2.CAP_PROP_FPS)
                    if reported_fps <= 0 or reported_fps < 20:
                        cap.set(cv2.CAP_PROP_FPS, CONFIG["CAMERA_FALLBACK_FPS"])

                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    now = time.perf_counter()
                    with self._lock:
                        self._latest_frame = frame
                        self._latest_timestamp = now
                        self._frame_id += 1
                    return cap
                cap.release()
            except Exception:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
        return None

    def _capture_loop(self, cap: "cv2.VideoCapture", stop_event: threading.Event) -> None:
        fails = 0
        win_start = time.perf_counter()
        win_frames = 0
        try:
            while not stop_event.is_set():
                try:
                    ok, frame = cap.read()
                except Exception:
                    ok, frame = False, None

                now = time.perf_counter()
                if ok and frame is not None and frame.size > 0:
                    fails = 0
                    win_frames += 1
                    elapsed = now - win_start
                    if elapsed >= 0.5:
                        self._fps_estimate = win_frames / elapsed
                        win_frames = 0
                        win_start = now
                    with self._lock:
                        self._latest_frame = frame
                        self._latest_timestamp = now
                        self._frame_id += 1
                else:
                    fails += 1
                    if fails >= CONFIG["CAMERA_MAX_CONSECUTIVE_FAILS"]:
                        self._mark_failed()
                        return
                    time.sleep(0.01)
        finally:
            try:
                cap.release()
            except Exception:
                pass



# =============================================================================
# 2. Pure-Python Tracking & Kick-Detection Helpers (unit-tested in --selftest)
# =============================================================================
def compute_hsv_ranges(
    med_h: float,
    med_s: float,
    med_v: float,
    hue_margin: Optional[int] = None,
    sat_margin: Optional[int] = None,
    val_margin: Optional[int] = None,
    white_max_sat: Optional[float] = None,
) -> Tuple[bool, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]]:
    """
    Build 1 or 2 HSV (lower, upper) bounds for the clicked/boxed ball.
    - White / low-saturation balls (med_s < WHITE_BALL_MAX_SAT): do NOT restrict
      Hue (use full 0..179), gate only on low S and V margin.
    - Coloured balls whose Hue +/- margin wraps past 0 or 179 (red balls): return
      TWO Hue ranges covering both ends of the 0..179 circle.
    Returns (is_low_sat_white, list_of_(lower_tuple, upper_tuple)).
    """
    h_m = int(CONFIG["HSV_HUE_MARGIN"] if hue_margin is None else hue_margin)
    s_m = int(CONFIG["HSV_SAT_MARGIN"] if sat_margin is None else sat_margin)
    v_m = int(CONFIG["HSV_VAL_MARGIN"] if val_margin is None else val_margin)
    w_sat = float(CONFIG["WHITE_BALL_MAX_SAT"] if white_max_sat is None else white_max_sat)

    v_lo = max(0, int(round(med_v - v_m)))
    v_hi = min(255, int(round(med_v + v_m)))

    if med_s < w_sat:
        s_hi = min(255, max(int(round(w_sat)), int(round(med_s + s_m))))
        return True, [((0, 0, v_lo), (179, s_hi, v_hi))]

    s_lo = max(15, int(round(med_s - s_m)))
    s_hi = min(255, int(round(med_s + s_m)))
    h_center = float(med_h) % 180.0
    h_lo = int(round(h_center - h_m))
    h_hi = int(round(h_center + h_m))

    if h_lo < 0:
        return False, [
            ((0, s_lo, v_lo), (min(179, h_hi), s_hi, v_hi)),
            ((max(0, 180 + h_lo), s_lo, v_lo), (179, s_hi, v_hi)),
        ]
    if h_hi > 179:
        return False, [
            ((max(0, h_lo), s_lo, v_lo), (179, s_hi, v_hi)),
            ((0, s_lo, v_lo), (min(179, h_hi - 180), s_hi, v_hi)),
        ]
    return False, [((h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))]


def compute_robust_peak_speed_kmh(speeds_kmh: List[float]) -> float:
    """
    Robust peak shot speed: median of the top N positive readings (resists single-frame
    tracker spikes), capped at CONFIG['MAX_REALISTIC_SPEED_KMH'].
    """
    valid = [float(s) for s in speeds_kmh if math.isfinite(s) and s > 0.0]
    if not valid:
        return 0.0
    top_n = max(1, int(CONFIG["PEAK_SPEED_TOP_N"]))
    top_vals = sorted(valid, reverse=True)[:top_n]
    robust_kmh = float(statistics.median(top_vals))
    return min(float(CONFIG["MAX_REALISTIC_SPEED_KMH"]), max(0.0, robust_kmh))


def passes_jump_gate(
    prev_xy: Tuple[float, float],
    vx: float,
    vy: float,
    dt: float,
    cand_xy: Tuple[float, float],
    ball_radius: float,
    max_speed_px_s: Optional[float] = None,
    in_flight: bool = False,
) -> bool:
    """
    Reject tracker detections that teleport unrealistically far from the predicted
    position so a tracker glitch cannot jump across the goal line and trigger a
    false GOAL.
    """
    dt_clamped = max(1e-3, min(0.25, float(dt)))
    r = max(float(CONFIG["MIN_BALL_RADIUS_PX"]), float(ball_radius))
    pred_x = prev_xy[0] + vx * dt_clamped
    pred_y = prev_xy[1] + vy * dt_clamped

    step_px = math.hypot(cand_xy[0] - prev_xy[0], cand_xy[1] - prev_xy[1])
    pred_err_px = math.hypot(cand_xy[0] - pred_x, cand_xy[1] - pred_y)
    prev_speed = math.hypot(vx, vy)

    min_px = float(CONFIG["JUMP_GATE_MIN_PX"])
    radii_margin = float(CONFIG["JUMP_GATE_RADII_MARGIN"]) * r

    # 1. Hard physical single-frame step bound (cannot move faster than MAX_REALISTIC_SPEED_KMH)
    if max_speed_px_s is not None and max_speed_px_s > 0.0:
        abs_step_limit = max(
            min_px,
            max_speed_px_s * dt_clamped * float(CONFIG["JUMP_GATE_SPEED_SLACK"]) + radii_margin,
        )
    else:
        abs_step_limit = max(
            min_px,
            float(CONFIG["JUMP_GATE_FALLBACK_RADII_S"]) * r * dt_clamped + radii_margin,
        )
    if step_px > abs_step_limit:
        return False

    # 2. Trajectory-consistency bound once ball already has established velocity in flight
    if in_flight and prev_speed >= float(CONFIG["REST_HYSTERESIS_RADII_S"]) * r:
        pred_limit = max(
            min_px,
            radii_margin + prev_speed * dt_clamped * float(CONFIG["JUMP_GATE_VEL_FRAC"]),
        )
        if pred_err_px > pred_limit:
            return False

    return True


class KickTriggerDetector:
    """
    Camera-distance-independent arming and kick-launch detector.
    - Smooths speed over SPEED_SMOOTH_WINDOW frames and expresses speed in ball-radii/s.
    - Uses hysteresis (REST_SPEED_RADII_S enter / REST_HYSTERESIS_RADII_S exit) during
      the 1.0 s rest hold so tracker jitter at 30/60 FPS does not block arming.
    - Once armed, NEVER disarms on moderate speed readings; triggers a kick as soon as
      the ball moves >= KICK_DISPLACEMENT_RADII (~1.5) ball radii from its resting spot
      (or exceeds KICK_SPEED_RADII_S).
    """

    def __init__(self) -> None:
        self._speed_window: Deque[float] = deque(maxlen=max(1, int(CONFIG["SPEED_SMOOTH_WINDOW"])))
        self.rest_start: Optional[float] = None
        self.rest_anchor: Optional[Tuple[float, float]] = None
        self.is_armed: bool = False
        self.smoothed_speed_radii_s: float = 0.0

    def reset(self) -> None:
        self._speed_window.clear()
        self.rest_start = None
        self.rest_anchor = None
        self.is_armed = False
        self.smoothed_speed_radii_s = 0.0

    def update(
        self,
        x: float,
        y: float,
        radius: float,
        speed_px_s: float,
        timestamp: float,
    ) -> Tuple[str, float]:
        """
        Process one ball sample while in READY state.
        Returns (event, hold_elapsed_sec) where event is one of:
          - "KICK"    : ball launched -> transition READY -> TRACKING
          - "ARMED"   : ball is armed and waiting for kick
          - "HOLDING" : ball is resting and counting up toward REST_HOLD_SEC
          - "MOVING"  : ball moved before finishing rest hold
        """
        r = max(1.0, float(radius))
        speed_radii_s = max(0.0, float(speed_px_s)) / r
        self._speed_window.append(speed_radii_s)
        smooth_r_s = float(statistics.median(self._speed_window))
        self.smoothed_speed_radii_s = smooth_r_s

        kick_disp_px = float(CONFIG["KICK_DISPLACEMENT_RADII"]) * r
        kick_speed_r_s = float(CONFIG["KICK_SPEED_RADII_S"])
        rest_enter_r_s = float(CONFIG["REST_SPEED_RADII_S"])
        rest_exit_r_s = max(rest_enter_r_s, float(CONFIG["REST_HYSTERESIS_RADII_S"]))
        rest_hold_sec = float(CONFIG["REST_HOLD_SEC"])

        if self.is_armed:
            # Once armed, do NOT disarm on moderate speed readings.
            if self.rest_anchor is None:
                self.rest_anchor = (x, y)
            disp_px = math.hypot(x - self.rest_anchor[0], y - self.rest_anchor[1])
            if disp_px >= kick_disp_px or smooth_r_s >= kick_speed_r_s or speed_radii_s >= kick_speed_r_s * 1.35:
                return "KICK", rest_hold_sec
            return "ARMED", rest_hold_sec

        # Not armed yet: apply hysteresis so jitter spikes don't reset rest timer
        if self.rest_start is None:
            if smooth_r_s <= rest_enter_r_s:
                self.rest_start = timestamp
                self.rest_anchor = (x, y)
                return "HOLDING", 0.0
            return "MOVING", 0.0

        # Currently counting rest hold: reset only if exceeding hysteresis threshold or moved > kick_disp
        disp_px = (
            math.hypot(x - self.rest_anchor[0], y - self.rest_anchor[1])
            if self.rest_anchor is not None
            else 0.0
        )
        if smooth_r_s > rest_exit_r_s or disp_px >= kick_disp_px:
            self.rest_start = None
            self.rest_anchor = None
            return "MOVING", 0.0

        held = max(0.0, timestamp - self.rest_start)
        if held >= rest_hold_sec:
            self.is_armed = True
            self.rest_anchor = (x, y)
            return "ARMED", held
        return "HOLDING", held


# =============================================================================
# 2b. BallTracker — Downscaled CSRT + Colour Verification + Flight Corridor
# =============================================================================
class BallTracker:
    """
    Single-object tracker locked strictly to the ball clicked or boxed by the operator.
    - Runs tracking on a downscaled copy (e.g. 640x360) and scales coordinates back
      to full resolution for fast CPU performance.
    - Verifies every CSRT box against the learned ball colour model so CSRT cannot
      silently lock onto an empty background.
    - Once a kick starts (or on sudden launch dropout), searches along the predicted
      flight corridor using frame differencing + ball colour model to track 60+ km/h
      shots (2.5+ diameters/frame).
    - Preserves the operator's selected radius/box on SPACE re-initialisation and
      handles both white (hue-free) and red (hue wrap-around) balls.
    """

    def __init__(self) -> None:
        self.samples: Deque[BallSample] = deque(maxlen=CONFIG["TRAIL_MAX_SAMPLES"])
        self.tracker_mode: str = "None"
        self.initial_radius: float = float(CONFIG["BALL_INIT_RADIUS_PX"])
        self.is_initialized: bool = False
        self.is_lost: bool = False
        self.lost_frames: int = 0

        self._csrt = None
        self._csrt_needs_resync: bool = False
        self._roi_hist: Optional["np.ndarray"] = None
        self._use_sv_hist: bool = False
        self._hsv_ranges: List[Tuple["np.ndarray", "np.ndarray"]] = []
        self._smooth_radius: float = float(CONFIG["BALL_INIT_RADIUS_PX"])
        self._selected_radius: Optional[float] = None
        self._selected_box_size: Optional[Tuple[int, int]] = None
        self._prev_gray_small: Optional["np.ndarray"] = None
        self._vx: float = 0.0
        self._vy: float = 0.0

    @staticmethod
    def _downscale_frame(frame: "np.ndarray") -> Tuple["np.ndarray", float, float, float]:
        """Downscale frame to CONFIG tracking size; return (small, scale_x, scale_y, r_scale)."""
        full_h, full_w = frame.shape[:2]
        target_w = int(CONFIG["TRACK_WIDTH"])
        target_h = int(CONFIG["TRACK_HEIGHT"])
        if full_w <= target_w and full_h <= target_h:
            return frame, 1.0, 1.0, 1.0
        scale = min(target_w / float(full_w), target_h / float(full_h))
        tw = max(64, int(round(full_w * scale)))
        th = max(64, int(round(full_h * scale)))
        small = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        sx = full_w / float(tw)
        sy = full_h / float(th)
        return small, sx, sy, 0.5 * (sx + sy)

    def init(
        self,
        frame: "np.ndarray",
        click_x: int,
        click_y: int,
        timestamp: float,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        forced_radius: Optional[float] = None,
        forced_box_size: Optional[Tuple[int, int]] = None,
    ) -> bool:
        """Initialise tracker from either a single click, a dragged box, or preserved size."""
        full_h, full_w = frame.shape[:2]
        small, sx, sy, r_scale = self._downscale_frame(frame)
        sh, sw = small.shape[:2]

        if bbox is not None and bbox[2] >= 8 and bbox[3] >= 8:
            bx0 = max(0, min(full_w - 8, int(bbox[0])))
            by0 = max(0, min(full_h - 8, int(bbox[1])))
            bw = max(8, min(full_w - bx0, int(bbox[2])))
            bh = max(8, min(full_h - by0, int(bbox[3])))
            cx = int(round(bx0 + bw * 0.5))
            cy = int(round(by0 + bh * 0.5))
            self._selected_box_size = (bw, bh)
            forced_r_full = 0.25 * (bw + bh)
        elif forced_box_size is not None and forced_box_size[0] >= 8 and forced_box_size[1] >= 8:
            bw, bh = int(forced_box_size[0]), int(forced_box_size[1])
            cx = int(max(4, min(full_w - 5, click_x)))
            cy = int(max(4, min(full_h - 5, click_y)))
            bx0 = max(0, min(full_w - 8, int(round(cx - bw * 0.5))))
            by0 = max(0, min(full_h - 8, int(round(cy - bh * 0.5))))
            bw = max(8, min(full_w - bx0, bw))
            bh = max(8, min(full_h - by0, bh))
            self._selected_box_size = (bw, bh)
            forced_r_full = forced_radius if forced_radius is not None else 0.25 * (bw + bh)
        else:
            cx = int(max(4, min(full_w - 5, click_x)))
            cy = int(max(4, min(full_h - 5, click_y)))
            self._selected_box_size = None
            forced_r_full = forced_radius
            bx0 = by0 = bw = bh = 0

        cx_s = int(max(2, min(sw - 3, round(cx / sx))))
        cy_s = int(max(2, min(sh - 3, round(cy / sy))))
        forced_r_small = (forced_r_full / r_scale) if forced_r_full is not None else None
        patch_half_s = (
            max(4, min(18, int(round(min(bw / sx, bh / sy) * 0.35))))
            if self._selected_box_size is not None
            else max(5, min(16, int(round((forced_r_small or (CONFIG["BALL_INIT_RADIUS_PX"] / r_scale)) * 0.5))))
        )

        est_r_s, roi_hist, hsv_ranges = self._learn_ball_appearance(
            small, cx_s, cy_s, r_scale=r_scale, patch_radius=patch_half_s, forced_radius_small=forced_r_small
        )
        est_r_full = max(
            float(CONFIG["MIN_BALL_RADIUS_PX"]),
            min(float(CONFIG["MAX_BALL_RADIUS_PX"]), est_r_s * r_scale),
        )
        self._selected_radius = est_r_full

        if self._selected_box_size is not None:
            ix0 = max(0, min(sw - 8, int(round(bx0 / sx))))
            iy0 = max(0, min(sh - 8, int(round(by0 / sy))))
            ibw = max(8, min(sw - ix0, int(round(bw / sx))))
            ibh = max(8, min(sh - iy0, int(round(bh / sy))))
        else:
            ix0 = max(0, int(round(cx_s - est_r_s)))
            iy0 = max(0, int(round(cy_s - est_r_s)))
            ibw = min(sw - ix0, max(8, int(round(2.0 * est_r_s))))
            ibh = min(sh - iy0, max(8, int(round(2.0 * est_r_s))))
        init_box_s = (ix0, iy0, ibw, ibh)

        self.initial_radius = float(est_r_full)
        self._smooth_radius = float(est_r_full)
        self._roi_hist = roi_hist
        self._hsv_ranges = hsv_ranges
        self._prev_gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        self._csrt = self._create_csrt()
        if self._csrt is not None:
            try:
                if self._csrt.init(small, init_box_s) is False:
                    self._csrt = None
            except Exception:
                self._csrt = None
        self._csrt_needs_resync = False

        self.tracker_mode = "CSRT-Fast" if self._csrt is not None else "Corridor-HSV"
        self.samples.clear()
        self.lost_frames = 0
        self.is_lost = False
        self._vx = 0.0
        self._vy = 0.0
        self.is_initialized = True
        self.samples.append(BallSample(float(cx), float(cy), self.initial_radius, timestamp))
        return True

    def reinit_at_current(self, frame: "np.ndarray", timestamp: float) -> bool:
        """
        Re-initialise the tracker at the ball's current position (e.g. on SPACE)
        while preserving the operator's originally selected radius or drag box.
        """
        if not self.samples:
            return False
        last = self.samples[-1]
        return self.init(
            frame,
            int(round(last.x)),
            int(round(last.y)),
            timestamp,
            bbox=None,
            forced_radius=self._selected_radius if self._selected_radius is not None else self.initial_radius,
            forced_box_size=self._selected_box_size,
        )

    def _ball_colour_mask(self, hsv_img: "np.ndarray") -> "np.ndarray":
        """Apply single- or dual-range HSV mask (supports white hue-free & red wrap-around)."""
        if not self._hsv_ranges:
            return np.zeros(hsv_img.shape[:2], dtype=np.uint8)
        mask = cv2.inRange(hsv_img, self._hsv_ranges[0][0], self._hsv_ranges[0][1])
        for lo, hi in self._hsv_ranges[1:]:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv_img, lo, hi))
        return mask

    def _csrt_box_has_ball_colour(
        self, small: "np.ndarray", box_s: Tuple[float, float, float, float]
    ) -> bool:
        """Verify that CSRT's returned box actually contains enough ball-coloured pixels."""
        sh, sw = small.shape[:2]
        bx, by, bw, bh = box_s
        x1 = max(0, int(math.floor(bx)))
        y1 = max(0, int(math.floor(by)))
        x2 = min(sw, int(math.ceil(bx + bw)))
        y2 = min(sh, int(math.ceil(by + bh)))
        if (x2 - x1) < 4 or (y2 - y1) < 4:
            return False
        box_hsv = cv2.cvtColor(small[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        mask = self._ball_colour_mask(box_hsv)
        ratio = float(np.count_nonzero(mask)) / float(max(1, mask.size))
        return ratio >= float(CONFIG["CSRT_MIN_COLOUR_MATCH_RATIO"])

    def _resync_csrt_small(
        self, small: "np.ndarray", cx_full: float, cy_full: float, r_full: float, sx: float, sy: float, r_scale: float
    ) -> None:
        if self._csrt is None:
            return
        sh, sw = small.shape[:2]
        cx_s, cy_s = cx_full / sx, cy_full / sy
        if self._selected_box_size is not None:
            bw_s = max(8, int(round(self._selected_box_size[0] / sx)))
            bh_s = max(8, int(round(self._selected_box_size[1] / sy)))
        else:
            r_s = max(4.0, r_full / r_scale)
            bw_s = bh_s = max(8, int(round(2.0 * r_s)))
        rx0 = max(0, min(sw - 8, int(round(cx_s - bw_s * 0.5))))
        ry0 = max(0, min(sh - 8, int(round(cy_s - bh_s * 0.5))))
        rbw = min(sw - rx0, max(8, bw_s))
        rbh = min(sh - ry0, max(8, bh_s))
        new_csrt = self._create_csrt()
        if new_csrt is not None and rbw >= 8 and rbh >= 8:
            try:
                if new_csrt.init(small, (rx0, ry0, rbw, rbh)) is not False:
                    self._csrt = new_csrt
                    self._csrt_needs_resync = False
            except Exception:
                pass

    def update(
        self,
        frame: "np.ndarray",
        timestamp: float,
        in_flight: bool = False,
        max_speed_px_s: Optional[float] = None,
    ) -> Optional[BallSample]:
        """
        Track only the locked ball on a downscaled frame and scale back to full-res.
        - Validates CSRT output with colour matching and jump gate.
        - Uses motion + colour flight-corridor search for fast shots (60+ km/h).
        - Uses real dt in predictions and CamShift.
        """
        if not self.is_initialized:
            return None

        full_h, full_w = frame.shape[:2]
        small, sx, sy, r_scale = self._downscale_frame(frame)
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        prev = self.samples[-1] if self.samples else None
        dt = max(1e-3, min(0.15, timestamp - prev.timestamp)) if prev is not None else (1.0 / 30.0)
        speed_px_s = math.hypot(self._vx, self._vy)
        fast_flight = in_flight and speed_px_s >= float(CONFIG["FAST_FLIGHT_SPEED_RADII_S"]) * max(1.0, self._smooth_radius)

        det: Optional[Tuple[float, float, float]] = None
        used_corridor = False

        def _accept_candidate(cand: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
            if cand is None:
                return None
            cx_f, cy_f, r_f = cand
            if not (0.0 <= cx_f < full_w and 0.0 <= cy_f < full_h):
                return None
            if not (CONFIG["MIN_BALL_RADIUS_PX"] <= r_f <= CONFIG["MAX_BALL_RADIUS_PX"]):
                return None
            if prev is not None and not passes_jump_gate(
                (prev.x, prev.y),
                self._vx,
                self._vy,
                dt,
                (cx_f, cy_f),
                self._smooth_radius,
                max_speed_px_s=max_speed_px_s,
                in_flight=in_flight,
            ):
                return None
            return cand

        # 1. During fast flight, search the predicted motion+colour corridor FIRST
        if fast_flight and prev is not None:
            cand = self._search_flight_corridor(
                small, gray_small, dt, sx, sy, r_scale, max_speed_px_s=max_speed_px_s, in_flight=True
            )
            det = _accept_candidate(cand)
            if det is not None:
                used_corridor = True
                self._csrt_needs_resync = True

        # 2. Primary CSRT on downscaled frame (verified by ball colour & jump gate)
        if det is None and self._csrt is not None:
            if self._csrt_needs_resync and prev is not None:
                self._resync_csrt_small(small, prev.x, prev.y, self._smooth_radius, sx, sy, r_scale)
            try:
                ok, box = self._csrt.update(small)
            except Exception:
                ok, box = False, (0, 0, 0, 0)
            if ok:
                bx, by, bw, bh = [float(v) for v in box]
                if self._csrt_box_has_ball_colour(small, (bx, by, bw, bh)):
                    cx_f = (bx + bw * 0.5) * sx
                    cy_f = (by + bh * 0.5) * sy
                    r_f = 0.25 * (bw * sx + bh * sy)
                    det = _accept_candidate((cx_f, cy_f, r_f))

        # 3. Motion + colour flight/launch corridor fallback (catches fast kicks CSRT drops)
        if det is None and prev is not None and not fast_flight:
            cand = self._search_flight_corridor(
                small, gray_small, dt, sx, sy, r_scale, max_speed_px_s=max_speed_px_s, in_flight=in_flight
            )
            det = _accept_candidate(cand)
            if det is not None:
                used_corridor = True
                if not in_flight:
                    self._resync_csrt_small(small, det[0], det[1], det[2], sx, sy, r_scale)
                else:
                    self._csrt_needs_resync = True

        # 4. Local HSV-CamShift fallback using real dt
        if det is None and prev is not None:
            cand = self._update_hsv_camshift(small, dt, sx, sy, r_scale)
            det = _accept_candidate(cand)
            if det is not None and self._csrt is not None:
                if not in_flight:
                    self._resync_csrt_small(small, det[0], det[1], det[2], sx, sy, r_scale)
                else:
                    self._csrt_needs_resync = True

        self._prev_gray_small = gray_small

        # Valid measurement
        if det is not None:
            cx, cy, r_meas = det
            self.lost_frames = 0
            self.is_lost = False
            a = CONFIG["RADIUS_EMA_ALPHA"]
            self._smooth_radius = a * r_meas + (1.0 - a) * self._smooth_radius
            speed = self._update_velocity(cx, cy, timestamp)
            sample = BallSample(cx, cy, self._smooth_radius, timestamp, speed, predicted=False)
            self.samples.append(sample)
            if used_corridor and not in_flight and self._csrt is not None and self._csrt_needs_resync:
                self._resync_csrt_small(small, cx, cy, self._smooth_radius, sx, sy, r_scale)
            return sample

        # Tracking lost: coast on constant velocity briefly, then mark ball lost
        self.lost_frames += 1
        trigger = int(CONFIG["LOST_PREDICT_TRIGGER_FRAMES"])
        total_budget = trigger + int(CONFIG["LOST_PREDICT_WINDOW_FRAMES"])

        if self.lost_frames <= trigger and prev is not None:
            px = prev.x + self._vx * dt
            py = prev.y + self._vy * dt
            if -self._smooth_radius <= px <= full_w + self._smooth_radius and -self._smooth_radius <= py <= full_h + self._smooth_radius:
                sample = BallSample(px, py, self._smooth_radius, timestamp, math.hypot(self._vx, self._vy), predicted=True)
                self.samples.append(sample)
                return sample

        if trigger < self.lost_frames <= total_budget and prev is not None:
            self._vx *= CONFIG["PREDICT_VELOCITY_DAMPING"]
            self._vy *= CONFIG["PREDICT_VELOCITY_DAMPING"]
            px = prev.x + self._vx * dt
            py = prev.y + self._vy * dt
            if -self._smooth_radius <= px <= full_w + self._smooth_radius and -self._smooth_radius <= py <= full_h + self._smooth_radius:
                sample = BallSample(px, py, self._smooth_radius, timestamp, math.hypot(self._vx, self._vy), predicted=True)
                self.samples.append(sample)
                return sample

        self.is_lost = True
        return None

    @staticmethod
    def _create_csrt():
        if cv2 is None:
            return None
        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
            return cv2.legacy.TrackerCSRT_create()
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        return None

    def _learn_ball_appearance(
        self,
        small: "np.ndarray",
        cx_s: int,
        cy_s: int,
        r_scale: float,
        patch_radius: int = 8,
        forced_radius_small: Optional[float] = None,
    ) -> Tuple[float, "np.ndarray", List[Tuple["np.ndarray", "np.ndarray"]]]:
        sh, sw = small.shape[:2]
        r_p = max(4, patch_radius)
        patch_bgr = small[max(0, cy_s - r_p) : min(sh, cy_s + r_p + 1), max(0, cx_s - r_p) : min(sw, cx_s + r_p + 1)]
        if patch_bgr.size == 0:
            raise ValueError("Selected ball colour patch is empty; click inside the camera frame.")
        roi_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        if roi_hsv.size == 0:
            raise ValueError("Selected ball colour patch is empty; click inside the camera frame.")

        # Circular mean hue handles red balls right across the 0/179 wrap boundary
        h_vals = roi_hsv[:, :, 0].astype(np.float32) * (2.0 * math.pi / 180.0)
        mean_angle = math.atan2(float(np.mean(np.sin(h_vals))), float(np.mean(np.cos(h_vals))))
        med_h = (mean_angle * (180.0 / (2.0 * math.pi))) % 180.0
        med_s = float(np.median(roi_hsv[:, :, 1]))
        med_v = float(np.median(roi_hsv[:, :, 2]))

        is_white, raw_ranges = compute_hsv_ranges(med_h, med_s, med_v)
        self._use_sv_hist = is_white
        hsv_ranges = [
            (np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            for lo, hi in raw_ranges
        ]

        if self._use_sv_hist:
            roi_hist = cv2.calcHist([roi_hsv], [1, 2], None, [16, 16], [0, 256, 0, 256])
        else:
            roi_hist = cv2.calcHist([roi_hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
        cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

        min_r_s = float(CONFIG["MIN_BALL_RADIUS_PX"]) / r_scale
        max_r_s = float(CONFIG["MAX_BALL_RADIUS_PX"]) / r_scale

        if forced_radius_small is not None:
            est_r_s = max(min_r_s, min(max_r_s, float(forced_radius_small)))
            return est_r_s, roi_hist, hsv_ranges

        est_r_s = float(CONFIG["BALL_INIT_RADIUS_PX"]) / r_scale
        sr = max(20, int(round(60.0 / r_scale)))
        sx1, sy1, sx2, sy2 = max(0, cx_s - sr), max(0, cy_s - sr), min(sw, cx_s + sr), min(sh, cy_s + sr)
        search_hsv = cv2.cvtColor(small[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(search_hsv, hsv_ranges[0][0], hsv_ranges[0][1])
        for lo, hi in hsv_ranges[1:]:
            mask = cv2.bitwise_or(mask, cv2.inRange(search_hsv, lo, hi))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.pointPolygonTest(cnt, (cx_s - sx1, cy_s - sy1), False) >= 0:
                (_, _), rad = cv2.minEnclosingCircle(cnt)
                if min_r_s <= rad <= max_r_s * 0.75:
                    est_r_s = float(rad)
                break
        return est_r_s, roi_hist, hsv_ranges

    def _search_flight_corridor(
        self,
        small: "np.ndarray",
        gray_small: "np.ndarray",
        dt: float,
        sx: float,
        sy: float,
        r_scale: float,
        max_speed_px_s: Optional[float] = None,
        in_flight: bool = False,
    ) -> Optional[Tuple[float, float, float]]:
        """
        Search along the predicted flight path (or launch zone) combining frame
        differencing with the ball's colour mask. Tracks 60+ km/h balls moving
        2.5+ diameters per frame while ignoring static background and non-ball motion.
        """
        if self._prev_gray_small is None or self._prev_gray_small.shape != gray_small.shape or not self.samples:
            return None

        sh, sw = small.shape[:2]
        prev = self.samples[-1]
        prev_sx, prev_sy = prev.x / sx, prev.y / sy
        vx_s, vy_s = self._vx / sx, self._vy / sy
        r_s = max(3.0, self._smooth_radius / r_scale)
        speed_s = math.hypot(vx_s, vy_s)

        pred_sx = prev_sx + vx_s * dt
        pred_sy = prev_sy + vy_s * dt

        if speed_s >= float(CONFIG["FAST_FLIGHT_SPEED_RADII_S"]) * r_s:
            look = float(CONFIG["FLIGHT_CORRIDOR_LOOKAHEAD"])
            far_sx = prev_sx + vx_s * dt * look
            far_sy = prev_sy + vy_s * dt * look
            pad = max(14.0, float(CONFIG["FLIGHT_CORRIDOR_PAD_RADII"]) * r_s)
            rx1 = max(0, int(min(prev_sx, pred_sx, far_sx) - pad))
            ry1 = max(0, int(min(prev_sy, pred_sy, far_sy) - pad))
            rx2 = min(sw, int(max(prev_sx, pred_sx, far_sx) + pad))
            ry2 = min(sh, int(max(prev_sy, pred_sy, far_sy) + pad))
        else:
            rad = max(24.0, float(CONFIG["LAUNCH_SEARCH_RADII"]) * r_s + speed_s * dt * 1.4)
            rx1 = max(0, int(pred_sx - rad))
            ry1 = max(0, int(pred_sy - rad))
            rx2 = min(sw, int(pred_sx + rad))
            ry2 = min(sh, int(pred_sy + rad))

        if (rx2 - rx1) < 12 or (ry2 - ry1) < 12:
            return None

        diff = cv2.absdiff(gray_small[ry1:ry2, rx1:rx2], self._prev_gray_small[ry1:ry2, rx1:rx2])
        _, motion_mask = cv2.threshold(diff, int(CONFIG["MOTION_DIFF_THRESHOLD"]), 255, cv2.THRESH_BINARY)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        motion_mask = cv2.dilate(motion_mask, k3, iterations=1)

        roi_hsv = cv2.cvtColor(small[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
        colour_mask = self._ball_colour_mask(roi_hsv)
        combined = cv2.bitwise_and(motion_mask, colour_mask)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k3)

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_r_s = float(CONFIG["MIN_BALL_RADIUS_PX"]) / r_scale
        max_r_s = float(CONFIG["MAX_BALL_RADIUS_PX"]) / r_scale
        min_area = max(8.0, 0.22 * math.pi * (min_r_s ** 2))

        best: Optional[Tuple[float, float, float]] = None
        best_cost = float("inf")
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            (ccx, ccy), cr = cv2.minEnclosingCircle(cnt)
            if not (min_r_s * 0.70 <= cr <= max_r_s * 1.25):
                continue
            # Slightly relaxed circularity (0.22) allows motion-blurred fast balls while rejecting legs
            if (area / max(1.0, math.pi * cr * cr)) < 0.22:
                continue

            gx = (rx1 + ccx) * sx
            gy = (ry1 + ccy) * sy
            gr = max(
                float(CONFIG["MIN_BALL_RADIUS_PX"]),
                min(float(CONFIG["MAX_BALL_RADIUS_PX"]), float(cr) * r_scale),
            )
            if not passes_jump_gate(
                (prev.x, prev.y),
                self._vx,
                self._vy,
                dt,
                (gx, gy),
                self._smooth_radius,
                max_speed_px_s=max_speed_px_s,
                in_flight=in_flight,
            ):
                continue

            # Ignore tiny static jitter when searching for a moving ball
            if math.hypot(gx - prev.x, gy - prev.y) < max(3.0, 0.25 * self._smooth_radius):
                continue

            dist_pred = math.hypot((rx1 + ccx) - pred_sx, (ry1 + ccy) - pred_sy) * r_scale
            cost = dist_pred + abs(gr - self._smooth_radius) * 1.8
            if cost < best_cost:
                best_cost = cost
                best = (gx, gy, gr)

        return best

    def _update_hsv_camshift(
        self,
        small: "np.ndarray",
        dt: float,
        sx: float,
        sy: float,
        r_scale: float,
    ) -> Optional[Tuple[float, float, float]]:
        """Local-ROI HSV histogram + CamShift tracker using real frame dt."""
        if self._roi_hist is None or not self._hsv_ranges or not self.samples:
            return None

        sh, sw = small.shape[:2]
        prev = self.samples[-1]
        pred_x = (prev.x + self._vx * dt) / sx
        pred_y = (prev.y + self._vy * dt) / sy
        r_s = max(3.0, self._smooth_radius / r_scale)
        step_s = math.hypot(self._vx / sx, self._vy / sy) * dt

        pad = min(
            int(round(220.0 / r_scale)),
            int(round(CONFIG["CAMSHIFT_SEARCH_PADDING_PX"] / r_scale + r_s * 2.0 + step_s * 1.2)),
        )
        sx1, sy1 = max(0, int(pred_x - pad)), max(0, int(pred_y - pad))
        sx2, sy2 = min(sw, int(pred_x + pad)), min(sh, int(pred_y + pad))
        if sx2 - sx1 < 12 or sy2 - sy1 < 12:
            return None

        roi_hsv = cv2.cvtColor(small[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2HSV)
        mask = self._ball_colour_mask(roi_hsv)
        if self._use_sv_hist:
            backproj = cv2.calcBackProject([roi_hsv], [1, 2], self._roi_hist, [0, 256, 0, 256], 1)
        else:
            backproj = cv2.calcBackProject([roi_hsv], [0, 1], self._roi_hist, [0, 180, 0, 256], 1)

        combined = cv2.bitwise_and(backproj, mask)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined = cv2.morphologyEx(cv2.morphologyEx(combined, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

        win_r = max(6, int(round(r_s * 1.4)))
        wx = max(0, min((sx2 - sx1) - 8, int((pred_x - sx1) - win_r)))
        wy = max(0, min((sy2 - sy1) - 8, int((pred_y - sy1) - win_r)))
        ww, wh = min((sx2 - sx1) - wx, max(8, win_r * 2)), min((sy2 - sy1) - wy, max(8, win_r * 2))

        try:
            rot_rect, (nx, ny, nw, nh) = cv2.CamShift(
                combined, (wx, wy, ww, wh), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
            )
        except Exception:
            return None

        min_nz = max(8, int(round(18.0 / (r_scale * r_scale))))
        if nw < 4 or nh < 4 or int(np.count_nonzero(combined[ny : ny + nh, nx : nx + nw])) < min_nz:
            return None

        cs_cx_s, cs_cy_s = sx1 + rot_rect[0][0], sy1 + rot_rect[0][1]
        min_r_s = float(CONFIG["MIN_BALL_RADIUS_PX"]) / r_scale
        max_r_s = float(CONFIG["MAX_BALL_RADIUS_PX"]) / r_scale
        min_area = max(8.0, 25.0 / (r_scale * r_scale))

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: Optional[Tuple[float, float, float]] = None
        best_cost = float("inf")
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            (ccx, ccy), cr = cv2.minEnclosingCircle(cnt)
            if not (min_r_s <= cr <= max_r_s):
                continue
            if (area / max(1.0, math.pi * cr * cr)) < 0.28:  # Reject non-circular blobs (legs/shoes)
                continue
            gx_s, gy_s = sx1 + ccx, sy1 + ccy
            cost = math.hypot(gx_s - cs_cx_s, gy_s - cs_cy_s) + abs(cr - r_s) * 1.5
            if cost < best_cost:
                best_cost = cost
                best = (gx_s * sx, gy_s * sy, float(cr) * r_scale)

        if best is not None:
            return best
        r_est_full = max(
            float(CONFIG["MIN_BALL_RADIUS_PX"]),
            min(float(CONFIG["MAX_BALL_RADIUS_PX"]), 0.25 * (rot_rect[1][0] + rot_rect[1][1]) * r_scale),
        )
        return (float(cs_cx_s * sx), float(cs_cy_s * sy), float(r_est_full))

    def _update_velocity(self, x: float, y: float, timestamp: float) -> float:
        reals = [s for s in self.samples if not s.predicted]
        if not reals:
            return 0.0
        ref = reals[-2] if len(reals) >= 2 else reals[-1]
        dt = timestamp - ref.timestamp
        if dt <= 1e-4:
            return 0.0
        self._vx = (x - ref.x) / dt
        self._vy = (y - ref.y) / dt
        return math.hypot(self._vx, self._vy)


# =============================================================================
# 3. Cross-product intersection & GoalLineDetector
# =============================================================================
def cross_2d(ux: float, uy: float, vx: float, vy: float) -> float:
    """2D vector cross product (u x v)."""
    return ux * vy - uy * vx


def segment_intersects_rect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> Tuple[bool, Optional[Tuple[float, float]], Optional[float]]:
    """
    Liang-Barsky segment-vs-axis-aligned-quad intersection for P1->P2.
    Returns (intersects, entry_xy, s_enter) where s_enter in [0, 1] is the earliest
    parameter along P1->P2 inside [x_min, x_max] x [y_min, y_max].
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    s_min = 0.0
    s_max = 1.0
    for p, q in (
        (-dx, p1[0] - x_min),
        (dx, x_max - p1[0]),
        (-dy, p1[1] - y_min),
        (dy, y_max - p1[1]),
    ):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return False, None, None
        else:
            r = q / p
            if p < 0.0:
                if r > s_min:
                    s_min = r
            else:
                if r < s_max:
                    s_max = r
            if s_min > s_max:
                return False, None, None
    if 0.0 <= s_min <= s_max <= 1.0:
        return True, (p1[0] + s_min * dx, p1[1] + s_min * dy), s_min
    return False, None, None


def _solve_linear_system(matrix: List[List[float]], values: List[float]) -> List[float]:
    """Solve a small dense system with pivoting; used for four-point homographies."""
    rows = [list(row) + [float(value)] for row, value in zip(matrix, values)]
    size = len(rows)
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(rows[row][col]))
        if abs(rows[pivot][col]) < 1e-12:
            raise ValueError("Post boxes do not define a usable goal-plane homography.")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [value / scale for value in rows[col]]
        for row in range(size):
            if row == col:
                continue
            factor = rows[row][col]
            rows[row] = [
                rows[row][idx] - factor * rows[col][idx]
                for idx in range(size + 1)
            ]
    return [rows[row][-1] for row in range(size)]


def _homography_from_four_points(
    source: List[Tuple[float, float]],
    target: List[Tuple[float, float]],
) -> Tuple[Tuple[float, ...], ...]:
    rows: List[List[float]] = []
    values: List[float] = []
    for (x, y), (u, v) in zip(source, target):
        rows.extend([
            [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y],
            [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y],
        ])
        values.extend((u, v))
    h = _solve_linear_system(rows, values)
    return (
        (h[0], h[1], h[2]),
        (h[3], h[4], h[5]),
        (h[6], h[7], 1.0),
    )


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm3(a: Tuple[float, float, float]) -> float:
    return math.sqrt(_dot3(a, a))


def _cross3(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


class GoalLineDetector:
    """
    Fits a metric goal plane from the two post boxes, measured post separation, and
    calibrated pinhole intrinsics. Ball depth comes from apparent radius. The explicit
    legacy image mode exists only for the historical built-in 2D regression checks.
    """

    def __init__(
        self,
        box1: Tuple[float, float, float, float],
        box2: Tuple[float, float, float, float],
        frame_size: Optional[Tuple[int, int]] = None,
        goal_width_m: Optional[float] = None,
        camera_intrinsics: Optional[Tuple[float, float, float, float]] = None,
        ball_diameter_m: Optional[float] = None,
        layout: str = "auto",
        legacy_image_mode: bool = False,
    ) -> None:
        fw = int(frame_size[0]) if frame_size is not None else int(CONFIG["CAMERA_WIDTH"])
        fh = int(frame_size[1]) if frame_size is not None else int(CONFIG["CAMERA_HEIGHT"])
        if fw <= 0 or fh <= 0:
            raise ValueError("Reference frame size must be positive.")
        if goal_width_m is None or not math.isfinite(float(goal_width_m)) or float(goal_width_m) <= 0.0:
            raise ValueError("--goal-width must be a finite value greater than zero.")
        if ball_diameter_m is None and (
            not legacy_image_mode or camera_intrinsics is not None
        ):
            raise ValueError("--ball-diameter-m is required for radius-based 3D depth estimation.")
        if ball_diameter_m is not None and (
            not math.isfinite(float(ball_diameter_m)) or float(ball_diameter_m) <= 0.0
        ):
            raise ValueError("--ball-diameter-m must be a finite value greater than zero.")
        if layout not in ("auto", "behind", "reversed"):
            raise ValueError("--layout must be auto, behind, or reversed.")
        if camera_intrinsics is None and not legacy_image_mode:
            raise ValueError(
                "Calibrated camera intrinsics are required; do not infer 3D crossings from image positions alone."
            )

        b1 = (float(box1[0]), float(box1[1]), float(box1[2]), float(box1[3]))
        b2 = (float(box2[0]), float(box2[1]), float(box2[2]), float(box2[3]))
        if b1[2] <= 0.0 or b1[3] <= 0.0 or b2[2] <= 0.0 or b2[3] <= 0.0:
            raise ValueError("Post boxes must have positive width and height.")

        # Sort by horizontal centre so left_box is always on the left
        if (b1[0] + 0.5 * b1[2]) <= (b2[0] + 0.5 * b2[2]):
            left_px, right_px = b1, b2
        else:
            left_px, right_px = b2, b1

        self._norm_left = (left_px[0] / fw, left_px[1] / fh, left_px[2] / fw, left_px[3] / fh)
        self._norm_right = (right_px[0] / fw, right_px[1] / fh, right_px[2] / fw, right_px[3] / fh)
        self.goal_width_m = float(goal_width_m)
        self.ball_radius_m = 0.5 * float(ball_diameter_m) if ball_diameter_m is not None else 0.0
        self.layout = layout
        self.legacy_image_mode = legacy_image_mode
        self._intrinsics_norm: Optional[Tuple[float, float, float, float]] = None
        self.fx = self.fy = self.cx = self.cy = 0.0
        if camera_intrinsics is not None:
            fx, fy, cx, cy = (float(value) for value in camera_intrinsics)
            if not all(math.isfinite(value) for value in (fx, fy, cx, cy)) or fx <= 0.0 or fy <= 0.0:
                raise ValueError("Camera intrinsics must be finite, with positive focal lengths.")
            self._intrinsics_norm = (fx / fw, fy / fh, cx / fw, cy / fh)
        self.kicker_side_sign: float = 1.0
        self.last_debug_info: Optional[Dict[str, Any]] = None
        self.goal_height_m = 0.0
        self._plane_r1: Optional[Tuple[float, float, float]] = None
        self._plane_r2: Optional[Tuple[float, float, float]] = None
        self._plane_normal: Optional[Tuple[float, float, float]] = None
        self._plane_translation: Optional[Tuple[float, float, float]] = None

        self._ref_frame_size: Tuple[int, int] = (0, 0)
        self._apply_frame_size(fw, fh)

    def _apply_frame_size(self, fw: int, fh: int) -> None:
        self._ref_frame_size = (fw, fh)
        lx, ly, lw, lh = (
            self._norm_left[0] * fw,
            self._norm_left[1] * fh,
            self._norm_left[2] * fw,
            self._norm_left[3] * fh,
        )
        rx, ry, rw, rh = (
            self._norm_right[0] * fw,
            self._norm_right[1] * fh,
            self._norm_right[2] * fw,
            self._norm_right[3] * fh,
        )
        self.left_box = (lx, ly, lw, lh)
        self.right_box = (rx, ry, rw, rh)

        # The calibrated path uses post centre-lines. The legacy, uncalibrated
        # self-test path retains its former inner-edge image rectangle.
        if self.legacy_image_mode:
            self.x_left, self.x_right = lx + lw, rx
        else:
            self.x_left = lx + 0.5 * lw
            self.x_right = rx + 0.5 * rw
        self.y_top = min(ly, ry)
        self.y_bottom = max(ly + lh, ry + rh)

        self.gap_width_px = abs(self.x_right - self.x_left)
        if self.gap_width_px <= 1.0:
            raise ValueError("Post boxes must have distinct horizontal centres.")
        self.gap_height_px = max(10.0, self.y_bottom - self.y_top)

        y_mid = 0.5 * (self.y_top + self.y_bottom)
        self.line_a = (self.x_left, y_mid)
        self.line_b = (self.x_right, y_mid)
        self.ab_x = self.x_right - self.x_left
        self.ab_y = 0.0
        self.line_len_px = self.gap_width_px
        self.quad_points: Tuple[Tuple[float, float], ...] = (
            (
                (lx + lw, self.y_top) if self.legacy_image_mode
                else (lx + 0.5 * lw, ly)
            ),
            (
                (rx, self.y_top) if self.legacy_image_mode
                else (rx + 0.5 * rw, ry)
            ),
            (
                (rx, self.y_bottom) if self.legacy_image_mode
                else (rx + 0.5 * rw, ry + rh)
            ),
            (
                (lx + lw, self.y_bottom) if self.legacy_image_mode
                else (lx + 0.5 * lw, ly + lh)
            ),
        )

        speed_gap_px = self.gap_width_px
        if not self.legacy_image_mode:
            measured_inner_gap = rx - (lx + lw)
            if measured_inner_gap > 1.0:
                speed_gap_px = measured_inner_gap
        self.metres_per_pixel = self.goal_width_m / speed_gap_px
        if self._intrinsics_norm is not None:
            self.fx, self.fy, self.cx, self.cy = (
                self._intrinsics_norm[0] * fw,
                self._intrinsics_norm[1] * fh,
                self._intrinsics_norm[2] * fw,
                self._intrinsics_norm[3] * fh,
            )
            self._fit_goal_plane(lx + 0.5 * lw, ly, lx + 0.5 * lw, ly + lh,
                                 rx + 0.5 * rw, ry, rx + 0.5 * rw, ry + rh)

    def rescale_if_needed(self, frame_w: int, frame_h: int) -> None:
        if frame_w > 0 and frame_h > 0 and (frame_w, frame_h) != self._ref_frame_size:
            previous_size = self._ref_frame_size
            previous_intrinsics = (self.fx, self.fy, self.cx, self.cy)
            previous_geometry = (
                self._plane_r1, self._plane_r2, self._plane_normal,
                self._plane_translation, self.goal_height_m,
            )
            try:
                self._apply_frame_size(frame_w, frame_h)
            except (ValueError, ZeroDivisionError) as exc:
                self._apply_frame_size(*previous_size)
                self.fx, self.fy, self.cx, self.cy = previous_intrinsics
                (
                    self._plane_r1, self._plane_r2, self._plane_normal,
                    self._plane_translation, self.goal_height_m,
                ) = previous_geometry
                print(f"[Warning] Frame rescale skipped; retaining prior goal calibration ({exc}).")

    def _fit_goal_plane(
        self,
        lx_top_x: float, lx_top_y: float, lx_bottom_x: float, lx_bottom_y: float,
        rx_top_x: float, rx_top_y: float, rx_bottom_x: float, rx_bottom_y: float,
    ) -> None:
        image_points = [
            (lx_bottom_x, lx_bottom_y), (rx_bottom_x, rx_bottom_y),
            (rx_top_x, rx_top_y), (lx_top_x, lx_top_y),
        ]
        plane_points = [(0.0, 0.0), (self.goal_width_m, 0.0), (self.goal_width_m, 1.0), (0.0, 1.0)]
        h = _homography_from_four_points(plane_points, image_points)
        # K^-1 H; its columns describe the two goal-plane axes and translation.
        normalized: List[Tuple[float, float, float]] = []
        for col in range(3):
            image_h = (h[0][col], h[1][col], h[2][col])
            normalized.append((
                (image_h[0] - self.cx * image_h[2]) / self.fx,
                (image_h[1] - self.cy * image_h[2]) / self.fy,
                image_h[2],
            ))
        a, b, c = normalized
        if c[2] < 0.0:
            a, b, c = tuple(-v for v in a), tuple(-v for v in b), tuple(-v for v in c)
        na, nb = _norm3(a), _norm3(b)
        if na <= 1e-12 or nb <= 1e-12:
            raise ValueError("Post boxes and camera intrinsics do not define a usable goal plane.")
        r1 = tuple(v / na for v in a)
        r2 = tuple(v / nb for v in b)
        orthogonality = abs(_dot3(r1, r2))
        if orthogonality > float(CONFIG["POST_BOX_EDGE_TOLERANCE_FRAC"]):
            raise ValueError(
                "Post boxes disagree with the calibrated camera geometry. Recheck the boxes and intrinsics."
            )
        normal = _cross3(r1, r2)
        normal_norm = _norm3(normal)
        if normal_norm <= 1e-12:
            raise ValueError("Post boxes do not define two distinct goal-plane axes.")
        normal = tuple(v / normal_norm for v in normal)
        self.goal_height_m = nb / na
        self._plane_r1 = r1
        self._plane_r2 = r2
        self._plane_normal = normal
        self._plane_translation = tuple(v / na for v in c)

    def _plane_coordinates(
        self, pt: Tuple[float, float], radius_px: float
    ) -> Optional[Tuple[float, float, float]]:
        if not all(math.isfinite(float(v)) for v in (*pt, radius_px)) or radius_px <= 0.0:
            return None
        if self._plane_r1 is None or self._plane_r2 is None or self._plane_normal is None:
            return None
        observed_radius = max(
            float(CONFIG["MIN_BALL_RADIUS_PX"]),
            min(float(CONFIG["MAX_BALL_RADIUS_PX"]), float(radius_px)),
        )
        focal = math.sqrt(self.fx * self.fy)
        depth = focal * self.ball_radius_m / observed_radius
        depth = max(
            float(CONFIG["MIN_GOAL_PLANE_DEPTH_M"]),
            min(float(CONFIG["MAX_GOAL_PLANE_DEPTH_M"]), depth),
        )
        camera_point = (
            (pt[0] - self.cx) * depth / self.fx,
            (pt[1] - self.cy) * depth / self.fy,
            depth,
        )
        assert self._plane_translation is not None
        relative = tuple(camera_point[i] - self._plane_translation[i] for i in range(3))
        return (
            _dot3(relative, self._plane_r1),
            _dot3(relative, self._plane_r2),
            _dot3(relative, self._plane_normal),
        )

    def point_in_quad(self, pt: Tuple[float, float]) -> bool:
        return (self.x_left <= pt[0] <= self.x_right) and (self.y_top <= pt[1] <= self.y_bottom)

    def signed_distance_from_line(self, pt: Tuple[float, float]) -> float:
        """Signed distance (px) from goal plane: >0 kicker side, 0 on plane, <0 behind goal."""
        c = cross_2d(self.ab_x, self.ab_y, pt[0] - self.line_a[0], pt[1] - self.line_a[1])
        return self.kicker_side_sign * (c / self.line_len_px)

    def project_t(self, pt: Tuple[float, float]) -> float:
        """Normalized horizontal position u along gap (0.0 = left inner edge, 1.0 = right inner edge)."""
        return (pt[0] - self.x_left) / self.gap_width_px

    def set_kicker_side_from_point(
        self, ball_start: Tuple[float, float], radius_px: float = 20.0
    ) -> None:
        if self._plane_normal is not None:
            coords = self._plane_coordinates(ball_start, radius_px)
            if coords is None or abs(coords[2]) <= float(CONFIG["PLANE_CROSSING_EPSILON_M"]):
                raise ValueError(
                    "Cannot infer the kicker side from this ball position; select the stationary ball farther from the goal plane."
                )
            self.kicker_side_sign = 1.0 if coords[2] > 0.0 else -1.0
            return
        c = cross_2d(self.ab_x, self.ab_y, ball_start[0] - self.line_a[0], ball_start[1] - self.line_a[1])
        self.kicker_side_sign = 1.0 if c >= 0.0 else -1.0

    def px_speed_to_kmh(self, speed_px_s: float) -> float:
        return speed_px_s * self.metres_per_pixel * 3.6

    def kmh_to_px_speed(self, speed_kmh: float) -> float:
        return float(speed_kmh) / max(1e-9, self.metres_per_pixel * 3.6)

    def _record_debug(
        self,
        verdict: str,
        reason: str,
        entry_pt: Optional[Tuple[float, float]],
        u_val: Optional[float],
    ) -> None:
        self.last_debug_info = {
            "verdict": verdict,
            "reason": reason,
            "entry_point": entry_pt,
            "u": u_val,
            "layout": self.layout,
            "goal_height_m": self.goal_height_m if self._plane_normal is not None else None,
        }

    def check_crossing(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        radius_at_p2: float = 20.0,
        initial_radius: float = 20.0,
        radius_at_p1: Optional[float] = None,
    ) -> Optional[CrossingResult]:
        """
        Test whether real ball segment P1->P2 enters the gap quad in the forward
        direction (kicker side -> toward goal), or crosses the goal plane wide/over.
        """
        if not all(math.isfinite(float(v)) for v in (*p1, *p2, radius_at_p2, initial_radius)):
            self._record_debug("MISS", "Non-finite ball coordinates ignored", None, None)
            return None

        if self._plane_normal is not None:
            r1 = initial_radius if radius_at_p1 is None else radius_at_p1
            plane1 = self._plane_coordinates(p1, r1)
            plane2 = self._plane_coordinates(p2, radius_at_p2)
            if plane1 is None or plane2 is None:
                self._record_debug("MISS", "Invalid ball radius or plane projection", None, None)
                return None
            d1 = self.kicker_side_sign * plane1[2]
            d2 = self.kicker_side_sign * plane2[2]
            delta = d1 - d2
            if d1 <= float(CONFIG["PLANE_CROSSING_EPSILON_M"]) or d2 > 0.0 or delta <= 1e-12:
                return None
            fraction = max(0.0, min(1.0, d1 / delta))
            goal_x = plane1[0] + fraction * (plane2[0] - plane1[0])
            goal_y = plane1[1] + fraction * (plane2[1] - plane1[1])
            crossing_pt = (
                p1[0] + fraction * (p2[0] - p1[0]),
                p1[1] + fraction * (p2[1] - p1[1]),
            )
            u_val = goal_x / self.goal_width_m
            if goal_y < 0.0 or goal_y > self.goal_height_m:
                self._record_debug("OVER", "Crossed outside the vertical post span", crossing_pt, u_val)
                return CrossingResult("OVER", crossing_pt, u_val, "Outside post height")
            if 0.0 <= goal_x <= self.goal_width_m:
                u_clamped = max(0.0, min(1.0, u_val))
                label = self._describe_goal_spot(u_clamped, radius_at_p2, initial_radius)
                self._record_debug("GOAL", f"Crossed goal plane ({label})", crossing_pt, u_clamped)
                return CrossingResult("GOAL", crossing_pt, u_clamped, label)
            self._record_debug("WIDE", "Crossed goal plane outside posts", crossing_pt, u_val)
            return CrossingResult("WIDE", crossing_pt, u_val, "Wide of post")

        sd1 = self.signed_distance_from_line(p1)
        sd2 = self.signed_distance_from_line(p2)
        delta_sd = sd1 - sd2

        # Direction gate: must move forward from kicker side toward goal
        if delta_sd <= 1e-6:
            return None

        # 1. Segment-vs-gap-quad test (prevents tunneling on fast shots)
        if not self.point_in_quad(p1):
            hit, entry_pt, _ = segment_intersects_rect(
                p1, p2, self.x_left, self.x_right, self.y_top, self.y_bottom
            )
            if hit and entry_pt is not None:
                u_clamped = max(0.0, min(1.0, self.project_t(entry_pt)))
                label = self._describe_goal_spot(u_clamped, radius_at_p2, initial_radius)
                self._record_debug("GOAL", f"Entered gap quad ({label})", entry_pt, u_clamped)
                return CrossingResult("GOAL", entry_pt, u_clamped, label)

        # 2. Above cone/post tops: enters horizontal gap above y_top while moving forward
        if not (self.x_left <= p1[0] <= self.x_right and p1[1] < self.y_top):
            hit_over, over_pt, _ = segment_intersects_rect(
                p1, p2, self.x_left, self.x_right, -1e9, self.y_top - 1e-6
            )
            if hit_over and over_pt is not None:
                u_over = max(0.0, min(1.0, self.project_t(over_pt)))
                self._record_debug("OVER", "Above quad top", over_pt, u_over)
                return CrossingResult("OVER", over_pt, u_over, "Over the bar")

        # 3. Crosses the goal plane outside the gap's horizontal extent -> WIDE
        if sd1 >= 0.0 and sd2 <= 0.0:
            frac = max(0.0, min(1.0, sd1 / delta_sd))
            ix = p1[0] + frac * (p2[0] - p1[0])
            iy = p1[1] + frac * (p2[1] - p1[1])
            u_wide = self.project_t((ix, iy))
            if iy < self.y_top:
                self._record_debug("OVER", "Crossed goal plane above quad top", (ix, iy), u_wide)
                return CrossingResult("OVER", (ix, iy), u_wide, "Over the bar")
            self._record_debug("WIDE", "Crossed goal plane outside posts", (ix, iy), u_wide)
            return CrossingResult("WIDE", (ix, iy), u_wide, "Wide of post")

        return None

    def check_timeout_or_occlusion(
        self,
        samples: List[BallSample],
        initial_radius: float,
        timed_out: bool,
    ) -> Optional[CrossingResult]:
        """Resolve timeout/occlusion without inventing calibrated plane crossings."""
        reals = [s for s in samples if not s.predicted]
        reals = [
            s for s in reals
            if all(math.isfinite(float(v)) for v in (s.x, s.y, s.radius, s.timestamp))
        ]
        if self._plane_normal is not None:
            if timed_out:
                self._record_debug("MISS", "Timed out without a measured plane crossing", None, None)
                return CrossingResult("MISS", None, None, "Off target")
            return None
        if len(reals) >= 2:
            p_prev, p_last = reals[-2], reals[-1]
            sd_prev = self.signed_distance_from_line((p_prev.x, p_prev.y))
            sd_last = self.signed_distance_from_line((p_last.x, p_last.y))
            delta_sd = sd_prev - sd_last
            occ_dist = float(CONFIG["NET_OCCLUSION_HEIGHT_FRAC"]) * self.gap_height_px

            if (not timed_out) and delta_sd > 1e-3 and abs(sd_last) <= occ_dist:
                frac = sd_prev / delta_sd
                px = p_prev.x + frac * (p_last.x - p_prev.x)
                py = p_prev.y + frac * (p_last.y - p_prev.y)
                u = self.project_t((px, py))
                if 0.0 <= u <= 1.0 and self.y_top <= py <= self.y_bottom:
                    uc = max(0.0, min(1.0, u))
                    label = self._describe_goal_spot(uc, p_last.radius, initial_radius)
                    self._record_debug("GOAL", f"Net occlusion ({label})", (px, py), uc)
                    return CrossingResult("GOAL", (px, py), uc, label)

        if timed_out:
            self._record_debug("MISS", "Timed out before reaching goal area", None, None)
            return CrossingResult("MISS", None, None, "Off target")
        return None

    def _describe_goal_spot(
        self, t: float, radius_now: float, initial_radius: float
    ) -> str:
        """Placement wording along the goal line: Left corner / Centre / Right corner."""
        _ = (radius_now, initial_radius)
        left_max = float(CONFIG["GOAL_LEFT_CORNER_MAX_T"])
        right_min = float(CONFIG["GOAL_RIGHT_CORNER_MIN_T"])
        if t <= left_max:
            return "Left corner"
        if t >= right_min:
            return "Right corner"
        return "Centre"


# =============================================================================
# 4. Scoring, Speed Words, Tips, Daily Rank & Hype Result Screen
# =============================================================================
def get_speed_word(speed_kmh: float) -> str:
    """Map shot speed (km/h) to a visitor-friendly speed band word from CONFIG."""
    speed = max(0.0, float(speed_kmh))
    for upper_edge, label in CONFIG["SPEED_BANDS"]:
        if speed < float(upper_edge):
            return str(label)
    return str(CONFIG["SPEED_BAND_TOP_WORD"])


def get_rank_title(score: int, verdict: Optional[str] = None) -> str:
    """
    Visitor title for the result screen.
    - GOAL (or verdict omitted for backward compatibility): score-based titles.
    - WIDE: CONFIG['TITLE_WIDE'] ('SO CLOSE').
    - MISS: CONFIG['TITLE_MISS'] ('TRY AGAIN').
    """
    if verdict == "WIDE":
        return str(CONFIG["TITLE_WIDE"])
    if verdict == "MISS":
        return str(CONFIG["TITLE_MISS"])
    if score >= 90:
        return "LEGEND"
    if score >= 75:
        return "STRIKER"
    if score >= 55:
        return "RISING STAR"
    if score >= 35:
        return "WEEKEND PLAYER"
    return "KEEP PRACTISING"


def select_result_tip(
    verdict: str,
    power_score: float,
    accuracy_score: float,
) -> str:
    """Select one short coaching tip from CONFIG['RESULT_TIPS'] based on outcome & sub-scores."""
    tips_map = {str(k): str(v) for k, v in CONFIG["RESULT_TIPS"]}
    if verdict == "WIDE":
        return tips_map.get("WIDE", "")
    if verdict == "MISS":
        return tips_map.get("MISS", "")
    # GOAL rules
    high_thresh = float(CONFIG["TIP_HIGH_SCORE_THRESHOLD"])
    if power_score >= high_thresh and accuracy_score >= high_thresh:
        return tips_map.get("GOAL_BOTH_HIGH", "")
    # Ties go to Power
    if power_score <= accuracy_score:
        return tips_map.get("GOAL_POWER", "")
    return tips_map.get("GOAL_ACCURACY", "")


def load_today_scores(csv_path: str) -> List[int]:
    """
    Read today's logged kick scores from results.csv.
    Handles missing, empty, corrupt, or locked files cleanly by returning [].
    """
    if not csv_path or not os.path.isfile(csv_path):
        return []
    today_prefix = datetime.now().strftime("%Y-%m-%d")
    scores: List[int] = []
    try:
        with open(csv_path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return []
            for row in reader:
                if not isinstance(row, dict):
                    continue
                ts = str(row.get("time") or row.get("timestamp") or "").strip()
                if ts.startswith(today_prefix):
                    try:
                        val = int(round(float(row.get("score", ""))))
                        scores.append(val)
                    except (TypeError, ValueError):
                        pass
    except (OSError, csv.Error, UnicodeDecodeError):
        return []
    return scores


def load_best_score_today(csv_path: str) -> int:
    """Read today's highest recorded score from results.csv if it exists."""
    return max(load_today_scores(csv_path), default=0)


def compute_rank_today(current_score: int, all_scores_today: List[int]) -> Tuple[int, int]:
    """
    Compute (rank_1_based, total_kicks_today) for current_score among all_scores_today
    (which includes the current kick). Falls back safely if the list is empty.
    """
    valid = [int(s) for s in all_scores_today]
    if not valid:
        return (1, 1)
    higher = sum(1 for s in valid if s > int(current_score))
    return (higher + 1, len(valid))


class ResultPanel:
    """Computes 0-100 scores with sub-scores, draws hype overlay, saves CSV + snapshot."""

    @staticmethod
    def compute_score_breakdown(
        result: str,
        speed_kmh: float,
        t_along_line: Optional[float],
    ) -> ScoreBreakdown:
        """
        Compute final 0-100 score plus its Outcome, Power, and Accuracy sub-scores (0-100 each).
        All weights & thresholds live in CONFIG. A MISS always stays strictly below 40.
        """
        # 1. Outcome sub-score
        if result == "GOAL":
            outcome_sub = float(CONFIG["SCORE_OUTCOME_GOAL"])
        elif result in ("WIDE", "OVER"):
            outcome_sub = float(CONFIG["SCORE_OUTCOME_WIDE_OVER"])
        else:
            outcome_sub = float(CONFIG["SCORE_OUTCOME_MISS"])

        # 2. Power sub-score (linear min -> pro km/h, capped 0..100)
        min_s = float(CONFIG["SCORE_MIN_SPEED_KMH"])
        pro_s = max(min_s + 1.0, float(CONFIG["SCORE_PRO_SPEED_KMH"]))
        power_norm = max(0.0, min(1.0, (speed_kmh - min_s) / (pro_s - min_s)))
        power_sub = 100.0 * power_norm

        # 3. Accuracy sub-score (corners score highest, dead centre scores lowest, miss = 0)
        if result == "GOAL" and t_along_line is not None:
            t_clamped = max(0.0, min(1.0, float(t_along_line)))
            corner_closeness = abs(t_clamped - 0.5) * 2.0  # 0.0 at dead centre, 1.0 at corners
            lo = float(CONFIG["SCORE_ACCURACY_CENTRE_MIN"])
            hi = float(CONFIG["SCORE_ACCURACY_CORNER_MAX"])
            accuracy_sub = lo + corner_closeness * (hi - lo)
        elif result in ("WIDE", "OVER") and t_along_line is not None:
            overshoot = max(0.0, float(t_along_line) - 1.0) if float(t_along_line) > 1.0 else max(0.0, -float(t_along_line))
            accuracy_sub = float(CONFIG["SCORE_ACCURACY_CLOSE_MAX"]) * max(0.0, 1.0 - min(1.0, overshoot / 0.6))
        else:
            accuracy_sub = 0.0

        w_out = float(CONFIG["WEIGHT_OUTCOME"])
        w_pow = float(CONFIG["WEIGHT_POWER"])
        w_acc = float(CONFIG["WEIGHT_ACCURACY"])
        total_w = max(1e-6, w_out + w_pow + w_acc)

        final_score = int(round((w_out * outcome_sub + w_pow * power_sub + w_acc * accuracy_sub) / total_w))
        final_score = max(0, min(100, final_score))
        if result == "MISS":
            final_score = min(final_score, int(CONFIG["SCORE_MISS_MAX_FINAL"]))
        return ScoreBreakdown(final_score, outcome_sub, power_sub, accuracy_sub)

    @staticmethod
    def compute_score(
        result: str,
        speed_kmh: float,
        t_along_line: Optional[float],
        return_breakdown: bool = False,
    ) -> Union[int, ScoreBreakdown]:
        """
        Backward-compatible score entry point.
        - Default (return_breakdown=False): returns final integer score (0..100).
        - return_breakdown=True: returns ScoreBreakdown(final, outcome, power, accuracy).
        """
        breakdown = ResultPanel.compute_score_breakdown(result, speed_kmh, t_along_line)
        if return_breakdown:
            return breakdown
        return breakdown.final

    @staticmethod
    def draw_trail_and_crossing(
        frame: "np.ndarray",
        trail: List[Tuple[float, float]],
        crossing_point: Optional[Tuple[float, float]],
        verdict: Optional[str] = None,
    ) -> None:
        if len(trail) >= 2:
            n = len(trail)
            for i in range(1, n):
                f = i / max(1, n - 1)
                col = (int(40 + 180 * f), int(200 + 55 * f), int(255 * (1.0 - f)))
                cv2.line(
                    frame,
                    (int(round(trail[i - 1][0])), int(round(trail[i - 1][1]))),
                    (int(round(trail[i][0])), int(round(trail[i][1]))),
                    col, 4, cv2.LINE_AA,
                )
        if crossing_point is not None:
            cx, cy = int(round(crossing_point[0])), int(round(crossing_point[1]))
            col = (0, 240, 100) if verdict == "GOAL" else (0, 175, 255) if verdict == "WIDE" else (60, 60, 245)
            cv2.circle(frame, (cx, cy), 14, col, 3, cv2.LINE_AA)
            cv2.drawMarker(frame, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)

    @staticmethod
    def draw_hype_overlay(
        base_frame: "np.ndarray",
        record: PenaltyRecord,
        best_today: int,
        elapsed_sec: float,
        goal_line: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
        goal_quad: Optional[Tuple[Tuple[float, float], ...]] = None,
        for_snapshot: bool = False,
    ) -> "np.ndarray":
        """Render the full-frame, 3-metre-readable hype result overlay."""
        canvas = base_frame.copy()
        h, w = canvas.shape[:2]

        # Subtle backdrop dim so ball trail & crossing marker stand out clearly
        dim = canvas.copy()
        dim[:] = (10, 14, 22)
        cv2.addWeighted(dim, 0.35, canvas, 0.65, 0, canvas)

        if goal_quad is not None and len(goal_quad) == 4:
            qpts = np.array([[int(round(px)), int(round(py))] for px, py in goal_quad], dtype=np.int32)
            q_ov = canvas.copy()
            cv2.fillPoly(q_ov, [qpts], (0, 200, 90))
            cv2.addWeighted(q_ov, 0.20, canvas, 0.80, 0, canvas)
            cv2.polylines(canvas, [qpts], True, (0, 235, 110), 2, cv2.LINE_AA)
        elif goal_line is not None:
            ga = (int(round(goal_line[0][0])), int(round(goal_line[0][1])))
            gb = (int(round(goal_line[1][0])), int(round(goal_line[1][1])))
            cv2.line(canvas, ga, gb, (0, 235, 110), 3, cv2.LINE_AA)

        ResultPanel.draw_trail_and_crossing(canvas, record.trail, record.crossing_point, record.result)

        # Headline & colour scheme (visitor-facing outcomes: GOAL, WIDE, MISS only)
        if record.result == "GOAL":
            headline = "GOAL!"
            accent = (60, 240, 105)
        elif record.result == "WIDE":
            headline = "SO CLOSE!"
            accent = (0, 175, 255)
        else:
            headline = "MISSED!"
            accent = (70, 75, 255)

        # Border flash / pulse for GOAL during the 6-second hype window
        if record.result == "GOAL" and (for_snapshot or elapsed_sec <= CONFIG["RESULT_OVERLAY_DURATION_SEC"]):
            pulse = 1.0 if for_snapshot else (0.5 + 0.5 * math.sin(elapsed_sec * 2.0 * math.pi * CONFIG["GOAL_FLASH_HZ"]))
            border_col = (
                int(40 + 180 * pulse),
                245,
                int(80 + 175 * pulse),
            )
            cv2.rectangle(canvas, (6, 6), (w - 7, h - 7), border_col, 14)

        # Count-up score animation over ~1.5 s
        is_final_score = for_snapshot or elapsed_sec >= CONFIG["SCORE_COUNTUP_SEC"]
        if is_final_score:
            shown_score = record.score
        else:
            frac = max(0.0, min(1.0, elapsed_sec / max(0.1, float(CONFIG["SCORE_COUNTUP_SEC"]))))
            eased = 1.0 - (1.0 - frac) ** 2
            shown_score = int(round(record.score * eased))

        # Big readable typography proportioned to frame height + compact breakdown/tip rows
        s_factor = max(0.65, min(1.3, h / 720.0))
        _draw_centered_box_text(canvas, headline, int(h * 0.19), 2.7 * s_factor, accent, max(4, int(6 * s_factor)), pad_x=40, pad_y=18)
        _draw_centered_box_text(canvas, f"{shown_score} / 100", int(h * 0.39), 3.0 * s_factor, (255, 255, 255), max(4, int(7 * s_factor)), pad_x=44, pad_y=18)

        # Sub-score breakdown row right under the score
        breakdown_txt = (
            f"Result: {int(round(record.outcome_score))}   |   "
            f"Power: {int(round(record.power_score))}   |   "
            f"Placement: {int(round(record.accuracy_score))}"
        )
        _draw_centered_box_text(
            canvas,
            breakdown_txt,
            int(h * 0.49),
            0.66 * s_factor,
            (215, 226, 238),
            max(1, int(2 * s_factor)),
            pad_x=20,
            pad_y=7,
            font=cv2.FONT_HERSHEY_SIMPLEX,
        )

        _draw_centered_box_text(canvas, record.rank_title, int(h * 0.60), 1.38 * s_factor, accent, max(2, int(4 * s_factor)), pad_x=30, pad_y=12)
        _draw_centered_box_text(canvas, record.detail_line, int(h * 0.71), 0.92 * s_factor, (235, 240, 246), max(2, int(2 * s_factor)), pad_x=24, pad_y=10)

        # Optional daily rank (GOAL only, when SHOW_RANK_TODAY is True) + wrapped coaching tip
        show_rank = bool(CONFIG["SHOW_RANK_TODAY"]) and record.result == "GOAL" and bool(record.rank_today_text)
        if show_rank:
            _draw_centered_box_text(
                canvas,
                record.rank_today_text,
                int(h * 0.79),
                0.62 * s_factor,
                (255, 230, 110),
                max(1, int(2 * s_factor)),
                pad_x=18,
                pad_y=6,
                font=cv2.FONT_HERSHEY_SIMPLEX,
            )
            tip_y = int(h * 0.86)
        else:
            tip_y = int(h * 0.82)

        if record.tip_line:
            _draw_centered_wrapped_box_text(
                canvas,
                record.tip_line,
                tip_y,
                0.58 * s_factor,
                (225, 236, 248),
                1,
                pad_x=18,
                pad_y=6,
                font=cv2.FONT_HERSHEY_SIMPLEX,
                max_lines=2,
            )

        # Today's best score in top-right corner
        best_txt = f"BEST TODAY: {best_today} / 100"
        (bw, bh), _ = cv2.getTextSize(best_txt, cv2.FONT_HERSHEY_DUPLEX, 0.72 * s_factor, 2)
        bx1 = max(12, w - bw - 42)
        by1 = 18
        overlay = canvas.copy()
        cv2.rectangle(overlay, (bx1, by1), (w - 18, by1 + bh + 22), (12, 16, 24), -1)
        cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)
        cv2.rectangle(canvas, (bx1, by1), (w - 18, by1 + bh + 22), (245, 200, 60), 2)
        _draw_text(canvas, best_txt, (bx1 + 12, by1 + bh + 10), 0.72 * s_factor, (255, 230, 110), 2, font=cv2.FONT_HERSHEY_DUPLEX)

        # Operator prompt at bottom
        if not for_snapshot:
            _draw_centered_box_text(
                canvas,
                "Press [N] for next visitor   |   [B] Redo ball   |   [G] Redo goal",
                int(h * 0.95),
                0.60 * s_factor,
                (200, 212, 224),
                1,
                pad_x=20,
                pad_y=7,
                font=cv2.FONT_HERSHEY_SIMPLEX,
            )
        return canvas

    @staticmethod
    def save_outputs(record: PenaltyRecord, snapshot_frame: "np.ndarray") -> Tuple[str, Optional[str]]:
        csv_path = CONFIG["RESULTS_CSV_PATH"]
        snap_path: Optional[str] = None
        try:
            exists = os.path.isfile(csv_path)
            with open(csv_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                if not exists:
                    writer.writerow(["time", "result", "speed_kmh", "score"])
                writer.writerow([
                    record.timestamp_iso,
                    record.result,
                    f"{record.speed_kmh:.1f}",
                    record.score,
                ])
        except OSError as exc:
            print(f"[Warning] Could not write {csv_path}: {exc}")

        try:
            os.makedirs(CONFIG["SNAPSHOT_DIR"], exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            snap_path = os.path.join(CONFIG["SNAPSHOT_DIR"], f"kick_{stamp}_{record.result.lower()}.png")
            written = cv2.imwrite(snap_path, snapshot_frame)
            if not written:
                print(f"[Warning] Could not save snapshot: cv2.imwrite returned False for {snap_path}")
                snap_path = None
        except Exception as exc:
            print(f"[Warning] Could not save snapshot: {exc}")
            snap_path = None
        return csv_path, snap_path


# =============================================================================
# 5. KickStateMachine — SETUP_GOAL -> SETUP_BALL -> READY -> TRACKING -> RESULT
# =============================================================================
class KickStateMachine:
    """Manages setup clicks, hysteresis rest arming, single-kick tracking, and latched results."""

    STATE_SETUP_GOAL = "SETUP_GOAL"
    STATE_SETUP_BALL = "SETUP_BALL"
    STATE_READY = "READY"
    STATE_TRACKING = "TRACKING"
    STATE_RESULT = "RESULT"

    def __init__(
        self,
        goal_width_m: float,
        pose_worker: Optional[object] = None,
        camera_intrinsics: Optional[Tuple[float, float, float, float]] = None,
        ball_diameter_m: Optional[float] = None,
        layout: str = "auto",
    ) -> None:
        self.goal_width_m = goal_width_m
        self.camera_intrinsics = camera_intrinsics
        self.ball_diameter_m = ball_diameter_m
        self.layout = layout
        self.state = self.STATE_SETUP_GOAL
        self.post_boxes: List[Tuple[int, int, int, int]] = []
        self._post_drag_start: Optional[Tuple[int, int]] = None
        self._post_drag_curr: Optional[Tuple[int, int]] = None
        self.goal_detector: Optional[GoalLineDetector] = None
        self.ball_tracker = BallTracker()
        self.debug_mode: bool = True

        # Optional decoupled YOLOv8n-pose worker (loaded once at startup)
        self._pose_worker: Optional[object] = pose_worker
        self._latest_pose: Optional[object] = None
        self._kick_pose: Optional[object] = None
        self._pose_frame_idx: int = 0

        self._ball_drag_start: Optional[Tuple[int, int]] = None
        self._ball_drag_curr: Optional[Tuple[int, int]] = None

        self._kick_trigger = KickTriggerDetector()
        self._kick_start: Optional[float] = None
        self._kick_speeds_px_s: List[float] = []
        self._kick_trail: List[Tuple[float, float]] = []
        self._last_real_pt: Optional[Tuple[float, float]] = None
        self._last_real_radius: Optional[float] = None
        self._last_sample: Optional[BallSample] = None
        self.result_record: Optional[PenaltyRecord] = None
        self._result_base_frame: Optional["np.ndarray"] = None
        self._result_timestamp: float = 0.0
        self._today_scores: List[int] = load_today_scores(CONFIG["RESULTS_CSV_PATH"])
        self.best_today_score: int = max(self._today_scores, default=0)
        self.status_hint = "Drag a box around post/cone 1, then post/cone 2"

    def recover_from_error(self) -> None:
        """Reset transient kick state after an unexpected runtime error while keeping setup if possible."""
        self._post_drag_start = None
        self._post_drag_curr = None
        self._ball_drag_start = None
        self._ball_drag_curr = None
        self._kick_trigger.reset()
        self._kick_start = None
        self._kick_speeds_px_s = []
        self._kick_trail = []
        self._last_real_pt = None
        self._last_real_radius = None
        self._kick_pose = None
        self.result_record = None
        self._result_base_frame = None
        if self.goal_detector is None:
            self.post_boxes.clear()
            self.state = self.STATE_SETUP_GOAL
            self.status_hint = "Recovered from error. Drag a box around post/cone 1, then post/cone 2."
        elif self.ball_tracker.is_initialized and not self.ball_tracker.is_lost:
            self.state = self.STATE_READY
            self.status_hint = "Recovered from error. Hold ball still for 1.0 s to arm..."
        else:
            self.state = self.STATE_SETUP_BALL
            self.status_hint = "Recovered from error. Click on the ball (or press [B])."

    def handle_click(self, x: int, y: int, frame: Optional["np.ndarray"], timestamp: float) -> None:
        """Single-click entry point for GUI frontends (goal posts first, then ball)."""
        if frame is None:
            return
        if self.state == self.STATE_SETUP_GOAL:
            self.on_mouse(cv2.EVENT_LBUTTONDOWN, int(x), int(y), frame, timestamp)
            return
        can_pick_ball = (
            self.state == self.STATE_SETUP_BALL
            or (self.state == self.STATE_READY and self.ball_tracker.is_lost)
        )
        if not can_pick_ball:
            return
        self.ball_tracker.init(frame, int(x), int(y), timestamp, bbox=None)
        self._last_sample = self.ball_tracker.samples[-1] if self.ball_tracker.samples else None
        if self.goal_detector is not None and self.ball_tracker.samples:
            s0 = self.ball_tracker.samples[-1]
            self.goal_detector.set_kicker_side_from_point((s0.x, s0.y), s0.radius)
        if self.state == self.STATE_READY:
            self._kick_trigger.reset()
            self.status_hint = "Ball re-locked. Hold ball still for 1.0 s to arm..."
        else:
            self.status_hint = f"Ball locked ({self.ball_tracker.tracker_mode}). Click Start / Arm Kick."

    def arm_kick(self, frame: Optional["np.ndarray"], timestamp: float) -> None:
        """Arm the one-kick detector (same action as pressing [SPACE])."""
        self.on_key(ord(" "), frame, timestamp)

    def next_visitor(self) -> None:
        """Clear previous kick & ball while keeping goalposts (same action as pressing [N])."""
        self.on_key(ord("n"), None, time.perf_counter())

    def reset_ball(self) -> None:
        """Clear ball selection & result while keeping goalposts (same action as pressing [B])."""
        self.on_key(ord("b"), None, time.perf_counter())

    def reset_all(self) -> None:
        """Clear goalposts, ball, and result (same action as pressing [G])."""
        self.on_key(ord("g"), None, time.perf_counter())

    def on_mouse(self, event: int, x: int, y: int, frame: Optional["np.ndarray"], timestamp: float) -> None:
        if frame is None:
            return

        if self.state == self.STATE_SETUP_GOAL:
            if event == cv2.EVENT_LBUTTONDOWN:
                self._post_drag_start = (x, y)
                self._post_drag_curr = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and self._post_drag_start is not None:
                self._post_drag_curr = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and self._post_drag_start is not None:
                sx, sy = self._post_drag_start
                self._post_drag_start = None
                self._post_drag_curr = None
                dx, dy = abs(x - sx), abs(y - sy)
                min_px = int(CONFIG["POST_MIN_BOX_PX"])
                if dx < min_px or dy < min_px:
                    self.status_hint = f"Box too small. Drag a box around post/cone {len(self.post_boxes) + 1}."
                    return
                self.post_boxes.append((min(sx, x), min(sy, y), dx, dy))
                if len(self.post_boxes) == 1:
                    self.status_hint = "Drag a box around post/cone 2"
                else:
                    fh, fw = frame.shape[:2]
                    try:
                        self.goal_detector = GoalLineDetector(
                            self.post_boxes[0],
                            self.post_boxes[1],
                            frame_size=(fw, fh),
                            goal_width_m=self.goal_width_m,
                            camera_intrinsics=self.camera_intrinsics,
                            ball_diameter_m=self.ball_diameter_m,
                            layout=self.layout,
                        )
                        self.state = self.STATE_SETUP_BALL
                        self.status_hint = (
                            f"Goal plane calibrated ({self.layout} layout). "
                            "Click the stationary ball; auto infers the approach side from its position and movement."
                        )
                    except ValueError as exc:
                        self.post_boxes.clear()
                        self.goal_detector = None
                        self.state = self.STATE_SETUP_GOAL
                        self.status_hint = str(exc)
            return

        # Allow clicking/dragging ball during SETUP_BALL, or directly when ball is lost in READY
        can_pick_ball = (
            self.state == self.STATE_SETUP_BALL
            or (self.state == self.STATE_READY and self.ball_tracker.is_lost)
        )
        if not can_pick_ball:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self._ball_drag_start = (x, y)
            self._ball_drag_curr = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self._ball_drag_start is not None:
            self._ball_drag_curr = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self._ball_drag_start is not None:
            sx, sy = self._ball_drag_start
            self._ball_drag_start = None
            self._ball_drag_curr = None
            dx, dy = abs(x - sx), abs(y - sy)
            bbox = (min(sx, x), min(sy, y), dx, dy) if (dx >= 10 and dy >= 10) else None

            self.ball_tracker.init(frame, x, y, timestamp, bbox=bbox)
            self._last_sample = self.ball_tracker.samples[-1] if self.ball_tracker.samples else None
            side_error: Optional[str] = None
            if self.goal_detector is not None and self.ball_tracker.samples:
                s0 = self.ball_tracker.samples[-1]
                try:
                    self.goal_detector.set_kicker_side_from_point((s0.x, s0.y), s0.radius)
                except ValueError as exc:
                    side_error = str(exc)

            if side_error is not None:
                self.status_hint = side_error
                return
            if self.state == self.STATE_READY:
                self._kick_trigger.reset()
                self.status_hint = "Ball re-locked. Hold ball still for 1.0 s to arm..."
            else:
                self.status_hint = (
                    f"Ball locked ({self.ball_tracker.tracker_mode}). "
                    "Approach direction is inferred from its first confirmed movement; press [SPACE] to arm."
                )

    def on_key(self, key: int, frame: Optional["np.ndarray"], timestamp: float) -> None:
        key_char = chr(key).lower() if 0 <= key < 128 else ""
        if key_char == "d":
            self.debug_mode = not self.debug_mode
        elif key_char == "g":
            self.post_boxes.clear()
            self._post_drag_start = None
            self._post_drag_curr = None
            self.goal_detector = None
            self.result_record = None
            self._result_base_frame = None
            self._kick_pose = None
            self._ball_drag_start = None
            self._ball_drag_curr = None
            self._last_real_pt = None
            self._last_real_radius = None
            self._kick_trigger.reset()
            self.state = self.STATE_SETUP_GOAL
            self.status_hint = "Drag a box around post/cone 1, then post/cone 2"
        elif key_char == "b":
            self.ball_tracker = BallTracker()
            self._last_sample = None
            self._last_real_pt = None
            self._last_real_radius = None
            self.result_record = None
            self._result_base_frame = None
            self._kick_pose = None
            self._ball_drag_start = None
            self._ball_drag_curr = None
            self._kick_trigger.reset()
            if self.goal_detector is None:
                self.state = self.STATE_SETUP_GOAL
                self.status_hint = "Drag a box around post/cone 1, then post/cone 2"
            else:
                self.state = self.STATE_SETUP_BALL
                self.status_hint = "Click on the ball (or drag a small box around it)"
        elif key_char == "n":
            self.result_record = None
            self._result_base_frame = None
            self._kick_pose = None
            self._kick_trigger.reset()
            self._kick_start = None
            self._kick_speeds_px_s = []
            self._kick_trail = []
            self._last_real_pt = None
            self._last_sample = None
            if self.goal_detector is None:
                self.state = self.STATE_SETUP_GOAL
                self.status_hint = "Drag a box around post/cone 1, then post/cone 2"
            else:
                self.ball_tracker = BallTracker()
                self.state = self.STATE_SETUP_BALL
                self.status_hint = "Next visitor: Click on the ball, then press [SPACE]"
        elif key_char == " ":
            if self.goal_detector is None:
                self.status_hint = "Select the goal first: drag a box around post/cone 1, then post/cone 2."
            elif not self.ball_tracker.is_initialized or self.ball_tracker.is_lost:
                self.status_hint = "Click on the ball first before pressing [SPACE]."
            elif self.state in (self.STATE_SETUP_BALL, self.STATE_READY):
                if frame is not None and self.ball_tracker.samples:
                    # Keep the originally selected radius or drag box instead of re-estimating
                    self.ball_tracker.reinit_at_current(frame, timestamp)
                    if self.ball_tracker.samples:
                        last = self.ball_tracker.samples[-1]
                        self._last_sample = last
                        self.goal_detector.rescale_if_needed(frame.shape[1], frame.shape[0])
                        self.goal_detector.set_kicker_side_from_point((last.x, last.y), last.radius)
                self._kick_trigger.reset()
                self._kick_start = None
                self._kick_pose = None
                self._kick_speeds_px_s = []
                self._kick_trail = []
                self._last_real_pt = None
                self._last_real_radius = None
                self.state = self.STATE_READY
                self.status_hint = "Hold ball still for 1.0 s to arm..."

    def render_result(self, now: float) -> Optional["np.ndarray"]:
        """Render the animated hype result screen without re-running tracking."""
        if self.state != self.STATE_RESULT or self.result_record is None or self._result_base_frame is None:
            return None
        elapsed = max(0.0, now - self._result_timestamp)
        goal_quad = (
            self.goal_detector.quad_points
            if (self.goal_detector is not None and self.debug_mode)
            else None
        )
        return ResultPanel.draw_hype_overlay(
            self._result_base_frame,
            self.result_record,
            self.best_today_score,
            elapsed,
            goal_quad=goal_quad,
            for_snapshot=False,
        )

    def render_frame_overlay(self, frame: "np.ndarray", now: float) -> "np.ndarray":
        """Redraw UI overlays on an already-processed frame (used when no new camera frame arrived)."""
        res_img = self.render_result(now)
        if res_img is not None:
            return res_img
        return self._compose_live_display(frame, self._last_sample)

    def update(self, frame: "np.ndarray", timestamp: float) -> "np.ndarray":
        # Latch first result and ignore everything until operator presses 'n'
        res_img = self.render_result(timestamp)
        if res_img is not None:
            return res_img

        if self.goal_detector is not None and frame is not None:
            self.goal_detector.rescale_if_needed(frame.shape[1], frame.shape[0])

        sample: Optional[BallSample] = None
        if self.state in (self.STATE_SETUP_BALL, self.STATE_READY, self.STATE_TRACKING) and self.ball_tracker.is_initialized:
            max_speed_px_s = (
                self.goal_detector.kmh_to_px_speed(float(CONFIG["MAX_REALISTIC_SPEED_KMH"]))
                if self.goal_detector is not None
                else None
            )
            sample = self.ball_tracker.update(
                frame,
                timestamp,
                in_flight=(self.state == self.STATE_TRACKING),
                max_speed_px_s=max_speed_px_s,
            )
        self._last_sample = sample

        # Decoupled live YOLOv8n-pose update (non-blocking; graceful if unavailable or no person)
        if self._pose_worker is not None:
            try:
                self._pose_frame_idx += 1
                ball_xy = (sample.x, sample.y) if sample is not None else None
                self._pose_worker.submit(frame, self._pose_frame_idx, timestamp, ball_seed_xy=ball_xy)
                self._latest_pose = self._pose_worker.get_latest_pose()
            except Exception:
                self._latest_pose = None

        if self.state == self.STATE_SETUP_BALL and self.ball_tracker.is_initialized and self.ball_tracker.is_lost:
            self.status_hint = "Ball lost, click the ball again"

        if self.state == self.STATE_READY:
            self._handle_ready(frame, sample, timestamp)
        elif self.state == self.STATE_TRACKING:
            self._handle_tracking(frame, sample, timestamp)

        # If kick just latched into RESULT, render immediately
        res_img = self.render_result(timestamp)
        if res_img is not None:
            return res_img

        return self._compose_live_display(frame, sample)

    def _compose_live_display(self, frame: "np.ndarray", sample: Optional[BallSample]) -> "np.ndarray":
        display = frame.copy()

        # Overlay live pose skeleton if a person was detected (never blocks or crashes if None)
        if self._latest_pose is not None:
            try:
                from pose_analyser import draw_pose_skeleton

                draw_pose_skeleton(
                    display,
                    self._latest_pose,
                    conf_threshold=float(CONFIG["POSE_CONF_THRESHOLD"]),
                )
            except Exception:
                pass

        # Draw goal line during setup or when debug overlay is active
        if self.debug_mode or self.state == self.STATE_SETUP_GOAL:
            self._draw_goal_overlay(display)

        # Live drag box preview while selecting ball
        if self._ball_drag_start is not None and self._ball_drag_curr is not None:
            cv2.rectangle(display, self._ball_drag_start, self._ball_drag_curr, (0, 235, 130), 2)

        # Tracked ball & trail overlay (shown in SETUP_BALL or whenever Debug is ON)
        show_ball_debug = self.debug_mode or self.state == self.STATE_SETUP_BALL
        if show_ball_debug and sample is not None:
            col = (0, 215, 255) if sample.predicted else (50, 235, 110)
            pt = (int(round(sample.x)), int(round(sample.y)))
            cv2.circle(display, pt, max(6, int(round(sample.radius))), col, 2, cv2.LINE_AA)
            cv2.circle(display, pt, 4, col, -1)
            if self.debug_mode:
                _draw_text(display, f"({pt[0]}, {pt[1]})", (pt[0] + 12, max(24, pt[1] - 10)), 0.50, col, 1)

        if self.debug_mode and self.state == self.STATE_TRACKING and len(self._kick_trail) >= 2:
            ResultPanel.draw_trail_and_crossing(display, self._kick_trail, None)

        # Clear prominent banner if tracking is lost
        if self.ball_tracker.is_initialized and self.ball_tracker.is_lost and self.state in (self.STATE_SETUP_BALL, self.STATE_READY):
            _draw_centered_box_text(display, "Ball lost, click the ball again", int(display.shape[0] * 0.16), 0.95, (80, 110, 255), 2)

        # Today's best score badge in corner
        if self.best_today_score > 0:
            h, w = display.shape[:2]
            best_txt = f"BEST TODAY: {self.best_today_score} / 100"
            (bw, bh), _ = cv2.getTextSize(best_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            bx1 = max(12, w - bw - 30)
            overlay = display.copy()
            cv2.rectangle(overlay, (bx1, 12), (w - 12, 22 + bh + 10), (15, 19, 26), -1)
            cv2.addWeighted(overlay, 0.78, display, 0.22, 0, display)
            _draw_text(display, best_txt, (bx1 + 10, 18 + bh), 0.58, (255, 230, 110), 2)

        self._draw_status_bar(display)
        return display

    def _handle_ready(self, frame: "np.ndarray", sample: Optional[BallSample], timestamp: float) -> None:
        if sample is None or self.ball_tracker.is_lost:
            self._kick_trigger.reset()
            self.status_hint = "Ball lost, click the ball again (or press [B])"
            return

        event, held = self._kick_trigger.update(
            sample.x, sample.y, sample.radius, sample.speed_px_s, timestamp
        )
        if event == "HOLDING":
            self.status_hint = f"Hold ball still ({held:.1f} / {CONFIG['REST_HOLD_SEC']:.1f} s)..."
        elif event == "ARMED":
            self.status_hint = "ARMED! Visitor may take ONE penalty kick now."
        elif event == "KICK":
            self.state = self.STATE_TRACKING
            self._kick_start = timestamp
            self._kick_pose = self._latest_pose
            self._kick_speeds_px_s = []
            if not sample.predicted and sample.speed_px_s > 0.0:
                self._kick_speeds_px_s.append(sample.speed_px_s)
            prev_pts: List[Tuple[float, float]] = []
            if self._kick_trigger.rest_anchor is not None:
                prev_pts.append(self._kick_trigger.rest_anchor)
            real_samples = [s for s in self.ball_tracker.samples if not s.predicted]
            for s in real_samples[-2:]:
                pt = (s.x, s.y)
                if not prev_pts or math.hypot(pt[0] - prev_pts[-1][0], pt[1] - prev_pts[-1][1]) > 1.0:
                    prev_pts.append(pt)
            self._kick_trail = prev_pts if prev_pts else ([(sample.x, sample.y)] if not sample.predicted else [])
            self._last_real_pt = (sample.x, sample.y) if not sample.predicted else (prev_pts[-1] if prev_pts else None)
            self._last_real_radius = sample.radius if not sample.predicted else None
            self.status_hint = "TRACKING KICK..."
            if self.goal_detector is not None and not sample.predicted and len(prev_pts) >= 2:
                previous = real_samples[-2] if len(real_samples) >= 2 else None
                crossing = self.goal_detector.check_crossing(
                    prev_pts[-2],
                    prev_pts[-1],
                    sample.radius,
                    self.ball_tracker.initial_radius,
                    radius_at_p1=previous.radius if previous is not None else self.ball_tracker.initial_radius,
                )
                if crossing is not None:
                    self._latch_result(frame, crossing, timestamp)
        else:
            self.status_hint = "Ball moved before settling. Keep ball still for 1.0 s..."

    def _handle_tracking(self, frame: "np.ndarray", sample: Optional[BallSample], timestamp: float) -> None:
        if self.goal_detector is None:
            self.state = self.STATE_SETUP_GOAL
            self.status_hint = "Goal not set. Drag a box around post/cone 1, then post/cone 2."
            return

        if sample is not None:
            self._kick_trail.append((sample.x, sample.y))
            if not sample.predicted:
                if sample.speed_px_s > 0.0:
                    self._kick_speeds_px_s.append(sample.speed_px_s)
                curr_real = (sample.x, sample.y)
                if self._last_real_pt is not None:
                    crossing = self.goal_detector.check_crossing(
                        self._last_real_pt,
                        curr_real,
                        sample.radius,
                        self.ball_tracker.initial_radius,
                        radius_at_p1=self._last_real_radius,
                    )
                    if crossing is not None:
                        self._last_real_pt = curr_real
                        self._last_real_radius = sample.radius
                        self._latch_result(frame, crossing, timestamp)
                        return
                self._last_real_pt = curr_real
                self._last_real_radius = sample.radius

        if self.ball_tracker.is_lost:
            occ = self.goal_detector.check_timeout_or_occlusion(
                list(self.ball_tracker.samples),
                self.ball_tracker.initial_radius,
                timed_out=False,
            )
            if occ is not None:
                self._latch_result(frame, occ, timestamp)
                return

        if self._kick_start is not None and (timestamp - self._kick_start) >= CONFIG["KICK_TIMEOUT_SEC"]:
            timeout_res = self.goal_detector.check_timeout_or_occlusion(
                list(self.ball_tracker.samples),
                self.ball_tracker.initial_radius,
                timed_out=True,
            )
            if timeout_res is None:
                timeout_res = CrossingResult("MISS", None, None, "Off target")
            self._latch_result(frame, timeout_res, timestamp)

    def _latch_result(self, frame: "np.ndarray", crossing: CrossingResult, timestamp: float) -> None:
        if self.goal_detector is None:
            self.state = self.STATE_SETUP_GOAL
            self.status_hint = "Goal not set. Drag a box around post/cone 1, then post/cone 2."
            return

        # Visitor-facing outcomes are strictly GOAL, WIDE, and MISS (never OVER)
        verdict = "WIDE" if crossing.verdict == "OVER" else crossing.verdict
        detail_label = "Wide of post" if crossing.verdict == "OVER" else crossing.detail_label

        speeds_kmh = [self.goal_detector.px_speed_to_kmh(v) for v in self._kick_speeds_px_s]
        speed_kmh = compute_robust_peak_speed_kmh(speeds_kmh)
        breakdown = ResultPanel.compute_score_breakdown(verdict, speed_kmh, crossing.t_along_line)
        score = breakdown.final
        rank = get_rank_title(score, verdict=verdict)
        speed_word = get_speed_word(speed_kmh)
        detail = f"{speed_kmh:.0f} km/h - {speed_word} | {detail_label}"
        tip_line = select_result_tip(verdict, breakdown.power, breakdown.accuracy)

        # Compute today's rank including this kick (shown on GOAL only when SHOW_RANK_TODAY=True)
        rank_today_text = ""
        if verdict == "GOAL" and bool(CONFIG["SHOW_RANK_TODAY"]):
            rank_num, total_today = compute_rank_today(score, self._today_scores + [score])
            rank_today_text = f"#{rank_num} of {total_today} today"

        rec = PenaltyRecord(
            timestamp_iso=datetime.now().isoformat(timespec="seconds"),
            result=verdict,
            speed_kmh=speed_kmh,
            score=score,
            rank_title=rank,
            detail_line=detail,
            crossing_point=crossing.crossing_point,
            trail=list(self._kick_trail),
            outcome_score=breakdown.outcome,
            power_score=breakdown.power,
            accuracy_score=breakdown.accuracy,
            speed_word=speed_word,
            tip_line=tip_line,
            rank_today_text=rank_today_text,
        )
        self.result_record = rec
        self._result_base_frame = frame.copy()
        self._result_timestamp = timestamp
        self.best_today_score = max(self.best_today_score, score)
        self.state = self.STATE_RESULT
        self.status_hint = f"{rec.result} — {rec.score}/100 ({rec.rank_title}). Press [N] for next visitor."

        snapshot_img = ResultPanel.draw_hype_overlay(
            self._result_base_frame,
            rec,
            self.best_today_score,
            float(CONFIG["RESULT_OVERLAY_DURATION_SEC"]),
            goal_quad=self.goal_detector.quad_points,
            for_snapshot=True,
        )
        csv_path, snap_path = ResultPanel.save_outputs(rec, snapshot_img)
        # Keep in-memory daily list updated after saving (fallback if CSV is missing/locked)
        self._today_scores.append(score)
        debug_suffix = ""
        if self.debug_mode and self.goal_detector.last_debug_info is not None:
            dbg = self.goal_detector.last_debug_info
            u_str = f"{dbg['u']:.3f}" if dbg["u"] is not None else "None"
            debug_suffix = f" | [DEBUG u={u_str}, reason={dbg['reason']}]"
        print(
            f"[{rec.timestamp_iso}] {rec.result} | {rec.detail_line} | "
            f"Score: {rec.score}/100 ({rec.rank_title}) | "
            f"Saved -> {csv_path}" + (f", {snap_path}" if snap_path else "") + debug_suffix
        )

    def _draw_goal_overlay(self, frame: "np.ndarray") -> None:
        if self.goal_detector is not None:
            gd = self.goal_detector
            gd.rescale_if_needed(frame.shape[1], frame.shape[0])
            qpts = np.array([[int(round(px)), int(round(py))] for px, py in gd.quad_points], dtype=np.int32)
            q_ov = frame.copy()
            cv2.fillPoly(q_ov, [qpts], (0, 200, 90))
            cv2.addWeighted(q_ov, 0.22, frame, 0.78, 0, frame)
            cv2.polylines(frame, [qpts], True, (0, 235, 110), 2, cv2.LINE_AA)

            for box, label in ((gd.left_box, "L"), (gd.right_box, "R")):
                bx, by, bw, bh = [int(round(v)) for v in box]
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 255), 1, cv2.LINE_AA)
                _draw_text(frame, label, (bx + 4, max(20, by - 4)), 0.48, (0, 255, 255), 1)

            if self.debug_mode and gd.last_debug_info is not None:
                dbg = gd.last_debug_info
                ep = dbg.get("entry_point")
                if ep is not None:
                    ex, ey = int(round(ep[0])), int(round(ep[1]))
                    cv2.circle(frame, (ex, ey), 7, (0, 165, 255), -1, cv2.LINE_AA)
                u_val = dbg.get("u")
                u_txt = f"u={u_val:.2f}" if u_val is not None else "u=-"
                _draw_text(
                    frame,
                    f"{dbg.get('verdict', '')} ({u_txt}): {dbg.get('reason', '')}",
                    (14, 54),
                    0.50,
                    (0, 235, 255),
                    1,
                )
            return

        for idx, (bx, by, bw, bh) in enumerate(self.post_boxes):
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 235, 110), 2, cv2.LINE_AA)
            _draw_text(frame, f"Post {idx + 1}", (bx + 4, max(20, by - 6)), 0.52, (0, 235, 110), 2)

        if self._post_drag_start is not None and self._post_drag_curr is not None:
            cv2.rectangle(frame, self._post_drag_start, self._post_drag_curr, (0, 255, 255), 2)

    def _draw_status_bar(self, frame: "np.ndarray") -> None:
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 46), (w, h), (15, 19, 26), -1)
        cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
        colors = {
            self.STATE_SETUP_GOAL: (255, 175, 40),
            self.STATE_SETUP_BALL: (255, 210, 60),
            self.STATE_READY: (60, 220, 110) if self._kick_trigger.is_armed else (90, 180, 255),
            self.STATE_TRACKING: (60, 140, 255),
            self.STATE_RESULT: (190, 120, 255),
        }
        cv2.rectangle(frame, (12, h - 36), (168, h - 10), colors.get(self.state, (200, 200, 200)), -1)
        _draw_text(frame, self.state, (20, h - 18), 0.55, (15, 18, 22), 2)
        _draw_text(frame, self.status_hint, (182, h - 18), 0.54, (240, 244, 248), 1)
        dbg = f"[D] Debug: {'ON' if self.debug_mode else 'OFF'}"
        _draw_text(frame, dbg, (max(182, w - 165), h - 18), 0.48, (180, 200, 220), 1)


def build_camera_error_frame(camera_source: Union[int, str]) -> "np.ndarray":
    img = np.zeros((CONFIG["ERROR_FRAME_HEIGHT"], CONFIG["ERROR_FRAME_WIDTH"], 3), dtype=np.uint8)
    img[:] = (22, 24, 30)
    h = img.shape[0]
    _draw_text(img, CameraStream.ERROR_MESSAGE, (90, h // 2 - 20), 1.0, (80, 90, 245), 2)
    _draw_text(
        img,
        f"Camera source: {camera_source}   |   Auto-retrying...   |   [R] Retry now   |   [Q] Quit",
        (90, h // 2 + 30),
        0.68,
        (215, 222, 232),
        1,
    )
    return img


# =============================================================================
# Self-test (--selftest)
# =============================================================================
def run_selftest() -> int:
    """Verify geometry, scoring, sub-scores, speed words, titles, tips, rank, kick trigger, jump gate & HSV."""
    print("Running GoalLineDetector, kick-trigger, jump-gate & result-analysis self-tests...")
    # Quad goal detector: left post box (380, 260, 20, 180), right post box (600, 280, 20, 160)
    # Inner gap quad: x in [400, 600], y in [260, 440], width=200px, height=180px
    detector = GoalLineDetector(
        box1=(600.0, 280.0, 20.0, 160.0),  # intentionally passed right-first to verify x-sorting
        box2=(380.0, 260.0, 20.0, 180.0),
        frame_size=(1280, 720),
        goal_width_m=2.0,
        legacy_image_mode=True,
    )
    detector.set_kicker_side_from_point((500.0, 620.0))

    # 1. Centre shot -> GOAL (Centre)
    r_clear = detector.check_crossing((500.0, 480.0), (500.0, 380.0))
    # 2. Clear miss (short of quad) -> None
    r_miss = detector.check_crossing((500.0, 580.0), (500.0, 490.0))
    # 3. Fast one-frame jump across the entire gap (no tunneling) -> GOAL
    r_jump = detector.check_crossing((500.0, 560.0), (500.0, 180.0))
    # 4. Bounce-back toward kicker (rebound out) -> None
    r_back = detector.check_crossing((500.0, 360.0), (500.0, 500.0))
    # 5. Above cone/post tops -> OVER (visitor sees WIDE)
    r_over = detector.check_crossing((370.0, 230.0), (470.0, 210.0))
    # 6. Wide left & wide right -> WIDE
    r_wide_left = detector.check_crossing((350.0, 460.0), (350.0, 300.0))
    r_wide_right = detector.check_crossing((650.0, 460.0), (650.0, 300.0))
    r_wide = (
        r_wide_left is not None and r_wide_left.verdict == "WIDE"
        and r_wide_right is not None and r_wide_right.verdict == "WIDE"
    )
    # Near-left (low) and near-right post shots -> GOAL with Left/Right corner
    r_near_left = detector.check_crossing((415.0, 470.0), (415.0, 430.0))
    r_near_right = detector.check_crossing((585.0, 470.0), (585.0, 310.0))
    # Ball lost heading into gap -> occlusion GOAL
    occ_samples = [
        BallSample(500.0, 420.0, 20.0, 0.0, predicted=False),
        BallSample(500.0, 380.0, 20.0, 0.03, predicted=False),
        BallSample(500.0, 350.0, 20.0, 0.06, predicted=True),
    ]
    r_occ = detector.check_timeout_or_occlusion(occ_samples, initial_radius=20.0, timed_out=False)

    # Scoring checks: MISS must stay < 40; corner GOAL > dead-centre GOAL (backward compatible int return)
    miss_score = ResultPanel.compute_score("MISS", 110.0, None)
    centre_goal = ResultPanel.compute_score("GOAL", 72.0, 0.50)
    corner_goal = ResultPanel.compute_score("GOAL", 72.0, 0.96)

    # 9. Kick detection: arm despite 60 FPS jitter, then slow first launch frame must NOT disarm
    trigger = KickTriggerDetector()
    radius = 20.0
    t = 0.0
    armed_ok = False
    for i in range(70):
        jitter_x = 200.0 + (1.0 if i % 2 == 0 else -1.0)
        ev, _ = trigger.update(jitter_x, 500.0, radius, 40.0, t)
        t += 1.0 / 60.0
        if ev == "ARMED":
            armed_ok = True
    ev_slow1, _ = trigger.update(216.0, 500.0, radius, 90.0, t)
    t += 1.0 / 30.0
    ev_slow2, _ = trigger.update(234.0, 500.0, radius, 110.0, t)
    kick_detect_ok = armed_ok and (ev_slow1 == "ARMED") and trigger.is_armed and (ev_slow2 == "KICK")

    # 10. Jump gate: reject unrealistic teleport across goal line, accept realistic 90 km/h frame
    max_px_s = detector.kmh_to_px_speed(float(CONFIG["MAX_REALISTIC_SPEED_KMH"]))
    gate_accept_fast = passes_jump_gate(
        prev_xy=(260.0, 400.0),
        vx=3800.0,
        vy=-100.0,
        dt=1.0 / 30.0,
        cand_xy=(390.0, 396.0),
        ball_radius=20.0,
        max_speed_px_s=max_px_s,
        in_flight=True,
    )
    gate_reject_glitch = not passes_jump_gate(
        prev_xy=(150.0, 400.0),
        vx=50.0,
        vy=0.0,
        dt=1.0 / 30.0,
        cand_xy=(560.0, 390.0),
        ball_radius=20.0,
        max_speed_px_s=max_px_s,
        in_flight=False,
    )
    jump_gate_ok = gate_accept_fast and gate_reject_glitch

    # 11. Robust peak speed (ignores single outlier spike) & hard realistic speed cap
    robust_no_spike = compute_robust_peak_speed_kmh([45.0, 62.0, 65.0, 64.0, 340.0])
    robust_capped = compute_robust_peak_speed_kmh([220.0, 240.0, 260.0])
    speed_cap_ok = (
        abs(robust_no_spike - 65.0) < 1e-6
        and robust_capped == float(CONFIG["MAX_REALISTIC_SPEED_KMH"])
    )

    # 12. HSV colour model: white ball ignores hue (0..179), red ball wraps with 2 ranges
    is_white, white_ranges = compute_hsv_ranges(med_h=12.0, med_s=18.0, med_v=225.0)
    is_red_white, red_ranges = compute_hsv_ranges(med_h=4.0, med_s=210.0, med_v=190.0)
    colour_model_ok = (
        is_white
        and len(white_ranges) == 1
        and white_ranges[0][0][0] == 0
        and white_ranges[0][1][0] == 179
        and (not is_red_white)
        and len(red_ranges) == 2
    )

    # 13. Quad goal model: near-left/centre/near-right placement, occlusion GOAL & frame rescaling
    rescaled = GoalLineDetector(
        (380.0, 260.0, 20.0, 180.0),
        (600.0, 280.0, 20.0, 160.0),
        frame_size=(1280, 720),
        goal_width_m=2.0,
        legacy_image_mode=True,
    )
    rescaled.rescale_if_needed(640, 360)
    two_post_ok = (
        r_near_left is not None and r_near_left.verdict == "GOAL" and r_near_left.detail_label == "Left corner"
        and r_near_right is not None and r_near_right.verdict == "GOAL" and r_near_right.detail_label == "Right corner"
        and r_clear is not None and r_clear.detail_label == "Centre"
        and r_occ is not None and r_occ.verdict == "GOAL"
        and abs(rescaled.gap_width_px - 100.0) < 1e-6
    )

    # 14. Unchanged final scores across reference cases
    s_g20 = ResultPanel.compute_score("GOAL", 20.0, 0.50)
    s_g40 = ResultPanel.compute_score("GOAL", 40.0, 0.90)
    s_g70 = ResultPanel.compute_score("GOAL", 70.0, 0.95)
    s_w60 = ResultPanel.compute_score("WIDE", 60.0, -0.10)
    s_m60 = ResultPanel.compute_score("MISS", 60.0, None)
    unchanged_scores_ok = (
        s_g20 == 47 and s_g40 == 73 and s_g70 == 87 and s_w60 == 40 and s_m60 == 19
    )

    # 15. Returned sub-scores breakdown
    bd = ResultPanel.compute_score("GOAL", 70.0, 0.95, return_breakdown=True)
    bd_wide = ResultPanel.compute_score_breakdown("WIDE", 60.0, -0.10)
    bd_miss = ResultPanel.compute_score_breakdown("MISS", 60.0, None)
    subscores_ok = (
        isinstance(bd, ScoreBreakdown)
        and bd.final == 87
        and abs(bd.outcome - 100.0) < 1e-6
        and abs(bd.power - 68.75) < 1e-6
        and abs(bd.accuracy - 93.5) < 1e-6
        and bd_wide.final == 40 and abs(bd_wide.outcome - 30.0) < 1e-6
        and bd_miss.final == 19 and bd_miss.outcome == 0.0 and bd_miss.accuracy == 0.0
    )

    # 16. Speed-word bands
    speed_words_ok = (
        get_speed_word(20.0) == "Gentle"
        and get_speed_word(34.9) == "Gentle"
        and get_speed_word(35.0) == "Solid"
        and get_speed_word(54.9) == "Solid"
        and get_speed_word(55.0) == "Powerful"
        and get_speed_word(74.9) == "Powerful"
        and get_speed_word(75.0) == "Rocket"
        and get_speed_word(110.0) == "Rocket"
    )

    # 17. Rank title per outcome (GOAL keeps score bands; WIDE -> SO CLOSE; MISS -> TRY AGAIN)
    titles_ok = (
        get_rank_title(92, "GOAL") == "LEGEND"
        and get_rank_title(80, "GOAL") == "STRIKER"
        and get_rank_title(60, "GOAL") == "RISING STAR"
        and get_rank_title(40, "GOAL") == "WEEKEND PLAYER"
        and get_rank_title(20, "GOAL") == "KEEP PRACTISING"
        and get_rank_title(80) == "STRIKER"  # Backward-compatible call without verdict
        and get_rank_title(55, "WIDE") == "SO CLOSE"
        and get_rank_title(39, "MISS") == "TRY AGAIN"
    )

    # 18. Tip selection for all 5 rules (including tie going to Power & both >= threshold)
    tip_wide = select_result_tip("WIDE", 60.0, 20.0)
    tip_miss = select_result_tip("MISS", 60.0, 0.0)
    tip_goal_pow = select_result_tip("GOAL", 40.0, 80.0)
    tip_goal_tie = select_result_tip("GOAL", 60.0, 60.0)  # tie -> Power
    tip_goal_acc = select_result_tip("GOAL", 80.0, 45.0)
    tip_goal_high = select_result_tip("GOAL", 75.0, 82.0)
    tips_ok = (
        tip_wide == "Point your standing foot at your target and keep your head still."
        and tip_miss == "Try again: pick your corner before the run-up and aim inside the posts."
        and tip_goal_pow == "Strike through the middle of the ball and follow through."
        and tip_goal_tie == "Strike through the middle of the ball and follow through."
        and tip_goal_acc == "Aim for the corners. The keeper covers the middle."
        and tip_goal_high == "Now go for the very corner for the maximum score."
    )

    # 19. Rank today calculation with sample rows (including ties and empty fallback)
    sample_rows = [47, 73, 87, 62]
    rank_top = compute_rank_today(90, sample_rows + [90])       # #1 of 5
    rank_mid = compute_rank_today(73, sample_rows + [73])       # #2 of 5 (only 87 higher)
    rank_low = compute_rank_today(40, sample_rows + [40])       # #5 of 5
    rank_empty = compute_rank_today(65, [])                     # fallback (1, 1)
    rank_today_ok = (
        rank_top == (1, 5)
        and rank_mid == (2, 5)
        and rank_low == (5, 5)
        and rank_empty == (1, 1)
    )

    cases = [
        ("1. Clear crossing -> GOAL", r_clear is not None and r_clear.verdict == "GOAL"),
        ("2. Clear miss (short of line) -> None", r_miss is None),
        ("3. Fast jump over line between frames -> GOAL", r_jump is not None and r_jump.verdict == "GOAL"),
        ("4. Back-crossing (rebound out) -> None", r_back is None),
        ("5. Shot above cone/post tops -> OVER", r_over is not None and r_over.verdict == "OVER"),
        ("6. Crossing wide left & wide right -> WIDE", r_wide),
        ("7. Scoring: MISS stays strictly below 40", miss_score < 40),
        ("8. Scoring: Corner GOAL beats centre GOAL", corner_goal > centre_goal),
        ("9. Kick detection: jitter-safe arming & slow first launch frame triggers", kick_detect_ok),
        ("10. Jump gate: accepts 90 km/h kick & rejects glitch teleport", jump_gate_ok),
        ("11. Speed sanity: median top-N ignores spike & caps at realistic max", speed_cap_ok),
        ("12. Colour model: white ball full-hue & red ball 0/179 wrap-around", colour_model_ok),
        ("13. Quad goal model: Left/Centre/Right, occlusion GOAL & frame rescaling", two_post_ok),
        ("14. Reference scores unchanged (47, 73, 87, 40, 19)", unchanged_scores_ok),
        ("15. Score breakdown returns Outcome, Power & Accuracy sub-scores", subscores_ok),
        ("16. Speed-word bands (Gentle / Solid / Powerful / Rocket)", speed_words_ok),
        ("17. Rank title by outcome (GOAL bands, WIDE->SO CLOSE, MISS->TRY AGAIN)", titles_ok),
        ("18. Coaching tip selection across all 5 rules & Power tie-break", tips_ok),
        ("19. Daily rank calculation (#N of M today) & empty fallback", rank_today_ok),
    ]
    passed = 0
    for name, ok in cases:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        passed += int(ok)
    print(f"Self-test summary: {passed}/{len(cases)} passed.")
    return 0 if passed == len(cases) else 1


# =============================================================================
# 6. main() — CLI entry point & live OpenCV loop
# =============================================================================
def parse_args() -> argparse.Namespace:
    max_scan = CONFIG["CAMERA_SCAN_MAX_INDEX"]
    p = argparse.ArgumentParser(
        description=(
            "Live single-camera football penalty-kick booth (CPU-only). "
            "Set the goal by dragging a box around each post/cone."
        )
    )
    p.add_argument(
        "--camera",
        type=str,
        default="0",
        help="Camera index (e.g. 0, 1) OR stream URL (e.g. http://.../video or rtsp://...). Default: 0.",
    )
    p.add_argument(
        "--goal-width",
        "--goal-line-length",
        dest="goal_width",
        type=float,
        default=None,
        help="Measured real distance in metres between the two post centre-lines (required for live play).",
    )
    p.add_argument(
        "--ball-diameter-m",
        type=float,
        default=None,
        help="Measured ball diameter in metres (required for live play).",
    )
    p.add_argument(
        "--camera-fx",
        type=float,
        default=None,
        help="Calibrated horizontal focal length in pixels (required for live play).",
    )
    p.add_argument(
        "--camera-fy",
        type=float,
        default=None,
        help="Calibrated vertical focal length in pixels (required for live play).",
    )
    p.add_argument(
        "--camera-cx",
        type=float,
        default=None,
        help="Calibrated principal-point x coordinate in pixels (required for live play).",
    )
    p.add_argument(
        "--camera-cy",
        type=float,
        default=None,
        help="Calibrated principal-point y coordinate in pixels (required for live play).",
    )
    p.add_argument(
        "--layout",
        choices=("auto", "behind", "reversed"),
        default="auto",
        help="Booth orientation hint; auto infers the kicker side from the locked ball and its trajectory.",
    )
    p.add_argument(
        "--list-cameras",
        action="store_true",
        help=f"List working camera indices 0-{max_scan} and exit.",
    )
    p.add_argument("--selftest", action="store_true", help="Run built-in self-tests and exit.")
    args = p.parse_args()
    if args.goal_width is not None and (not math.isfinite(args.goal_width) or args.goal_width <= 0.0):
        p.error("--goal-width must be a finite value greater than zero.")
    if args.ball_diameter_m is not None and (
        not math.isfinite(args.ball_diameter_m) or args.ball_diameter_m <= 0.0
    ):
        p.error("--ball-diameter-m must be a finite value greater than zero.")
    camera_values = (args.camera_fx, args.camera_fy, args.camera_cx, args.camera_cy)
    if any(value is not None for value in camera_values):
        if any(value is None for value in camera_values):
            p.error("Supply all four camera intrinsics: --camera-fx, --camera-fy, --camera-cx, and --camera-cy.")
        if (
            not all(math.isfinite(value) for value in camera_values if value is not None)
            or args.camera_fx <= 0.0
            or args.camera_fy <= 0.0
        ):
            p.error("Camera intrinsics must be finite and focal lengths must be greater than zero.")
    return args


def _draw_low_fps_warning(display: "np.ndarray", fps: float) -> None:
    """Always-visible warning banner when measured camera FPS is below threshold."""
    h, w = display.shape[:2]
    msg = f"LOW CAMERA FPS ({fps:.1f} < {CONFIG['LOW_FPS_WARNING_THRESHOLD']:.0f}) - Fast kicks may be missed!"
    (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    x1 = max(12, (w - tw) // 2 - 14)
    y1 = 10
    x2 = min(w - 12, x1 + tw + 28)
    y2 = y1 + th + 18
    overlay = display.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 28, 175), -1)
    cv2.addWeighted(overlay, 0.85, display, 0.15, 0, display)
    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 210, 255), 2)
    _draw_text(display, msg, (x1 + 14, y1 + th + 9), 0.58, (255, 255, 255), 2)


def main() -> int:
    args = parse_args()
    if args.selftest:
        return run_selftest()
    if _CV_IMPORT_ERROR is not None or cv2 is None or np is None:
        print("Missing OpenCV / NumPy. Install with: pip install opencv-contrib-python numpy")
        return 1
    if args.list_cameras:
        list_available_cameras()
        return 0
    if args.goal_width is None:
        print("[Error] Live play requires --goal-width measured between the post centre-lines.")
        return 2
    if args.ball_diameter_m is None:
        print("[Error] Live 3D goal decisions require the measured --ball-diameter-m.")
        return 2
    if args.camera_fx is None:
        print(
            "[Error] Live 3D goal decisions require calibrated camera intrinsics; "
            "supply --camera-fx, --camera-fy, --camera-cx, and --camera-cy."
        )
        return 2

    camera_source = parse_camera_source(args.camera)
    pose_worker = None
    try:
        from pose_analyser import AsyncPoseWorker

        pose_worker = AsyncPoseWorker(
            model_path=str(CONFIG["POSE_MODEL_PATH"]),
            conf_threshold=float(CONFIG["POSE_CONF_THRESHOLD"]),
            imgsz=int(CONFIG["POSE_IMGSZ"]),
            device="cpu",
            frame_stride=int(CONFIG["POSE_FRAME_STRIDE"]),
        )
        print(f"[Pose] {pose_worker.status_message}")
    except Exception as exc:
        print(f"[Pose] Pose worker disabled ({exc}). Ball and goal tracking remain active.")

    stream = CameraStream(camera_source)
    stream.start()
    fsm = KickStateMachine(
        goal_width_m=args.goal_width,
        pose_worker=pose_worker,
        camera_intrinsics=(args.camera_fx, args.camera_fy, args.camera_cx, args.camera_cy),
        ball_diameter_m=args.ball_diameter_m,
        layout=args.layout,
    )
    latest: List[Optional["np.ndarray"]] = [None]
    latest_ts: List[float] = [time.perf_counter()]
    ui_dirty: List[bool] = [True]

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if latest[0] is not None:
            try:
                fsm.on_mouse(event, x, y, latest[0], latest_ts[0])
                ui_dirty[0] = True
            except Exception as exc:
                print(f"[Error] Mouse handler exception: {exc}")
                traceback.print_exc()
                fsm.recover_from_error()
                ui_dirty[0] = True

    win = CONFIG["WINDOW_NAME"]
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    last_processed_frame_id: int = -1
    last_display: Optional["np.ndarray"] = None

    try:
        while True:
            try:
                now = time.perf_counter()
                ok, frame, ts, frame_id = stream.read()
                if not ok or frame is None:
                    display = build_camera_error_frame(camera_source)
                    latest[0] = None
                    last_display = display
                    cv2.imshow(win, display)
                    stream.maybe_auto_retry(now)
                else:
                    latest[0], latest_ts[0] = frame, ts
                    is_new_frame = frame_id != last_processed_frame_id
                    if is_new_frame:
                        last_processed_frame_id = frame_id
                        display = fsm.update(frame, ts)
                        ui_dirty[0] = False
                    elif fsm.state == KickStateMachine.STATE_RESULT or ui_dirty[0] or last_display is None:
                        # No new camera frame: skip tracker update, but keep animations & UI clicks responsive
                        display = fsm.render_frame_overlay(frame, now)
                        ui_dirty[0] = False
                    else:
                        display = last_display

                    if is_new_frame or display is not last_display:
                        if fsm.state != KickStateMachine.STATE_RESULT:
                            if fsm.debug_mode:
                                _draw_text(
                                    display,
                                    f"LIVE {stream.fps:.0f} FPS | {fsm.ball_tracker.tracker_mode}",
                                    (14, 28),
                                    0.56,
                                    (230, 236, 242),
                                    1,
                                )
                            if stream.is_low_fps:
                                _draw_low_fps_warning(display, stream.fps)
                        last_display = display
                    cv2.imshow(win, last_display)

                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    key_char = chr(key).lower() if 0 <= key < 128 else ""
                    if key_char == "q" or key == 27:
                        break
                    elif key_char == "r":
                        stream.retry()
                        ui_dirty[0] = True
                    elif key_char in (" ", "n", "g", "b", "d"):
                        fsm.on_key(key, latest[0], latest_ts[0])
                        ui_dirty[0] = True

                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                print(f"[Error] Live loop exception (recovering): {exc}")
                traceback.print_exc()
                fsm.recover_from_error()
                if "frame" in locals() and frame is not None:
                    error_display = frame.copy()
                    _draw_centered_box_text(
                        error_display,
                        f"FRAME ERROR - {str(exc)[:120]}",
                        int(error_display.shape[0] * 0.18),
                        0.8,
                        (60, 70, 255),
                        2,
                    )
                    last_display = error_display
                    try:
                        cv2.imshow(win, error_display)
                    except Exception as display_exc:
                        print(f"[Error] Could not render recovery frame: {display_exc}")
                ui_dirty[0] = True
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        if pose_worker is not None:
            pose_worker.stop()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
