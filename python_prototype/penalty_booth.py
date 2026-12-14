"""
Football Penalty-Kick Exhibition Booth (Single Side Camera, CPU-Only)
=====================================================================
Complete single-file OpenCV + NumPy program for a football (soccer) penalty-kick
exhibition booth using ONE stationary camera mounted at the SIDE of the goal
looking along the goal line (the goal segment A-B acts as the y-axis, x = 0).

No GPU, no heavy models, no video uploads, no Gradio/web server, and strictly
football penalties only (no cricket / LBW features).

requirements.txt:
    opencv-contrib-python>=4.8.0   # Needed for CSRT tracker (cv2.legacy.TrackerCSRT_create)
    numpy>=1.24.0
    # Note: Plain opencv-python>=4.8.0 also works; BallTracker automatically falls back
    # to its built-in HSV colour-histogram + CamShift / HSV-mask tracker built from
    # the clicked region.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Deque, List, Optional, Tuple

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
    "CAMERA_PREFERRED_FPS": 60,        # Requests 60 FPS first, falls back to 30 FPS
    "CAMERA_FALLBACK_FPS": 30,
    "CAMERA_READ_TIMEOUT_SEC": 2.0,    # Show error screen if stream stalls this long
    "CAMERA_MAX_CONSECUTIVE_FAILS": 15,
    "CAMERA_SCAN_MAX_INDEX": 5,        # --list-cameras checks indices 0..5
    "WINDOW_NAME": "Football Penalty Booth",
    "ERROR_FRAME_WIDTH": 1280,
    "ERROR_FRAME_HEIGHT": 720,

    # --- Ball Tracking (Click or Drag Box) & Velocity Prediction ---
    "TRAIL_MAX_SAMPLES": 60,           # Rolling deque of recent ball samples
    "BALL_INIT_RADIUS_PX": 24,         # Fallback radius around a single click
    "MIN_BALL_RADIUS_PX": 8,
    "MAX_BALL_RADIUS_PX": 85,
    "RADIUS_EMA_ALPHA": 0.25,          # Smoothing for apparent ball radius
    "LOST_PREDICT_TRIGGER_FRAMES": 8,  # After >8 missed detections, coast on constant velocity
    "LOST_PREDICT_WINDOW_FRAMES": 6,   # Predict for this many frames before marking ball lost
    "PREDICT_VELOCITY_DAMPING": 0.96,  # Gentle velocity decay per predicted frame
    "HSV_HUE_MARGIN": 18,              # HSV mask margins around clicked/boxed ball region
    "HSV_SAT_MARGIN": 55,
    "HSV_VAL_MARGIN": 65,
    "CAMSHIFT_SEARCH_PADDING_PX": 55,  # Local ROI padding around predicted ball centre

    # --- Kick Arming & Timeout ---
    "REST_SPEED_PX_S": 35.0,           # Speed below this counts as stationary
    "REST_HOLD_SEC": 1.0,              # Ball must stay still for 1.0 s before arming
    "KICK_SPEED_PX_S": 180.0,          # Launch speed threshold (READY -> TRACKING)
    "KICK_TIMEOUT_SEC": 4.0,           # No crossing within 4.0 s -> MISS

    # --- Goal-Line Geometry & Crossing Detection ---
    "DEFAULT_GOAL_WIDTH_M": 2.0,       # Real distance in metres between the two posts (--goal-width)
    "OPENING_T_TOLERANCE": 0.04,       # Small tolerance at segment ends A and B
    "GOAL_LINE_AREA_PX": 65.0,         # Proximity to x=0 line treated as WIDE on timeout
    "NET_OCCLUSION_DIST_PX": 80.0,     # Ball lost approaching opening -> probable crossing
    "FORCE_TWO_POST_MODE": False,      # Set True to force horizontal two-post mode if camera angle causes vertical misclassification
    "PLACEMENT_LEFT_CORNER_MAX_T": 0.30,   # Position t <= 0.30 along line is Left corner
    "PLACEMENT_RIGHT_CORNER_MIN_T": 0.70,  # Position t >= 0.70 along line is Right corner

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

    # --- Speed Descriptor Bands ---
    "SPEED_BANDS": [
        (35.0, "Gentle"),              # Speed < 35 km/h
        (55.0, "Solid"),               # 35 <= Speed < 55 km/h
        (75.0, "Powerful"),            # 55 <= Speed < 75 km/h
        (float("inf"), "Rocket"),      # Speed >= 75 km/h
    ],

    # --- Outcome-based Rank Titles ---
    "RANK_TITLE_WIDE": "SO CLOSE",      # Title for WIDE outcome
    "RANK_TITLE_MISS": "TRY AGAIN",     # Title for MISS outcome

    # --- Coaching Tips for Result Screen ---
    "TIP_HIGH_SCORE_THRESHOLD": 75,     # Threshold for GOAL where both Power & Accuracy sub-scores are high
    "TIPS": {
        "WIDE": "Point your standing foot at your target and keep your head still.",
        "MISS": "Try again: pick your corner before the run-up and aim inside the posts.",
        "GOAL_LOW_POWER": "Strike through the middle of the ball and follow through.",
        "GOAL_LOW_ACCURACY": "Aim for the corners. The keeper covers the middle.",
        "GOAL_HIGH_PERFORMANCE": "Now go for the very corner for the maximum score.",
    },

    # --- Daily Rank Tracking ---
    "SHOW_RANK_TODAY": False,           # When True, shows '#N of M today' on GOAL results

    # --- Hype Result Screen & Outputs ---
    "RESULT_OVERLAY_DURATION_SEC": 6.0, # Full-frame hype screen duration & GOAL border pulse
    "SCORE_COUNTUP_SEC": 1.5,           # Score counting-up animation from 0 to final score
    "GOAL_FLASH_HZ": 4.5,               # Border flash frequency on GOAL
    "RESULTS_CSV_PATH": "results.csv",
    "SNAPSHOT_DIR": "snapshots",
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
    verdict: str                                 # "GOAL", "WIDE", "OVER", or "MISS"
    crossing_point: Optional[Tuple[float, float]]
    t_along_line: Optional[float]                # 0.0 = point A, 1.0 = point B
    detail_label: str                            # Short corner/location label for result screen


class ScoreResult(int):
    """
    Subclass of int that carries the three sub-scores (Outcome, Power, Accuracy/Placement)
    while remaining fully backward compatible with int comparisons, hashing, and formatting.
    Supports 4-element unpacking: final_score, outcome, power, placement = res
    """
    outcome: int
    power: int
    accuracy: int
    placement: int

    def __new__(cls, val: int, outcome: float, power: float, accuracy: float) -> "ScoreResult":
        obj = super().__new__(cls, val)
        obj.outcome = int(round(outcome))
        obj.power = int(round(power))
        obj.accuracy = int(round(accuracy))
        obj.placement = obj.accuracy
        return obj

    def __iter__(self):
        return iter((int(self), self.outcome, self.power, self.accuracy))

    def __getitem__(self, index: int) -> int:
        return (int(self), self.outcome, self.power, self.accuracy)[index]

    def __len__(self) -> int:
        return 4


@dataclass
class PenaltyRecord:
    timestamp_iso: str
    result: str                                  # "GOAL", "WIDE", "OVER", or "MISS"
    speed_kmh: float
    score: int
    rank_title: str
    detail_line: str
    crossing_point: Optional[Tuple[float, float]]
    trail: List[Tuple[float, float]]
    sub_scores: Tuple[int, int, int] = (0, 0, 0) # Outcome, Power, Accuracy/Placement (0-100)
    tip: str = ""                                # Short coaching tip line
    rank_today: str = ""                         # Optional daily rank string (e.g. '#2 of 10 today')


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


def _draw_wrapped_tip(
    img: "np.ndarray",
    text: str,
    center_y: int,
    scale: float,
    color: Tuple[int, int, int] = (220, 230, 242),
    thickness: int = 1,
    max_width_ratio: float = 0.86,
) -> None:
    """Draw a 1- or 2-line tip centered horizontally, guaranteed to fit within frame width."""
    if not text or cv2 is None:
        return
    h, w = img.shape[:2]
    face = cv2.FONT_HERSHEY_SIMPLEX
    max_w = int(w * max_width_ratio)

    words = text.split()
    (tw, th), _ = cv2.getTextSize(text, face, scale, thickness)
    if tw <= max_w:
        lines = [text]
    else:
        best_diff = float("inf")
        best_lines = [text]
        for i in range(1, len(words)):
            l1 = " ".join(words[:i])
            l2 = " ".join(words[i:])
            w1 = cv2.getTextSize(l1, face, scale, thickness)[0][0]
            w2 = cv2.getTextSize(l2, face, scale, thickness)[0][0]
            diff = abs(w1 - w2)
            if max(w1, w2) <= max_w and diff < best_diff:
                best_diff = diff
                best_lines = [l1, l2]
        if best_diff == float("inf"):
            mid = max(1, len(words) // 2)
            best_lines = [" ".join(words[:mid]), " ".join(words[mid:])]
        lines = best_lines

        # Guarantee fit by scaling down if needed
        for _ in range(6):
            max_line_w = max(cv2.getTextSize(l, face, scale, thickness)[0][0] for l in lines)
            if max_line_w > max_w and scale > 0.35:
                scale *= 0.90
            else:
                break

    line_height = int(th * 1.5 + 4)
    total_h = len(lines) * line_height
    start_y = max(th + 6, center_y - total_h // 2 + th)
    for idx, line in enumerate(lines):
        (lw, lh), _ = cv2.getTextSize(line, face, scale, thickness)
        lx = max(12, (w - lw) // 2)
        ly = start_y + idx * line_height
        _draw_text(img, line, (lx, ly), scale, color, thickness, font=face)


# =============================================================================
# Helper: List available cameras (--list-cameras)
# =============================================================================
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
        print("  No working cameras found in indices 0-5.")
    return available


# =============================================================================
# 1. CameraStream — Threaded live camera reader with non-crashing recovery
# =============================================================================
class CameraStream:
    """Reads live camera frames on a background thread so display stays at 25+ FPS."""

    ERROR_MESSAGE = "Camera failed to open. Check the cable or camera index."

    def __init__(self, camera_index: int) -> None:
        self.camera_index = camera_index
        self._cap: Optional["cv2.VideoCapture"] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._latest_frame: Optional["np.ndarray"] = None
        self._latest_timestamp: float = 0.0
        self._fps_estimate: float = 0.0
        self._failed: bool = False
        self._reported_error: bool = False

    def start(self) -> bool:
        """Open camera and start background reader thread without raising."""
        self.stop()
        self._stop_event.clear()
        self._failed = False
        self._reported_error = False
        self._latest_frame = None
        self._latest_timestamp = 0.0

        cap = self._open_capture(self.camera_index)
        if cap is None:
            self._mark_failed()
            return False

        self._cap = cap
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def retry(self) -> bool:
        """Re-attempt camera open when operator presses 'r'."""
        print(f"Retrying camera index {self.camera_index}...")
        return self.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def read(self) -> Tuple[bool, Optional["np.ndarray"], float]:
        """Return (ok, frame_copy, timestamp) immediately without blocking on camera I/O."""
        now = time.perf_counter()
        with self._lock:
            if self._failed or self._latest_frame is None:
                return False, None, now
            if (now - self._latest_timestamp) > CONFIG["CAMERA_READ_TIMEOUT_SEC"]:
                self._failed = True
                if not self._reported_error:
                    print(self.ERROR_MESSAGE)
                    self._reported_error = True
                return False, None, now
            return True, self._latest_frame.copy(), self._latest_timestamp

    @property
    def fps(self) -> float:
        return self._fps_estimate

    def _mark_failed(self) -> None:
        with self._lock:
            self._failed = True
            self._latest_frame = None
        if not self._reported_error:
            print(self.ERROR_MESSAGE)
            self._reported_error = True

    def _open_capture(self, index: int) -> Optional["cv2.VideoCapture"]:
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
        for backend in backends:
            cap = None
            try:
                cap = cv2.VideoCapture(index, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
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
                    return cap
                cap.release()
            except Exception:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
        return None

    def _capture_loop(self) -> None:
        fails = 0
        win_start = time.perf_counter()
        win_frames = 0
        while not self._stop_event.is_set():
            if self._cap is None:
                self._mark_failed()
                return
            try:
                ok, frame = self._cap.read()
            except Exception:
                ok, frame = False, None

            now = time.perf_counter()
            if ok and frame is not None and frame.size > 0:
                fails = 0
                win_frames += 1
                if (now - win_start) >= 0.5:
                    self._fps_estimate = win_frames / (now - win_start)
                    win_frames = 0
                    win_start = now
                with self._lock:
                    self._latest_frame = frame
                    self._latest_timestamp = now
            else:
                fails += 1
                if fails >= CONFIG["CAMERA_MAX_CONSECUTIVE_FAILS"]:
                    self._mark_failed()
                    return
                time.sleep(0.01)


# =============================================================================
# 2. BallTracker — Click or box-select the ball (CSRT + HSV/CamShift fallback)
# =============================================================================
class BallTracker:
    """
    Single-object tracker locked strictly to the ball clicked or boxed by the operator.
    Uses CSRT (from opencv-contrib-python) when available, otherwise falls back to
    an HSV colour-histogram + CamShift / HSV-mask tracker built from that region.
    Ignores people, legs, and other moving objects outside the locked target.
    """

    def __init__(self) -> None:
        self.samples: Deque[BallSample] = deque(maxlen=CONFIG["TRAIL_MAX_SAMPLES"])
        self.tracker_mode: str = "None"
        self.initial_radius: float = float(CONFIG["BALL_INIT_RADIUS_PX"])
        self.is_initialized: bool = False
        self.is_lost: bool = False
        self.lost_frames: int = 0

        self._csrt = None
        self._roi_hist: Optional["np.ndarray"] = None
        self._use_sv_hist: bool = False
        self._hsv_lower: Optional["np.ndarray"] = None
        self._hsv_upper: Optional["np.ndarray"] = None
        self._smooth_radius: float = float(CONFIG["BALL_INIT_RADIUS_PX"])
        self._vx: float = 0.0
        self._vy: float = 0.0

    def init(
        self,
        frame: "np.ndarray",
        click_x: int,
        click_y: int,
        timestamp: float,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> bool:
        """Initialise tracker from either a single click or a small dragged box (x, y, w, h)."""
        h, w = frame.shape[:2]
        if bbox is not None and bbox[2] >= 8 and bbox[3] >= 8:
            bx0 = max(0, min(w - 8, int(bbox[0])))
            by0 = max(0, min(h - 8, int(bbox[1])))
            bw = max(8, min(w - bx0, int(bbox[2])))
            bh = max(8, min(h - by0, int(bbox[3])))
            cx = int(round(bx0 + bw * 0.5))
            cy = int(round(by0 + bh * 0.5))
            patch_half = max(6, min(28, int(round(min(bw, bh) * 0.35))))
            est_r, roi_hist, lower, upper = self._learn_ball_appearance(
                frame, cx, cy, patch_radius=patch_half, forced_radius=0.25 * (bw + bh)
            )
            init_box = (bx0, by0, bw, bh)
        else:
            cx = int(max(4, min(w - 5, click_x)))
            cy = int(max(4, min(h - 5, click_y)))
            est_r, roi_hist, lower, upper = self._learn_ball_appearance(frame, cx, cy)
            x0 = max(0, int(round(cx - est_r)))
            y0 = max(0, int(round(cy - est_r)))
            bw = min(w - x0, max(12, int(round(2 * est_r))))
            bh = min(h - y0, max(12, int(round(2 * est_r))))
            init_box = (x0, y0, bw, bh)

        self.initial_radius = float(est_r)
        self._smooth_radius = float(est_r)
        self._roi_hist = roi_hist
        self._hsv_lower = lower
        self._hsv_upper = upper

        self._csrt = self._create_csrt()
        if self._csrt is not None:
            try:
                if self._csrt.init(frame, init_box) is False:
                    self._csrt = None
            except Exception:
                self._csrt = None

        self.tracker_mode = "CSRT" if self._csrt is not None else "HSV-CamShift"
        self.samples.clear()
        self.lost_frames = 0
        self.is_lost = False
        self._vx = 0.0
        self._vy = 0.0
        self.is_initialized = True
        self.samples.append(BallSample(float(cx), float(cy), self.initial_radius, timestamp))
        return True

    def update(self, frame: "np.ndarray", timestamp: float) -> Optional[BallSample]:
        """
        Track only the locked ball. If lost beyond LOST_PREDICT_TRIGGER_FRAMES (8),
        predict briefly with constant velocity and then mark the ball as lost.
        """
        if not self.is_initialized:
            return None

        h, w = frame.shape[:2]
        det: Optional[Tuple[float, float, float]] = None

        if self._csrt is not None:
            try:
                ok, box = self._csrt.update(frame)
            except Exception:
                ok, box = False, (0, 0, 0, 0)
            if ok:
                bx, by, bw, bh = [float(v) for v in box]
                cx, cy, r_box = bx + bw * 0.5, by + bh * 0.5, 0.25 * (bw + bh)
                if (
                    0 <= cx < w
                    and 0 <= cy < h
                    and CONFIG["MIN_BALL_RADIUS_PX"] <= r_box <= CONFIG["MAX_BALL_RADIUS_PX"]
                ):
                    det = (cx, cy, r_box)
        else:
            det = self._update_hsv_camshift(frame)

        # If CSRT drops during rapid motion, try local HSV recovery before predicting
        if det is None and self._csrt is not None and self.samples:
            det = self._update_hsv_camshift(frame)
            if det is not None:
                dcx, dcy, dr = det
                rx0, ry0 = max(0, int(dcx - dr)), max(0, int(dcy - dr))
                rbw, rbh = min(w - rx0, max(12, int(2 * dr))), min(h - ry0, max(12, int(2 * dr)))
                new_csrt = self._create_csrt()
                if new_csrt is not None and rbw >= 12 and rbh >= 12:
                    try:
                        new_csrt.init(frame, (rx0, ry0, rbw, rbh))
                        self._csrt = new_csrt
                    except Exception:
                        pass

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
            return sample

        # Tracking lost: hold briefly, predict with constant velocity if >8 lost frames, then mark lost
        self.lost_frames += 1
        trigger = int(CONFIG["LOST_PREDICT_TRIGGER_FRAMES"])
        total_budget = trigger + int(CONFIG["LOST_PREDICT_WINDOW_FRAMES"])

        if self.lost_frames <= trigger and self.samples:
            # Brief 1..8 frame dropout: check if ball stays within search corridor via velocity coast
            prev = self.samples[-1]
            dt = max(1e-3, min(0.1, timestamp - prev.timestamp))
            px = prev.x + self._vx * dt
            py = prev.y + self._vy * dt
            if -self._smooth_radius <= px <= w + self._smooth_radius and -self._smooth_radius <= py <= h + self._smooth_radius:
                sample = BallSample(px, py, self._smooth_radius, timestamp, math.hypot(self._vx, self._vy), predicted=True)
                self.samples.append(sample)
                return sample

        if trigger < self.lost_frames <= total_budget and self.samples:
            # Lost >8 frames: constant-velocity prediction for a short window before giving up
            prev = self.samples[-1]
            dt = max(1e-3, min(0.1, timestamp - prev.timestamp))
            self._vx *= CONFIG["PREDICT_VELOCITY_DAMPING"]
            self._vy *= CONFIG["PREDICT_VELOCITY_DAMPING"]
            px = prev.x + self._vx * dt
            py = prev.y + self._vy * dt
            if -self._smooth_radius <= px <= w + self._smooth_radius and -self._smooth_radius <= py <= h + self._smooth_radius:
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
        frame: "np.ndarray",
        cx: int,
        cy: int,
        patch_radius: int = 12,
        forced_radius: Optional[float] = None,
    ) -> Tuple[float, "np.ndarray", "np.ndarray", "np.ndarray"]:
        h, w = frame.shape[:2]
        r_p = max(5, patch_radius)
        roi_hsv = cv2.cvtColor(
            frame[max(0, cy - r_p) : min(h, cy + r_p + 1), max(0, cx - r_p) : min(w, cx + r_p + 1)],
            cv2.COLOR_BGR2HSV,
        )
        med_h, med_s, med_v = (
            float(np.median(roi_hsv[:, :, 0])),
            float(np.median(roi_hsv[:, :, 1])),
            float(np.median(roi_hsv[:, :, 2])),
        )
        lower = np.array([
            max(0, int(med_h - CONFIG["HSV_HUE_MARGIN"])),
            max(0, int(med_s - CONFIG["HSV_SAT_MARGIN"])),
            max(0, int(med_v - CONFIG["HSV_VAL_MARGIN"])),
        ], dtype=np.uint8)
        upper = np.array([
            min(179, int(med_h + CONFIG["HSV_HUE_MARGIN"])),
            min(255, int(med_s + CONFIG["HSV_SAT_MARGIN"])),
            min(255, int(med_v + CONFIG["HSV_VAL_MARGIN"])),
        ], dtype=np.uint8)

        # Use Saturation+Value histogram for white/grey balls, Hue+Saturation for coloured balls
        self._use_sv_hist = med_s < 40.0
        if self._use_sv_hist:
            roi_hist = cv2.calcHist([roi_hsv], [1, 2], None, [16, 16], [0, 256, 0, 256])
        else:
            roi_hist = cv2.calcHist([roi_hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
        cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

        if forced_radius is not None:
            est_r = max(float(CONFIG["MIN_BALL_RADIUS_PX"]), min(float(CONFIG["MAX_BALL_RADIUS_PX"]), float(forced_radius)))
            return est_r, roi_hist, lower, upper

        est_r = float(CONFIG["BALL_INIT_RADIUS_PX"])
        sr = 60
        sx1, sy1, sx2, sy2 = max(0, cx - sr), max(0, cy - sr), min(w, cx + sr), min(h, cy + sr)
        mask = cv2.inRange(cv2.cvtColor(frame[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2HSV), lower, upper)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.pointPolygonTest(cnt, (cx - sx1, cy - sy1), False) >= 0:
                (_, _), rad = cv2.minEnclosingCircle(cnt)
                if CONFIG["MIN_BALL_RADIUS_PX"] <= rad <= CONFIG["MAX_BALL_RADIUS_PX"] * 0.75:
                    est_r = float(rad)
                break
        return est_r, roi_hist, lower, upper

    def _update_hsv_camshift(self, frame: "np.ndarray") -> Optional[Tuple[float, float, float]]:
        """Local-ROI HSV histogram + CamShift tracker (ignores people/legs elsewhere)."""
        if self._roi_hist is None or self._hsv_lower is None or self._hsv_upper is None or not self.samples:
            return None

        h, w = frame.shape[:2]
        prev = self.samples[-1]
        pred_x = prev.x + self._vx * (1.0 / 30.0)
        pred_y = prev.y + self._vy * (1.0 / 30.0)
        pad = min(
            220,
            int(CONFIG["CAMSHIFT_SEARCH_PADDING_PX"] + self._smooth_radius * 2.0 + math.hypot(self._vx, self._vy) * 0.03),
        )
        sx1, sy1 = max(0, int(pred_x - pad)), max(0, int(pred_y - pad))
        sx2, sy2 = min(w, int(pred_x + pad)), min(h, int(pred_y + pad))
        if sx2 - sx1 < 16 or sy2 - sy1 < 16:
            return None

        roi_hsv = cv2.cvtColor(frame[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(roi_hsv, self._hsv_lower, self._hsv_upper)
        if self._use_sv_hist:
            backproj = cv2.calcBackProject([roi_hsv], [1, 2], self._roi_hist, [0, 256, 0, 256], 1)
        else:
            backproj = cv2.calcBackProject([roi_hsv], [0, 1], self._roi_hist, [0, 180, 0, 256], 1)

        combined = cv2.bitwise_and(backproj, mask)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined = cv2.morphologyEx(cv2.morphologyEx(combined, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

        win_r = max(10, int(self._smooth_radius * 1.4))
        wx = max(0, min((sx2 - sx1) - 12, int((pred_x - sx1) - win_r)))
        wy = max(0, min((sy2 - sy1) - 12, int((pred_y - sy1) - win_r)))
        ww, wh = min((sx2 - sx1) - wx, max(12, win_r * 2)), min((sy2 - sy1) - wy, max(12, win_r * 2))

        try:
            rot_rect, (nx, ny, nw, nh) = cv2.CamShift(
                combined, (wx, wy, ww, wh), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
            )
        except Exception:
            return None

        if nw < 6 or nh < 6 or int(np.count_nonzero(combined[ny : ny + nh, nx : nx + nw])) < 18:
            return None

        cs_cx, cs_cy = sx1 + rot_rect[0][0], sy1 + rot_rect[0][1]
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: Optional[Tuple[float, float, float]] = None
        best_cost = float("inf")
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 25:
                continue
            (ccx, ccy), cr = cv2.minEnclosingCircle(cnt)
            if not (CONFIG["MIN_BALL_RADIUS_PX"] <= cr <= CONFIG["MAX_BALL_RADIUS_PX"]):
                continue
            if (area / max(1.0, math.pi * cr * cr)) < 0.30:  # Reject non-circular blobs (legs/shoes)
                continue
            gx, gy = sx1 + ccx, sy1 + ccy
            cost = math.hypot(gx - cs_cx, gy - cs_cy) + abs(cr - self._smooth_radius) * 1.5
            if cost < best_cost:
                best_cost = cost
                best = (gx, gy, float(cr))

        if best is not None:
            return best
        r_est = max(
            float(CONFIG["MIN_BALL_RADIUS_PX"]),
            min(float(CONFIG["MAX_BALL_RADIUS_PX"]), 0.25 * (rot_rect[1][0] + rot_rect[1][1])),
        )
        return (float(cs_cx), float(cs_cy), float(r_est))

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


def segment_intersects_segment_cross(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> Tuple[bool, Optional[Tuple[float, float]], Optional[float]]:
    """
    Pure 2D cross-product segment intersection between P1-P2 and A-B.
    Handles fast jumps where P1 and P2 are on opposite sides of A-B without
    requiring any sample to lie exactly on the line.
    Returns (intersects, intersection_xy, t_along_AB).
    """
    p_dx, p_dy = p2[0] - p1[0], p2[1] - p1[1]
    ab_dx, ab_dy = b[0] - a[0], b[1] - a[1]

    denom = cross_2d(p_dx, p_dy, ab_dx, ab_dy)
    if abs(denom) <= 1e-9:
        return False, None, None  # Parallel / collinear

    ap_x, ap_y = a[0] - p1[0], a[1] - p1[1]
    u = cross_2d(ap_x, ap_y, ab_dx, ab_dy) / denom
    t = cross_2d(ap_x, ap_y, p_dx, p_dy) / denom

    if 0.0 <= u <= 1.0 and 0.0 <= t <= 1.0:
        ix = p1[0] + u * p_dx
        iy = p1[1] + u * p_dy
        return True, (ix, iy), t
    return False, None, None


class GoalLineDetector:
    """
    Uses the operator's goal-post clicks A and B as the y-axis (x = 0).
    Tests consecutive ball segments P1->P2 against A-B using 2D cross products,
    enforcing kicker-to-goal direction so rebounds back out never count.
    """

    def __init__(
        self,
        line_a: Tuple[float, float],
        line_b: Tuple[float, float],
        goal_width_m: float = CONFIG["DEFAULT_GOAL_WIDTH_M"],
    ) -> None:
        ax, ay, bx, by = float(line_a[0]), float(line_a[1]), float(line_b[0]), float(line_b[1])
        # In image coordinates (y downward): if predominantly vertical, orient A = bottom, B = top
        if CONFIG.get("FORCE_TWO_POST_MODE", False):
            self.is_vertical_post = False
        else:
            self.is_vertical_post = abs(ay - by) >= abs(ax - bx)
        if self.is_vertical_post and ay < by:
            ax, ay, bx, by = bx, by, ax, ay

        self.line_a, self.line_b = (ax, ay), (bx, by)
        self.ab_x, self.ab_y = bx - ax, by - ay
        self.line_len_px = math.hypot(self.ab_x, self.ab_y)
        if self.line_len_px < 10.0:
            raise ValueError("Goal post clicks A and B must be at least 10 pixels apart.")

        self.goal_width_m = max(0.1, float(goal_width_m))
        self.metres_per_pixel = self.goal_width_m / self.line_len_px
        self.kicker_side_sign: float = 1.0

    def signed_distance_from_line(self, pt: Tuple[float, float]) -> float:
        """Signed distance (px) from line A-B: >0 kicker side, 0 on line, <0 inside goal."""
        c = cross_2d(self.ab_x, self.ab_y, pt[0] - self.line_a[0], pt[1] - self.line_a[1])
        return self.kicker_side_sign * (c / self.line_len_px)

    def project_t(self, pt: Tuple[float, float]) -> float:
        """Normalized position t along segment A->B (0.0 = A, 1.0 = B)."""
        return ((pt[0] - self.line_a[0]) * self.ab_x + (pt[1] - self.line_a[1]) * self.ab_y) / (self.line_len_px ** 2)

    def set_kicker_side_from_point(self, ball_start: Tuple[float, float]) -> None:
        c = cross_2d(self.ab_x, self.ab_y, ball_start[0] - self.line_a[0], ball_start[1] - self.line_a[1])
        self.kicker_side_sign = 1.0 if c >= 0.0 else -1.0

    def px_speed_to_kmh(self, speed_px_s: float) -> float:
        return speed_px_s * self.metres_per_pixel * 3.6

    def check_crossing(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        radius_at_p2: float = 20.0,
        initial_radius: float = 20.0,
    ) -> Optional[CrossingResult]:
        """
        Test whether ball segment P1->P2 crosses the goal-line axis in the forward
        direction (kicker side -> inside goal) using 2D cross products.
        """
        sd1 = self.signed_distance_from_line(p1)
        sd2 = self.signed_distance_from_line(p2)

        # Direction gate: must move forward from kicker side (sd1 >= 0) across x=0 (sd2 <= 0)
        delta_sd = sd1 - sd2
        if delta_sd <= 1e-6:
            return None
        if not (sd1 >= 0.0 and sd2 <= 0.0):
            return None

        # Cross-product intersection on segment A-B (exact or within slight end tolerance)
        intersects, exact_pt, t_seg = segment_intersects_segment_cross(p1, p2, self.line_a, self.line_b)
        if intersects and exact_pt is not None and t_seg is not None:
            ix, iy = exact_pt
            t = t_seg
        else:
            u = max(0.0, min(1.0, sd1 / delta_sd))
            ix = p1[0] + u * (p2[0] - p1[0])
            iy = p1[1] + u * (p2[1] - p1[1])
            t = self.project_t((ix, iy))

        t_tol = float(CONFIG["OPENING_T_TOLERANCE"])
        if -t_tol <= t <= 1.0 + t_tol:
            t_clamped = max(0.0, min(1.0, t))
            label = self._describe_goal_spot(t_clamped, radius_at_p2, initial_radius)
            return CrossingResult("GOAL", (ix, iy), t_clamped, label)

        if self.is_vertical_post and t > 1.0 + t_tol:
            return CrossingResult("OVER", (ix, iy), t, "Over the bar")
        return CrossingResult("WIDE", (ix, iy), t, "Wide of post")

    def check_timeout_or_occlusion(
        self,
        samples: List[BallSample],
        initial_radius: float,
        timed_out: bool,
    ) -> Optional[CrossingResult]:
        """
        If ball disappears right while approaching the opening (net occlusion), or
        times out right near the goal-line plane outside the posts, classify accordingly.
        """
        reals = [s for s in samples if not s.predicted]
        if len(reals) >= 2:
            p_prev, p_last = reals[-2], reals[-1]
            sd_prev = self.signed_distance_from_line((p_prev.x, p_prev.y))
            sd_last = self.signed_distance_from_line((p_last.x, p_last.y))
            delta_sd = sd_prev - sd_last

            if (not timed_out) and delta_sd > 1e-3 and abs(sd_last) <= CONFIG["NET_OCCLUSION_DIST_PX"]:
                u = sd_prev / delta_sd
                px = p_prev.x + u * (p_last.x - p_prev.x)
                py = p_prev.y + u * (p_last.y - p_prev.y)
                t = self.project_t((px, py))
                t_tol = float(CONFIG["OPENING_T_TOLERANCE"])
                if -t_tol <= t <= 1.0 + t_tol:
                    tc = max(0.0, min(1.0, t))
                    return CrossingResult("GOAL", (px, py), tc, self._describe_goal_spot(tc, p_last.radius, initial_radius))

        if timed_out:
            if reals:
                last_pt = (reals[-1].x, reals[-1].y)
                sd_end = self.signed_distance_from_line(last_pt)
                t_end = self.project_t(last_pt)
                if abs(sd_end) <= CONFIG["GOAL_LINE_AREA_PX"]:
                    if self.is_vertical_post and t_end > 1.0:
                        return CrossingResult("OVER", last_pt, t_end, "Over the bar")
                    if t_end < 0.0 or (not self.is_vertical_post and t_end > 1.0):
                        return CrossingResult("WIDE", last_pt, t_end, "Wide of post")
            return CrossingResult("MISS", None, None, "Off target")
        return None

    def _describe_goal_spot(
        self, t: float, radius_now: float = 20.0, initial_radius: float = 20.0
    ) -> str:
        """Create a clean human-friendly corner description for the result screen."""
        left_max = float(CONFIG.get("PLACEMENT_LEFT_CORNER_MAX_T", 0.30))
        right_min = float(CONFIG.get("PLACEMENT_RIGHT_CORNER_MIN_T", 0.70))
        if t <= left_max:
            return "Left corner"
        if t >= right_min:
            return "Right corner"
        return "Centre"


# =============================================================================
# 4. Scoring & Hype Result Screen
# =============================================================================
def get_rank_title(score: int, verdict: Optional[str] = None) -> str:
    """
    Return hype rank title.
    For WIDE returns CONFIG['RANK_TITLE_WIDE'] ('SO CLOSE').
    For MISS returns CONFIG['RANK_TITLE_MISS'] ('TRY AGAIN').
    For GOAL (or when verdict is None/omitted for backward compatibility),
    uses score thresholds.
    """
    if verdict == "WIDE":
        return str(CONFIG.get("RANK_TITLE_WIDE", "SO CLOSE"))
    if verdict == "MISS":
        return str(CONFIG.get("RANK_TITLE_MISS", "TRY AGAIN"))
    if score >= 90:
        return "LEGEND"
    if score >= 75:
        return "STRIKER"
    if score >= 55:
        return "RISING STAR"
    if score >= 35:
        return "WEEKEND PLAYER"
    return "KEEP PRACTISING"


def get_speed_word(speed_kmh: float) -> str:
    """Return a descriptive speed word from CONFIG['SPEED_BANDS'] (e.g. Gentle, Solid, Powerful, Rocket)."""
    bands = CONFIG.get("SPEED_BANDS", [
        (35.0, "Gentle"),
        (55.0, "Solid"),
        (75.0, "Powerful"),
        (float("inf"), "Rocket"),
    ])
    for upper_bound, word in bands:
        if speed_kmh < upper_bound:
            return word
    return "Rocket"


def get_tip(verdict: str, power_sub: float, accuracy_sub: float) -> str:
    """
    Select coaching tip based on outcome and sub-scores.
    Selection rules:
    - WIDE: Point your standing foot at your target and keep your head still.
    - MISS: Try again: pick your corner before the run-up and aim inside the posts.
    - GOAL where both Power & Accuracy >= TIP_HIGH_SCORE_THRESHOLD (default 75):
      Now go for the very corner for the maximum score.
    - GOAL where Power < Accuracy:
      Strike through the middle of the ball and follow through.
    - GOAL where Accuracy is lower (ties go to Power):
      Aim for the corners. The keeper covers the middle.
    """
    tips = CONFIG.get("TIPS", {})
    def _lookup(key: str, fallback: str) -> str:
        if isinstance(tips, dict):
            return tips.get(key, fallback)
        if isinstance(tips, (list, tuple)):
            mapping = {
                "WIDE": 0,
                "MISS": 1,
                "GOAL_LOW_POWER": 2,
                "GOAL_LOW_ACCURACY": 3,
                "GOAL_HIGH_PERFORMANCE": 4,
            }
            idx = mapping.get(key, 0)
            if idx < len(tips):
                return str(tips[idx])
        return fallback

    if verdict == "WIDE":
        return _lookup("WIDE", "Point your standing foot at your target and keep your head still.")
    if verdict == "MISS":
        return _lookup("MISS", "Try again: pick your corner before the run-up and aim inside the posts.")

    high_threshold = float(CONFIG.get("TIP_HIGH_SCORE_THRESHOLD", 75))
    if power_sub >= high_threshold and accuracy_sub >= high_threshold:
        return _lookup("GOAL_HIGH_PERFORMANCE", "Now go for the very corner for the maximum score.")
    if power_sub < accuracy_sub:
        return _lookup("GOAL_LOW_POWER", "Strike through the middle of the ball and follow through.")
    return _lookup("GOAL_LOW_ACCURACY", "Aim for the corners. The keeper covers the middle.")


def load_today_scores(csv_path: str) -> List[int]:
    """Read today's recorded scores from results.csv. Returns empty list on missing/corrupt/locked file."""
    if not os.path.isfile(csv_path):
        return []
    today_prefix = datetime.now().strftime("%Y-%m-%d")
    scores: List[int] = []
    try:
        with open(csv_path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ts = (row.get("time") or row.get("timestamp") or "").strip()
                if ts.startswith(today_prefix):
                    try:
                        scores.append(int(float(row.get("score", 0))))
                    except (TypeError, ValueError):
                        pass
    except Exception:
        pass
    return scores


def compute_rank_today(current_score: int, today_scores: List[int]) -> Tuple[int, int]:
    """
    Compute 1-based rank by score among all of today's logged kicks.
    Returns (rank_N, total_M).
    Handles today_scores whether current_score is already in it or not.
    """
    all_scores = list(today_scores)
    if not all_scores or current_score not in all_scores:
        all_scores.append(current_score)
    m = len(all_scores)
    n = sum(1 for s in all_scores if s > current_score) + 1
    return n, m


def load_best_score_today(csv_path: str) -> int:
    """Read today's highest recorded score from results.csv if it exists."""
    scores = load_today_scores(csv_path)
    return max(scores) if scores else 0


class ResultPanel:
    """Computes simple 0-100 averaged scores, draws hype overlay, saves CSV + snapshot."""

    @staticmethod
    def compute_score(
        result: str,
        speed_kmh: float,
        t_along_line: Optional[float],
    ) -> ScoreResult:
        """
        Final score = weighted average of 0-100 sub-scores (Outcome, Power, Accuracy),
        rounded to a whole number. All weights & thresholds live in CONFIG.
        A MISS always stays strictly below 40.
        Returns a ScoreResult (int subclass) with outcome, power, and accuracy/placement
        sub-scores (0-100 each), backward-compatible with int comparisons.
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
        return ScoreResult(final_score, outcome_sub, power_sub, accuracy_sub)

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
            col = (0, 240, 100) if verdict == "GOAL" else (0, 175, 255) if verdict in ("WIDE", "OVER") else (60, 60, 245)
            cv2.circle(frame, (cx, cy), 14, col, 3, cv2.LINE_AA)
            cv2.drawMarker(frame, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)

    @staticmethod
    def draw_hype_overlay(
        base_frame: "np.ndarray",
        record: PenaltyRecord,
        best_today: int,
        elapsed_sec: float,
        goal_line: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
        for_snapshot: bool = False,
    ) -> "np.ndarray":
        """Render the full-frame, 3-metre-readable hype result overlay."""
        canvas = base_frame.copy()
        h, w = canvas.shape[:2]

        # Subtle backdrop dim so ball trail & crossing marker stand out clearly
        dim = canvas.copy()
        dim[:] = (10, 14, 22)
        cv2.addWeighted(dim, 0.35, canvas, 0.65, 0, canvas)

        if goal_line is not None:
            ga = (int(round(goal_line[0][0])), int(round(goal_line[0][1])))
            gb = (int(round(goal_line[1][0])), int(round(goal_line[1][1])))
            cv2.line(canvas, ga, gb, (0, 235, 110), 3, cv2.LINE_AA)

        ResultPanel.draw_trail_and_crossing(canvas, record.trail, record.crossing_point, record.result)

        # Headline & colour scheme
        if record.result == "GOAL":
            headline = "GOAL!"
            accent = (60, 240, 105)
        elif record.result in ("WIDE", "OVER"):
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
        score_val = int(record.score)
        out_raw = getattr(record.score, "outcome", record.sub_scores[0])
        pow_raw = getattr(record.score, "power", record.sub_scores[1])
        acc_raw = getattr(record.score, "placement", record.sub_scores[2])

        if for_snapshot or elapsed_sec >= CONFIG["SCORE_COUNTUP_SEC"]:
            shown_score = score_val
            shown_out = out_raw
            shown_pow = pow_raw
            shown_acc = acc_raw
        else:
            frac = max(0.0, min(1.0, elapsed_sec / max(0.1, float(CONFIG["SCORE_COUNTUP_SEC"]))))
            eased = 1.0 - (1.0 - frac) ** 2
            shown_score = int(round(score_val * eased))
            shown_out = int(round(out_raw * eased))
            shown_pow = int(round(pow_raw * eased))
            shown_acc = int(round(acc_raw * eased))

        # Big readable typography proportioned to frame height
        s_factor = max(0.65, min(1.3, h / 720.0))
        _draw_centered_box_text(canvas, headline, int(h * 0.20), 2.7 * s_factor, accent, max(4, int(6 * s_factor)), pad_x=42, pad_y=18)
        _draw_centered_box_text(canvas, f"{shown_score} / 100", int(h * 0.42), 3.0 * s_factor, (255, 255, 255), max(4, int(7 * s_factor)), pad_x=46, pad_y=20)

        # Score breakdown under score: Result, Power, Placement (0-100 each)
        breakdown_txt = f"Result {shown_out}   Power {shown_pow}   Placement {shown_acc}"
        _draw_centered_box_text(
            canvas,
            breakdown_txt,
            int(h * 0.53),
            0.70 * s_factor,
            (210, 224, 238),
            max(1, int(2 * s_factor)),
            pad_x=24,
            pad_y=8,
            bg_alpha=0.72,
            font=cv2.FONT_HERSHEY_DUPLEX,
        )

        _draw_centered_box_text(canvas, record.rank_title, int(h * 0.65), 1.35 * s_factor, accent, max(2, int(4 * s_factor)), pad_x=32, pad_y=12)
        _draw_centered_box_text(canvas, record.detail_line, int(h * 0.75), 0.95 * s_factor, (235, 240, 246), max(2, int(2 * s_factor)), pad_x=26, pad_y=10)

        # Rank today (GOAL only, when SHOW_RANK_TODAY is enabled) and tip line
        if record.rank_today and record.result == "GOAL":
            _draw_centered_box_text(
                canvas,
                record.rank_today,
                int(h * 0.83),
                0.78 * s_factor,
                accent,
                max(1, int(2 * s_factor)),
                pad_x=20,
                pad_y=6,
                bg_alpha=0.65,
                font=cv2.FONT_HERSHEY_DUPLEX,
            )
            if record.tip:
                _draw_wrapped_tip(canvas, record.tip, int(h * 0.88), 0.54 * s_factor, (220, 230, 242), 1)
        else:
            # WIDE, MISS, or SHOW_RANK_TODAY disabled: tip takes rank's place
            if record.tip:
                _draw_wrapped_tip(canvas, record.tip, int(h * 0.84), 0.58 * s_factor, (220, 230, 242), 1)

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
                int(h * 0.94),
                0.62 * s_factor,
                (200, 212, 224),
                1,
                pad_x=20,
                pad_y=8,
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
            cv2.imwrite(snap_path, snapshot_frame)
        except Exception as exc:
            print(f"[Warning] Could not save snapshot: {exc}")
            snap_path = None
        return csv_path, snap_path


# =============================================================================
# 5. KickStateMachine — SETUP_GOAL -> SETUP_BALL -> READY -> TRACKING -> RESULT
# =============================================================================
class KickStateMachine:
    """Manages setup clicks, 1-second rest arming, single-kick tracking, and latched results."""

    STATE_SETUP_GOAL = "SETUP_GOAL"
    STATE_SETUP_BALL = "SETUP_BALL"
    STATE_READY = "READY"
    STATE_TRACKING = "TRACKING"
    STATE_RESULT = "RESULT"

    def __init__(self, goal_width_m: float) -> None:
        self.goal_width_m = goal_width_m
        self.state = self.STATE_SETUP_GOAL
        self.goal_clicks: List[Tuple[int, int]] = []
        self.goal_detector: Optional[GoalLineDetector] = None
        self.ball_tracker = BallTracker()
        self.debug_mode: bool = True

        self._ball_drag_start: Optional[Tuple[int, int]] = None
        self._ball_drag_curr: Optional[Tuple[int, int]] = None

        self._rest_start: Optional[float] = None
        self._at_rest = False
        self._kick_start: Optional[float] = None
        self._peak_speed_px_s = 0.0
        self._kick_trail: List[Tuple[float, float]] = []
        self.result_record: Optional[PenaltyRecord] = None
        self._result_base_frame: Optional["np.ndarray"] = None
        self._result_timestamp: float = 0.0
        self.today_scores: List[int] = load_today_scores(CONFIG["RESULTS_CSV_PATH"])
        self.best_today_score: int = max(self.today_scores) if self.today_scores else load_best_score_today(CONFIG["RESULTS_CSV_PATH"])
        self.status_hint = "Click left post, then right post (at the same height)"

    def on_mouse(self, event: int, x: int, y: int, frame: Optional["np.ndarray"], timestamp: float) -> None:
        if frame is None:
            return

        if self.state == self.STATE_SETUP_GOAL and event == cv2.EVENT_LBUTTONDOWN:
            self.goal_clicks.append((x, y))
            if len(self.goal_clicks) == 1:
                self.status_hint = "Click right post (at the same height)"
            else:
                try:
                    self.goal_detector = GoalLineDetector(
                        self.goal_clicks[0],
                        self.goal_clicks[1],
                        goal_width_m=self.goal_width_m,
                    )
                    self.state = self.STATE_SETUP_BALL
                    self.status_hint = "Click on the ball (or drag a small box around it)"
                except ValueError:
                    self.goal_clicks.clear()
                    self.status_hint = "Goal points too close. Click left post again"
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
            if self.goal_detector is not None and self.ball_tracker.samples:
                s0 = self.ball_tracker.samples[-1]
                self.goal_detector.set_kicker_side_from_point((s0.x, s0.y))

            if self.state == self.STATE_READY:
                self._rest_start, self._at_rest = None, False
                self.status_hint = "Ball re-locked. Hold ball still for 1.0 s to arm..."
            else:
                self.status_hint = f"Ball locked ({self.ball_tracker.tracker_mode}). Press [SPACE] to arm."

    def on_key(self, key: int, frame: Optional["np.ndarray"], timestamp: float) -> None:
        if key == ord("d"):
            self.debug_mode = not self.debug_mode
        elif key == ord("g"):
            self.goal_clicks.clear()
            self.goal_detector = None
            self.result_record = None
            self._result_base_frame = None
            self._ball_drag_start = None
            self._ball_drag_curr = None
            self.state = self.STATE_SETUP_GOAL
            self.status_hint = "Click left post, then right post (at the same height)"
        elif key == ord("b"):
            self.ball_tracker = BallTracker()
            self.result_record = None
            self._result_base_frame = None
            self._ball_drag_start = None
            self._ball_drag_curr = None
            if self.goal_detector is None:
                self.state = self.STATE_SETUP_GOAL
                self.status_hint = "Click left post, then right post (at the same height)"
            else:
                self.state = self.STATE_SETUP_BALL
                self.status_hint = "Click on the ball (or drag a small box around it)"
        elif key == ord("n"):
            self.result_record = None
            self._result_base_frame = None
            self._rest_start, self._at_rest, self._kick_start = None, False, None
            self._peak_speed_px_s, self._kick_trail = 0.0, []
            if self.goal_detector is None:
                self.state = self.STATE_SETUP_GOAL
                self.status_hint = "Click left post, then right post (at the same height)"
            else:
                self.ball_tracker = BallTracker()
                self.state = self.STATE_SETUP_BALL
                self.status_hint = "Next visitor: Click on the ball, then press [SPACE]"
        elif key == ord(" "):
            if self.goal_detector is None:
                self.status_hint = "Select the goal posts first (left post, then right post at the same height)."
            elif not self.ball_tracker.is_initialized or self.ball_tracker.is_lost:
                self.status_hint = "Click on the ball first before pressing [SPACE]."
            elif self.state in (self.STATE_SETUP_BALL, self.STATE_READY):
                if frame is not None and self.ball_tracker.samples:
                    last = self.ball_tracker.samples[-1]
                    self.ball_tracker.init(frame, int(last.x), int(last.y), timestamp)
                    self.goal_detector.set_kicker_side_from_point((last.x, last.y))
                self._rest_start, self._at_rest, self._kick_start = None, False, None
                self._peak_speed_px_s, self._kick_trail = 0.0, []
                self.state = self.STATE_READY
                self.status_hint = "Hold ball still for 1.0 s to arm..."

    def update(self, frame: "np.ndarray", timestamp: float) -> "np.ndarray":
        # Latch first result and ignore everything until operator presses 'n'
        if self.state == self.STATE_RESULT and self.result_record is not None and self._result_base_frame is not None:
            elapsed = max(0.0, timestamp - self._result_timestamp)
            goal_seg = (
                (self.goal_detector.line_a, self.goal_detector.line_b)
                if (self.goal_detector is not None and self.debug_mode)
                else None
            )
            return ResultPanel.draw_hype_overlay(
                self._result_base_frame,
                self.result_record,
                self.best_today_score,
                elapsed,
                goal_line=goal_seg,
                for_snapshot=False,
            )

        display = frame.copy()

        # Draw goal line during setup or when debug overlay is active
        if self.debug_mode or self.state == self.STATE_SETUP_GOAL:
            self._draw_goal_overlay(display)

        sample: Optional[BallSample] = None
        if self.state in (self.STATE_SETUP_BALL, self.STATE_READY, self.STATE_TRACKING) and self.ball_tracker.is_initialized:
            sample = self.ball_tracker.update(frame, timestamp)

        if self.state == self.STATE_SETUP_BALL and self.ball_tracker.is_initialized and self.ball_tracker.is_lost:
            self.status_hint = "Ball lost, click the ball again"

        if self.state == self.STATE_READY:
            self._handle_ready(frame, sample, timestamp)
        elif self.state == self.STATE_TRACKING:
            self._handle_tracking(frame, sample, timestamp)

        # If kick just latched into RESULT, render immediately
        if self.state == self.STATE_RESULT and self.result_record is not None and self._result_base_frame is not None:
            goal_seg = (
                (self.goal_detector.line_a, self.goal_detector.line_b)
                if (self.goal_detector is not None and self.debug_mode)
                else None
            )
            return ResultPanel.draw_hype_overlay(
                self._result_base_frame,
                self.result_record,
                self.best_today_score,
                0.0,
                goal_line=goal_seg,
                for_snapshot=False,
            )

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
            self._rest_start, self._at_rest = None, False
            self.status_hint = "Ball lost, click the ball again (or press [B])"
            return

        if sample.speed_px_s <= CONFIG["REST_SPEED_PX_S"]:
            if self._rest_start is None:
                self._rest_start = timestamp
            held = timestamp - self._rest_start
            if held >= CONFIG["REST_HOLD_SEC"]:
                self._at_rest = True
                self.status_hint = "ARMED! Visitor may take ONE penalty kick now."
            else:
                self.status_hint = f"Hold ball still ({held:.1f} / {CONFIG['REST_HOLD_SEC']:.1f} s)..."
        elif self._at_rest and sample.speed_px_s >= CONFIG["KICK_SPEED_PX_S"]:
            self.state = self.STATE_TRACKING
            self._kick_start = timestamp
            self._peak_speed_px_s = sample.speed_px_s
            prev_pts = [(s.x, s.y) for s in list(self.ball_tracker.samples)[-2:]]
            self._kick_trail = prev_pts if prev_pts else [(sample.x, sample.y)]
            self.status_hint = "TRACKING KICK..."
            if self.goal_detector is not None and len(self._kick_trail) >= 2:
                crossing = self.goal_detector.check_crossing(
                    self._kick_trail[-2],
                    self._kick_trail[-1],
                    sample.radius,
                    self.ball_tracker.initial_radius,
                )
                if crossing is not None:
                    self._latch_result(frame, crossing, timestamp)
        else:
            self._rest_start, self._at_rest = None, False
            self.status_hint = "Ball moved before settling. Keep ball still for 1.0 s..."

    def _handle_tracking(self, frame: "np.ndarray", sample: Optional[BallSample], timestamp: float) -> None:
        assert self.goal_detector is not None
        if sample is not None:
            self._kick_trail.append((sample.x, sample.y))
            if not sample.predicted and sample.speed_px_s > self._peak_speed_px_s:
                self._peak_speed_px_s = sample.speed_px_s
            if len(self._kick_trail) >= 2:
                crossing = self.goal_detector.check_crossing(
                    self._kick_trail[-2],
                    self._kick_trail[-1],
                    sample.radius,
                    self.ball_tracker.initial_radius,
                )
                if crossing is not None:
                    self._latch_result(frame, crossing, timestamp)
                    return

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
            assert timeout_res is not None
            self._latch_result(frame, timeout_res, timestamp)

    def _latch_result(self, frame: "np.ndarray", crossing: CrossingResult, timestamp: float) -> None:
        assert self.goal_detector is not None
        verdict = "WIDE" if crossing.verdict == "OVER" else crossing.verdict

        speed_kmh = self.goal_detector.px_speed_to_kmh(self._peak_speed_px_s)
        score = ResultPanel.compute_score(verdict, speed_kmh, crossing.t_along_line)
        rank = get_rank_title(int(score), verdict=verdict)

        speed_word = get_speed_word(speed_kmh)
        detail = f"{speed_kmh:.0f} km/h - {speed_word} | {crossing.detail_label}"

        sub_scores = (score.outcome, score.power, score.placement)
        tip = get_tip(verdict, score.power, score.placement)

        self.today_scores.append(int(score))
        self.best_today_score = max(self.best_today_score, int(score))

        rank_today = ""
        if CONFIG.get("SHOW_RANK_TODAY", False) and verdict == "GOAL":
            rank_n, rank_m = compute_rank_today(int(score), self.today_scores)
            rank_today = f"#{rank_n} of {rank_m} today"

        rec = PenaltyRecord(
            timestamp_iso=datetime.now().isoformat(timespec="seconds"),
            result=verdict,
            speed_kmh=speed_kmh,
            score=score,
            rank_title=rank,
            detail_line=detail,
            crossing_point=crossing.crossing_point,
            trail=list(self._kick_trail),
            sub_scores=sub_scores,
            tip=tip,
            rank_today=rank_today,
        )
        self.result_record = rec
        self._result_base_frame = frame.copy()
        self._result_timestamp = timestamp
        self.state = self.STATE_RESULT
        self.status_hint = f"{rec.result} — {rec.score}/100 ({rec.rank_title}). Press [N] for next visitor."

        snapshot_img = ResultPanel.draw_hype_overlay(
            self._result_base_frame,
            rec,
            self.best_today_score,
            float(CONFIG["RESULT_OVERLAY_DURATION_SEC"]),
            goal_line=(self.goal_detector.line_a, self.goal_detector.line_b),
            for_snapshot=True,
        )
        csv_path, snap_path = ResultPanel.save_outputs(rec, snapshot_img)
        print(
            f"[{rec.timestamp_iso}] {rec.result} | {rec.detail_line} | "
            f"Score: {rec.score}/100 ({rec.rank_title}) | "
            f"Saved -> {csv_path}" + (f", {snap_path}" if snap_path else "")
        )

    def _draw_goal_overlay(self, frame: "np.ndarray") -> None:
        if self.goal_detector is not None:
            gd = self.goal_detector
            a = (int(round(gd.line_a[0])), int(round(gd.line_a[1])))
            b = (int(round(gd.line_b[0])), int(round(gd.line_b[1])))
            cv2.line(frame, a, b, (0, 235, 110), 3, cv2.LINE_AA)
            cv2.circle(frame, a, 7, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, b, 7, (0, 255, 255), -1, cv2.LINE_AA)
            _draw_text(frame, "Left post", (a[0] + 10, a[1] + 4), 0.52, (0, 255, 255), 2)
            _draw_text(frame, "Right post (x=0)", (b[0] + 10, max(24, b[1] - 6)), 0.52, (0, 255, 110), 2)
            return

        for idx, pt in enumerate(self.goal_clicks):
            cv2.circle(frame, pt, 7, (0, 235, 110), -1, cv2.LINE_AA)
            _draw_text(frame, "Left post" if idx == 0 else "Right post", (pt[0] + 10, pt[1] - 6), 0.55, (0, 235, 110), 2)

    def _draw_status_bar(self, frame: "np.ndarray") -> None:
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 46), (w, h), (15, 19, 26), -1)
        cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
        colors = {
            self.STATE_SETUP_GOAL: (255, 175, 40),
            self.STATE_SETUP_BALL: (255, 210, 60),
            self.STATE_READY: (60, 220, 110) if self._at_rest else (90, 180, 255),
            self.STATE_TRACKING: (60, 140, 255),
            self.STATE_RESULT: (190, 120, 255),
        }
        cv2.rectangle(frame, (12, h - 36), (168, h - 10), colors.get(self.state, (200, 200, 200)), -1)
        _draw_text(frame, self.state, (20, h - 18), 0.55, (15, 18, 22), 2)
        _draw_text(frame, self.status_hint, (182, h - 18), 0.54, (240, 244, 248), 1)
        dbg = f"[D] Debug: {'ON' if self.debug_mode else 'OFF'}"
        _draw_text(frame, dbg, (max(182, w - 165), h - 18), 0.48, (180, 200, 220), 1)


def build_camera_error_frame(camera_index: int) -> "np.ndarray":
    img = np.zeros((CONFIG["ERROR_FRAME_HEIGHT"], CONFIG["ERROR_FRAME_WIDTH"], 3), dtype=np.uint8)
    img[:] = (22, 24, 30)
    h = img.shape[0]
    _draw_text(img, CameraStream.ERROR_MESSAGE, (90, h // 2 - 20), 1.0, (80, 90, 245), 2)
    _draw_text(
        img,
        f"Camera index: {camera_index}   |   Press [R] to retry   |   Press [Q] to quit",
        (90, h // 2 + 30),
        0.72,
        (215, 222, 232),
        1,
    )
    return img


# =============================================================================
# Self-test (--selftest)
# =============================================================================
def run_selftest() -> int:
    """Verify segment intersection on the 4 core cases plus WIDE/OVER & scoring bounds."""
    print("Running GoalLineDetector & scoring self-tests...")
    detector = GoalLineDetector(
        line_a=(500.0, 560.0),
        line_b=(500.0, 240.0),
        goal_width_m=2.0,
    )
    detector.set_kicker_side_from_point((150.0, 520.0))

    # 1. Clear crossing inside goal opening
    r_clear = detector.check_crossing((470.0, 410.0), (530.0, 390.0))
    # 2. Clear miss (shot stops well short of x = 0)
    r_miss = detector.check_crossing((280.0, 420.0), (410.0, 400.0))
    # 3. Fast jump over the line between frames (many pixels per frame)
    r_jump = detector.check_crossing((310.0, 310.0), (680.0, 270.0))
    # 4. Back-crossing (rebound exiting goal must NOT count)
    r_back = detector.check_crossing((540.0, 400.0), (460.0, 405.0))
    # Extra: OVER crossbar and WIDE past bottom/side
    r_over = detector.check_crossing((450.0, 170.0), (550.0, 130.0))
    r_wide = detector.check_crossing((470.0, 610.0), (530.0, 610.0))

    # Scoring checks: MISS must stay < 40; corner GOAL > dead-centre GOAL
    miss_score = ResultPanel.compute_score("MISS", 110.0, None)
    centre_goal = ResultPanel.compute_score("GOAL", 72.0, 0.50)
    corner_goal = ResultPanel.compute_score("GOAL", 72.0, 0.96)

    # 9 & 10. Unchanged score formulas & sub-scores breakdown
    sc_g20 = ResultPanel.compute_score("GOAL", 20.0, 0.50)
    sc_g40 = ResultPanel.compute_score("GOAL", 40.0, 0.90)
    sc_g70 = ResultPanel.compute_score("GOAL", 70.0, 0.95)
    sc_w60 = ResultPanel.compute_score("WIDE", 60.0, -0.10)
    sc_m60 = ResultPanel.compute_score("MISS", 60.0, None)

    score_tests_ok = (
        int(sc_g20) == 47 and
        int(sc_g40) == 73 and
        int(sc_g70) == 87 and
        int(sc_w60) == 40 and
        int(sc_m60) == 19
    )

    sub_tests_ok = (
        sc_g20.outcome == 100 and sc_g20.power == 6 and sc_g20.placement == 35 and
        sc_g40.outcome == 100 and sc_g40.power == 31 and sc_g40.placement == 87 and
        sc_g70.outcome == 100 and sc_g70.power == 69 and sc_g70.placement == 94 and
        sc_w60.outcome == 30 and sc_w60.power == 56 and sc_w60.placement == 33 and
        sc_m60.outcome == 0 and sc_m60.power == 56 and sc_m60.placement == 0
    )

    f_sc, out_s, pow_s, acc_s = sc_g70
    unpack_ok = (f_sc == 87 and out_s == 100 and pow_s == 69 and acc_s == 94)

    # 11. Speed bands check
    speed_bands_ok = (
        get_speed_word(20.0) == "Gentle" and
        get_speed_word(34.9) == "Gentle" and
        get_speed_word(35.0) == "Solid" and
        get_speed_word(50.0) == "Solid" and
        get_speed_word(55.0) == "Powerful" and
        get_speed_word(62.0) == "Powerful" and
        get_speed_word(74.9) == "Powerful" and
        get_speed_word(75.0) == "Rocket" and
        get_speed_word(90.0) == "Rocket"
    )

    # 12. Titles check
    titles_ok = (
        get_rank_title(95, "GOAL") == "LEGEND" and
        get_rank_title(80, "GOAL") == "STRIKER" and
        get_rank_title(60, "GOAL") == "RISING STAR" and
        get_rank_title(40, "GOAL") == "WEEKEND PLAYER" and
        get_rank_title(20, "GOAL") == "KEEP PRACTISING" and
        get_rank_title(50, "WIDE") == "SO CLOSE" and
        get_rank_title(90, "WIDE") == "SO CLOSE" and
        get_rank_title(39, "MISS") == "TRY AGAIN" and
        get_rank_title(10, "MISS") == "TRY AGAIN"
    )

    # 13. Tips selection check
    tip_wide = get_tip("WIDE", 50, 50)
    tip_miss = get_tip("MISS", 50, 50)
    tip_low_pow = get_tip("GOAL", 40, 65)
    tip_low_acc = get_tip("GOAL", 65, 40)
    tip_tie = get_tip("GOAL", 50, 50)
    tip_high = get_tip("GOAL", 75, 80)
    tip_high2 = get_tip("GOAL", 90, 90)

    tips_ok = (
        tip_wide == "Point your standing foot at your target and keep your head still." and
        tip_miss == "Try again: pick your corner before the run-up and aim inside the posts." and
        tip_low_pow == "Strike through the middle of the ball and follow through." and
        tip_low_acc == "Aim for the corners. The keeper covers the middle." and
        tip_tie == "Aim for the corners. The keeper covers the middle." and
        tip_high == "Now go for the very corner for the maximum score." and
        tip_high2 == "Now go for the very corner for the maximum score."
    )

    # 14. Rank Today check
    sample_today = [85, 70, 50]
    n1, m1 = compute_rank_today(90, sample_today + [90])
    n2, m2 = compute_rank_today(75, sample_today + [75])
    n3, m3 = compute_rank_today(70, sample_today + [70])
    n4, m4 = compute_rank_today(40, sample_today + [40])

    rank_ok = (
        n1 == 1 and m1 == 4 and
        n2 == 2 and m2 == 4 and
        n3 == 2 and m3 == 4 and
        n4 == 4 and m4 == 4
    )

    # 15. Force two-post mode check
    old_force = CONFIG.get("FORCE_TWO_POST_MODE", False)
    CONFIG["FORCE_TWO_POST_MODE"] = True
    det_forced = GoalLineDetector((500.0, 560.0), (500.0, 240.0), 2.0)
    forced_ok = not det_forced.is_vertical_post
    CONFIG["FORCE_TWO_POST_MODE"] = old_force

    cases = [
        ("1. Clear crossing -> GOAL", r_clear is not None and r_clear.verdict == "GOAL"),
        ("2. Clear miss (short of line) -> None", r_miss is None),
        ("3. Fast jump over line between frames -> GOAL", r_jump is not None and r_jump.verdict == "GOAL"),
        ("4. Back-crossing (rebound out) -> None", r_back is None),
        ("5. Shot above crossbar -> OVER", r_over is not None and r_over.verdict == "OVER"),
        ("6. Crossing beyond post end -> WIDE", r_wide is not None and r_wide.verdict == "WIDE"),
        ("7. Scoring: MISS stays strictly below 40", miss_score < 40),
        ("8. Scoring: Corner GOAL beats centre GOAL", corner_goal > centre_goal),
        ("9. Scoring: Unchanged final score values", score_tests_ok),
        ("10. Scoring: Sub-scores breakdown & unpacking", sub_tests_ok and unpack_ok),
        ("11. Speed: Descriptor bands (Gentle/Solid/Powerful/Rocket)", speed_bands_ok),
        ("12. Titles: Outcome-based titles (GOAL/WIDE/MISS)", titles_ok),
        ("13. Tips: Selection rules for WIDE, MISS & GOAL sub-scores", tips_ok),
        ("14. Rank Today: Calculation with sample rows", rank_ok),
        ("15. Goal Mode: FORCE_TWO_POST_MODE forces horizontal path", forced_ok),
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
    p = argparse.ArgumentParser(description="Live single-camera football penalty-kick booth (CPU-only).")
    p.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    p.add_argument(
        "--goal-width",
        type=float,
        default=CONFIG["DEFAULT_GOAL_WIDTH_M"],
        help="Real distance in metres between the two posts (default: 2.0).",
    )
    p.add_argument("--list-cameras", action="store_true", help="List working camera indices 0-5 and exit.")
    p.add_argument("--selftest", action="store_true", help="Run segment-intersection self-tests and exit.")
    return p.parse_args()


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

    stream = CameraStream(args.camera)
    stream.start()
    fsm = KickStateMachine(goal_width_m=args.goal_width)
    latest: List[Optional["np.ndarray"]] = [None]
    latest_ts: List[float] = [time.perf_counter()]

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if latest[0] is not None:
            fsm.on_mouse(event, x, y, latest[0], latest_ts[0])

    win = CONFIG["WINDOW_NAME"]
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    try:
        while True:
            ok, frame, ts = stream.read()
            if not ok or frame is None:
                display = build_camera_error_frame(args.camera)
                latest[0] = None
            else:
                latest[0], latest_ts[0] = frame, ts
                display = fsm.update(frame, ts)
                if fsm.state != KickStateMachine.STATE_RESULT and fsm.debug_mode:
                    _draw_text(
                        display,
                        f"LIVE {stream.fps:.0f} FPS | {fsm.ball_tracker.tracker_mode}",
                        (14, 28),
                        0.56,
                        (230, 236, 242),
                        1,
                    )

            cv2.imshow(win, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("r"):
                stream.retry()
            elif key in (ord(" "), ord("n"), ord("g"), ord("b"), ord("d")):
                fsm.on_key(key, latest[0], latest_ts[0])

            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"Unexpected runtime error: {exc}")
    finally:
        stream.stop()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
