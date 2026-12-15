"""Phases 4 & 5: Operator modes, auto start/stop, background analysis, and health strip.

Kept free of Gradio UI code so the state machine, auto-start/stop logic,
pre-roll handling, background analysis queue, and health strip can be
unit-tested directly without launching a web server.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import math
import threading
import time

import cv2
import numpy as np

from ball_tracker import BallSeed, _backproject, _to_hsv
from camera_capture import get_free_disk_space_gb
from camera_shift import CameraShiftReference, ShiftCheckResult, estimate_camera_shift
from config import AnalyserConfig


STATE_WAITING = "WAITING"
STATE_ARMED = "ARMED"
STATE_RECORDING = "RECORDING"
STATE_ANALYSING = "ANALYSING"
STATE_RESULT = "RESULT"
STATE_ERROR = "ERROR"

MODE_AUTO = "AUTO"
MODE_SEMI_AUTO = "SEMI-AUTO"
MODE_MANUAL = "MANUAL"
VALID_MODES = (MODE_AUTO, MODE_SEMI_AUTO, MODE_MANUAL)


@dataclass
class AutoStartDecision:
    should_start: bool = False
    ball_on_spot: bool = False
    kicker_detected: bool = False
    leave_streak: int = 0
    rest_elapsed_sec: float = 0.0
    reason: str = ""


@dataclass
class AutoStopDecision:
    should_stop: bool = False
    reason: str = ""


class AutoTriggerMonitor:
    """Lightweight CPU-only auto-start & auto-stop detector (no YOLO per frame)."""

    def __init__(self, config: AnalyserConfig) -> None:
        self.config = config
        self._mog = cv2.createBackgroundSubtractorMOG2(
            history=90, varThreshold=28, detectShadows=False
        )
        self.reset_start_state()
        self.reset_stop_state()

    def reset_start_state(self) -> None:
        self._rest_since: Optional[float] = None
        self._leave_streak: int = 0
        self._ball_on_spot: bool = False
        self._kicker_detected: bool = False

    def reset_stop_state(self) -> None:
        self._record_start_ts: Optional[float] = None
        self._ball_exited_ts: Optional[float] = None

    def mark_recording_started(self, now_ts: Optional[float] = None) -> None:
        self._record_start_ts = time.perf_counter() if now_ts is None else float(now_ts)
        self._ball_exited_ts = None

    def _detect_ball_near_spot(
        self, frame_bgr: np.ndarray, ball_seed: BallSeed
    ) -> Tuple[bool, Optional[Tuple[float, float]]]:
        """Locate the ball near its clicked spot using HSV backprojection."""
        fh, fw = frame_bgr.shape[:2]
        scale = fw / float(ball_seed.frame_size[0]) if ball_seed.frame_size[0] else 1.0
        sx = ball_seed.point_xy[0] * scale
        sy = ball_seed.point_xy[1] * scale
        r = max(4.0, ball_seed.radius_px * scale)

        search_r = max(30.0, r * float(self.config.ball_roi_spot_radius_mult))
        x0 = max(0, int(math.floor(sx - search_r)))
        y0 = max(0, int(math.floor(sy - search_r)))
        x1 = min(fw, int(math.ceil(sx + search_r)))
        y1 = min(fh, int(math.ceil(sy + search_r)))
        if x1 <= x0 or y1 <= y0:
            return False, None

        crop = frame_bgr[y0:y1, x0:x1]
        hsv = _to_hsv(crop)
        bp = _backproject(hsv, ball_seed.hist)
        _, mask = cv2.threshold(bp, 35, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_pos: Optional[Tuple[float, float]] = None
        best_score = -1.0
        min_area = 0.2 * math.pi * r * r
        max_area = 4.5 * math.pi * r * r
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < min_area or area > max_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            cx = x0 + bx + bw * 0.5
            cy = y0 + by + bh * 0.5
            dist = math.hypot(cx - sx, cy - sy)
            score = 1.0 / (1.0 + dist / max(1.0, r))
            if score > best_score:
                best_score = score
                best_pos = (cx, cy)

        if best_pos is None:
            return False, None
        dist_from_spot = math.hypot(best_pos[0] - sx, best_pos[1] - sy)
        on_spot = dist_from_spot <= r * float(self.config.auto_ball_rest_radius_mult)
        return on_spot, best_pos

    def _detect_kicker_beside_spot(
        self, frame_bgr: np.ndarray, ball_seed: BallSeed, fg_mask: np.ndarray
    ) -> bool:
        """Lightweight CPU check for kicker presence beside the ball spot (MOG2 foreground)."""
        fh, fw = frame_bgr.shape[:2]
        scale = fw / float(ball_seed.frame_size[0]) if ball_seed.frame_size[0] else 1.0
        sx = ball_seed.point_xy[0] * scale
        sy = ball_seed.point_xy[1] * scale
        r = max(6.0, ball_seed.radius_px * scale)

        # Kicker stands/approaches beside & above the ball spot
        kx0 = max(0, int(sx - 8.0 * r))
        kx1 = min(fw, int(sx + 8.0 * r))
        ky0 = max(0, int(sy - 10.0 * r))
        ky1 = min(fh, int(sy + 2.0 * r))
        if kx1 <= kx0 or ky1 <= ky0:
            return False

        zone = fg_mask[ky0:ky1, kx0:kx1]
        # Exclude the immediate ball circle so a stationary ball alone doesn't count
        fg_frac = float(np.count_nonzero(zone)) / float(max(1, zone.size))
        return 0.02 <= fg_frac <= 0.65

    def step_auto_start(
        self,
        frame_bgr: np.ndarray,
        ball_seed: Optional[BallSeed],
        now_ts: Optional[float] = None,
        armed: bool = True,
        kicker_override: Optional[bool] = None,
    ) -> AutoStartDecision:
        """Evaluate whether AUTO / SEMI-AUTO start should fire on this frame."""
        ts = time.perf_counter() if now_ts is None else float(now_ts)
        if ball_seed is None:
            self.reset_start_state()
            return AutoStartDecision(reason="No ball selected")

        fg = self._mog.apply(frame_bgr)
        on_spot, ball_pos = self._detect_ball_near_spot(frame_bgr, ball_seed)
        kicker_ok = (
            bool(kicker_override)
            if kicker_override is not None
            else self._detect_kicker_beside_spot(frame_bgr, ball_seed, fg)
        )
        self._ball_on_spot = on_spot
        self._kicker_detected = kicker_ok

        fh, fw = frame_bgr.shape[:2]
        scale = fw / float(ball_seed.frame_size[0]) if ball_seed.frame_size[0] else 1.0
        sx = ball_seed.point_xy[0] * scale
        sy = ball_seed.point_xy[1] * scale
        r = max(4.0, ball_seed.radius_px * scale)

        if on_spot:
            if self._rest_since is None:
                self._rest_since = ts
            self._leave_streak = 0
            rest_elapsed = ts - self._rest_since
            return AutoStartDecision(
                should_start=False,
                ball_on_spot=True,
                kicker_detected=kicker_ok,
                leave_streak=0,
                rest_elapsed_sec=rest_elapsed,
                reason="Ball resting on spot",
            )

        rest_elapsed = (ts - self._rest_since) if self._rest_since is not None else 0.0
        rested_long_enough = rest_elapsed >= float(self.config.auto_ball_rest_sec)

        # Ball must leave the spot by a clear margin (or disappear from spot) for N consecutive frames
        clear_margin = r * float(self.config.auto_kick_leave_margin_mult)
        left_clearly = (
            ball_pos is None or math.hypot(ball_pos[0] - sx, ball_pos[1] - sy) >= clear_margin
        )

        if armed and rested_long_enough and kicker_ok and left_clearly:
            self._leave_streak += 1
        else:
            self._leave_streak = 0
            if not on_spot and not rested_long_enough:
                self._rest_since = None

        if self._leave_streak >= int(self.config.auto_kick_consec_frames):
            self.reset_start_state()
            return AutoStartDecision(
                should_start=True,
                ball_on_spot=False,
                kicker_detected=kicker_ok,
                leave_streak=int(self.config.auto_kick_consec_frames),
                rest_elapsed_sec=rest_elapsed,
                reason="Auto-kick detected",
            )

        return AutoStartDecision(
            should_start=False,
            ball_on_spot=on_spot,
            kicker_detected=kicker_ok,
            leave_streak=self._leave_streak,
            rest_elapsed_sec=rest_elapsed,
            reason="Waiting for clean kick",
        )

    def step_auto_stop(
        self,
        frame_bgr: Optional[np.ndarray],
        ball_seed: Optional[BallSeed],
        now_ts: Optional[float] = None,
        goal_x_px: Optional[float] = None,
    ) -> AutoStopDecision:
        """Evaluate whether AUTO stop should end recording."""
        ts = time.perf_counter() if now_ts is None else float(now_ts)
        if self._record_start_ts is None:
            self._record_start_ts = ts

        elapsed = ts - self._record_start_ts
        if elapsed >= float(self.config.auto_stop_max_record_sec):
            return AutoStopDecision(should_stop=True, reason="Max recording duration reached")

        if elapsed < float(self.config.auto_stop_min_record_sec):
            return AutoStopDecision(should_stop=False, reason="Below min recording duration")

        ball_exited = False
        if frame_bgr is not None and ball_seed is not None:
            on_spot, ball_pos = self._detect_ball_near_spot(frame_bgr, ball_seed)
            if not on_spot and ball_pos is None:
                ball_exited = True
            elif ball_pos is not None and goal_x_px is not None:
                # If ball reached or passed the goal x-coordinate
                fh, fw = frame_bgr.shape[:2]
                scale = fw / float(ball_seed.frame_size[0]) if ball_seed.frame_size[0] else 1.0
                sx = ball_seed.point_xy[0] * scale
                if (goal_x_px > sx and ball_pos[0] >= goal_x_px) or (
                    goal_x_px < sx and ball_pos[0] <= goal_x_px
                ):
                    ball_exited = True

        if ball_exited:
            if self._ball_exited_ts is None:
                self._ball_exited_ts = ts
            elif (ts - self._ball_exited_ts) >= float(self.config.auto_stop_after_exit_sec):
                return AutoStopDecision(should_stop=True, reason="Ball crossed/left frame")
        else:
            self._ball_exited_ts = None

        return AutoStopDecision(should_stop=False, reason="Recording active")


class BackgroundAnalysisQueue:
    """Runs penalty video analysis in a background worker so the booth stays responsive."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending_count: int = 0
        self._running: bool = False
        self._latest_report: Optional[Any] = None
        self._latest_error: Optional[str] = None
        self._last_job_id: int = 0

    def submit(self, fn: Callable[[], Any]) -> int:
        with self._lock:
            self._pending_count += 1
            self._last_job_id += 1
            job_id = self._last_job_id

        def _worker() -> None:
            with self._lock:
                self._running = True
            try:
                res = fn()
                with self._lock:
                    self._latest_report = res
                    self._latest_error = None
            except Exception as exc:
                with self._lock:
                    self._latest_error = str(exc)
            finally:
                with self._lock:
                    self._pending_count = max(0, self._pending_count - 1)
                    if self._pending_count == 0:
                        self._running = False

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return job_id

    @property
    def queue_size(self) -> int:
        with self._lock:
            return self._pending_count

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def pop_result(self) -> Tuple[Optional[Any], Optional[str]]:
        with self._lock:
            rep = self._latest_report
            err = self._latest_error
            self._latest_report = None
            self._latest_error = None
            return rep, err


def format_health_strip_html(
    camera_alive: bool,
    reconnecting: bool,
    fps: float,
    shift_result: Optional[ShiftCheckResult],
    ball_on_spot: bool,
    kicker_detected: bool,
    operator_mode: str,
    queue_size: int,
    output_dir: Path,
    min_recommended_fps: float = 25.0,
    min_free_disk_gb: float = 2.0,
) -> str:
    """Render an always-visible green/amber/red operator health strip."""
    try:
        free_gb = get_free_disk_space_gb(output_dir)
    except Exception:
        free_gb = -1.0

    def _pill(label: str, value: str, level: str) -> str:
        colors = {
            "green": ("#dcfce7", "#166534", "#86efac"),
            "amber": ("#fef3c7", "#92400e", "#fcd34d"),
            "red": ("#fee2e2", "#991b1b", "#fca5a5"),
        }
        bg, fg, bd = colors.get(level, colors["amber"])
        return (
            f"<span style='display:inline-block;padding:3px 9px;margin:2px;border-radius:999px;"
            f"background:{bg};color:{fg};border:1px solid {bd};font-size:12px;font-weight:600;'>"
            f"{label}: {value}</span>"
        )

    cam_lvl = "green" if camera_alive else ("amber" if reconnecting else "red")
    cam_txt = "OK" if camera_alive else ("Reconnecting..." if reconnecting else "Offline")

    fps_lvl = "green" if fps >= min_recommended_fps else ("amber" if fps > 0 else "red")
    fps_txt = f"{fps:.0f}" if fps > 0 else "--"

    if shift_result is None:
        steady_lvl, steady_txt = "amber", "Unchecked"
    elif shift_result.status == "STEADY":
        steady_lvl, steady_txt = "green", "Steady"
    elif shift_result.status == "SMALL_SHIFT":
        steady_lvl, steady_txt = "amber", f"Adjusted ({shift_result.magnitude_px:.1f}px)"
    else:
        steady_lvl, steady_txt = "red", shift_result.status

    ball_lvl = "green" if ball_on_spot else "amber"
    kicker_lvl = "green" if kicker_detected else "amber"
    q_lvl = "green" if queue_size == 0 else "amber"

    if free_gb < 0:
        disk_lvl, disk_txt = "amber", "?"
    elif free_gb >= min_free_disk_gb:
        disk_lvl, disk_txt = "green", f"{free_gb:.1f} GB"
    else:
        disk_lvl, disk_txt = "red", f"{free_gb:.2f} GB LOW"

    pills = [
        _pill("Camera", cam_txt, cam_lvl),
        _pill("FPS", fps_txt, fps_lvl),
        _pill("Steady", steady_txt, steady_lvl),
        _pill("Ball", "On Spot" if ball_on_spot else "Not on Spot", ball_lvl),
        _pill("Kicker", "Detected" if kicker_detected else "Waiting", kicker_lvl),
        _pill("Mode", operator_mode, "green"),
        _pill("Queue", str(queue_size), q_lvl),
        _pill("Disk", disk_txt, disk_lvl),
    ]
    return "<div style='display:flex;flex-wrap:wrap;gap:4px;padding:6px 0;'>" + "".join(pills) + "</div>"
