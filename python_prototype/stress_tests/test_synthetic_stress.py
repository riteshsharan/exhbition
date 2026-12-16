"""Deterministic CPU-only stress probes for the Python analyser.

Run from python_prototype with:
    python -m pytest -q stress_tests
"""

from __future__ import annotations

import importlib
import math
import random
import time
import tracemalloc
from pathlib import Path

import pytest


np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

W, H, FPS = 1280, 720, 30
POSTS = ((440.0, 460.0), (452.0, 270.0), (810.0, 385.0), (802.0, 270.0))
REST_HOLD_SEC = 1.0


def _check(name: str, parameters: object, expected: object, actual: object) -> None:
    print(f"[stress] {name}: parameters={parameters!r}; expected={expected!r}; actual={actual!r}")
    assert actual == expected, (
        f"{name}: parameters={parameters!r}; expected={expected!r}; actual={actual!r}"
    )


def _make_goal_cal(goal_height_m: float | None = None):
    goal_detector = importlib.import_module("goal_detector")
    calibration, message = goal_detector.build_goal_calibration_from_points(
        *POSTS, W, H, goal_height_m=goal_height_m
    )
    assert calibration is not None, f"goal calibration failed: {message}"
    return goal_detector, calibration


def _detection(goal_cal, uv: tuple[float, float], frame: int, flying: bool, speed: float = 300.0):
    from analysis_types import BallFrameDetection

    point = goal_cal.uv_to_px(uv, W, H)
    assert point is not None
    x, y = point
    return BallFrameDetection(
        frame_index=frame,
        timestamp_sec=frame / FPS,
        bbox_xyxy=(x - 14.0, y - 14.0, x + 14.0, y + 14.0),
        center_xy=point,
        confidence=0.95,
        speed_px_s=speed,
        smoothed_speed_px_s=speed,
        in_flight=flying,
        apparent_radius_px=14.0,
    )


def _goal_trajectory(goal_cal, target: tuple[float, float], *, frame_gap: int = 1):
    """Start on the kicker side, cross into the mouth, then decelerate inside."""
    u, v = target
    target_v = max(0.06, min(v, 0.88))
    points = [(u, -0.22), (u, -0.08)]
    points.extend((u, -0.08 + (target_v + 0.08) * step / 7.0) for step in range(1, 8))
    points.extend([(u, target_v)] * 8)
    dets = []
    frame = 0
    for index, point in enumerate(points):
        dets.append(_detection(goal_cal, point, frame, index > 0, speed=420.0 if index < 9 else 15.0))
        frame += frame_gap
    return dets


def _result(goal_detector, goal_cal, dets, seed_uv=(0.5, -0.22)):
    seed = goal_cal.uv_to_px(seed_uv, W, H)
    assert seed is not None
    return goal_detector.detect_goal_crossing(
        dets,
        goal_cal,
        W,
        H,
        ball_seed_xy=seed,
        ball_seed_radius_px=14.0,
        ball_seed_frame_size=(W, H),
    )


def _ball_frame(center: tuple[int, int], radius: int = 16):
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:] = (40, 120, 40)
    cv2.circle(frame, center, radius, (0, 140, 255), -1)
    return frame


@pytest.mark.parametrize("jitter_px", [0.0, 1.5, 3.0])
def test_rest_arming_jitter_within_one_second(jitter_px: float) -> None:
    """Record whether a resting ball survives the configured one-second hold."""
    from ball_tracker import create_ball_seed
    from booth_controller import AutoTriggerMonitor
    from config import AnalyserConfig

    rng = np.random.default_rng(20261216)
    config = AnalyserConfig(auto_ball_rest_sec=REST_HOLD_SEC)
    monitor = AutoTriggerMonitor(config)
    first = _ball_frame((200, 250))
    seed, message = create_ball_seed(first, (200, 250), radius_override=16.0)
    assert seed is not None, message

    decisions = []
    for frame_index in range(31):
        x = int(round(200 + rng.normal(0.0, jitter_px)))
        y = int(round(250 + rng.normal(0.0, jitter_px)))
        decision = monitor.step_auto_start(
            _ball_frame((x, y)),
            seed,
            now_ts=frame_index / FPS,
            armed=True,
            kicker_override=True,
        )
        decisions.append(decision)
    launch_decisions = [
        monitor.step_auto_start(
            np.zeros((360, 640, 3), dtype=np.uint8),
            seed,
            now_ts=(31 + i) / FPS,
            armed=True,
            kicker_override=True,
        )
        for i in range(3)
    ]

    result = {
        "rest_elapsed_sec": round(decisions[-1].rest_elapsed_sec, 3),
        "ball_on_spot": decisions[-1].ball_on_spot,
        "started_without_kick": any(item.should_start for item in decisions),
        "started_after_hold_and_leave": any(item.should_start for item in launch_decisions),
    }
    parameters = {"jitter_px_sigma": jitter_px, "seed": 20261216, "hold_sec": REST_HOLD_SEC}
    _check(
        "rest hold",
        parameters,
        {
            "held_at_least_one_second": True,
            "started_without_kick": False,
            "started_after_hold_and_leave": True,
        },
        {
            "held_at_least_one_second": result["rest_elapsed_sec"] >= REST_HOLD_SEC,
            "started_without_kick": result["started_without_kick"],
            "started_after_hold_and_leave": any(item.should_start for item in launch_decisions),
        },
    )


def test_five_pixel_bump_does_not_start_a_kick() -> None:
    from ball_tracker import create_ball_seed
    from booth_controller import AutoTriggerMonitor
    from config import AnalyserConfig

    monitor = AutoTriggerMonitor(AnalyserConfig(auto_ball_rest_sec=REST_HOLD_SEC))
    seed, message = create_ball_seed(_ball_frame((200, 250)), (200, 250), radius_override=16.0)
    assert seed is not None, message
    results = []
    for i in range(29):
        results.append(monitor.step_auto_start(_ball_frame((200, 250)), seed, i / FPS, True, True))
    for i in range(29, 34):
        center = (205, 250) if i == 29 else (200, 250)
        results.append(monitor.step_auto_start(_ball_frame(center), seed, i / FPS, True, True))
    params = {"step_px": 5, "rest_hold_sec": REST_HOLD_SEC, "fps": FPS, "seed": 20261216}
    _check("rest bump", params, False, any(result.should_start for result in results))


def test_ball_placed_at_new_position_does_not_auto_start() -> None:
    from ball_tracker import create_ball_seed
    from booth_controller import AutoTriggerMonitor
    from config import AnalyserConfig

    monitor = AutoTriggerMonitor(AnalyserConfig(auto_ball_rest_sec=REST_HOLD_SEC))
    seed, message = create_ball_seed(_ball_frame((200, 250)), (200, 250), radius_override=16.0)
    assert seed is not None, message
    decisions = [
        monitor.step_auto_start(
            np.zeros((360, 640, 3), dtype=np.uint8),
            seed,
            now_ts=i / FPS,
            armed=True,
            kicker_override=True,
        )
        for i in range(31)
    ]
    decisions.extend(
        monitor.step_auto_start(
            _ball_frame((300, 250)),
            seed,
            now_ts=(31 + i) / FPS,
            armed=True,
            kicker_override=True,
        )
        for i in range(31)
    )
    params = {"new_position_px": (300, 250), "original_position_px": (200, 250), "seed": 20261216}
    _check("hand-placed ball", params, False, any(item.should_start for item in decisions))


@pytest.mark.parametrize("target_v", [0.08, 0.50, 0.85])
def test_centre_ground_mid_and_airborne_goals(target_v: float) -> None:
    goal_detector, goal_cal = _make_goal_cal()
    detections = _goal_trajectory(goal_cal, (0.50, target_v))
    actual = _result(goal_detector, goal_cal, detections).status
    _check("centre goal verdict", {"u": 0.50, "v": target_v, "frames": len(detections)}, "GOAL", actual)


@pytest.mark.parametrize("target_u", [-0.12, 1.12])
def test_outside_left_and_right_posts_is_not_goal(target_u: float) -> None:
    goal_detector, goal_cal = _make_goal_cal()
    detections = [
        _detection(goal_cal, (target_u, v), i, i > 0, speed=350.0)
        for i, v in enumerate([-0.25, -0.05, 0.08])
    ]
    actual = _result(goal_detector, goal_cal, detections).status
    _check("outside-post verdict", {"u": target_u, "v": 0.08}, "NO_GOAL", actual)


def test_over_crossbar_is_not_goal_when_height_is_calibrated() -> None:
    goal_detector, goal_cal = _make_goal_cal(goal_height_m=2.44)
    detections = [
        _detection(goal_cal, (0.50, v), i, i > 0, speed=600.0)
        for i, v in enumerate([-0.20, 0.15, 0.82, 1.22])
    ]
    result = _result(goal_detector, goal_cal, detections)
    _check(
        "above-crossbar verdict",
        {"goal_height_m": 2.44, "trajectory_v": [-0.20, 0.15, 0.82, 1.22]},
        "NO_GOAL",
        result.status,
    )
    _check("above-crossbar reason", {"entry_mode": result.entry_mode}, "over_crossbar", result.entry_mode)


def test_ball_moving_back_toward_kicker_is_not_goal() -> None:
    goal_detector, goal_cal = _make_goal_cal()
    detections = [
        _detection(goal_cal, (0.50, v), i, i > 0, speed=300.0)
        for i, v in enumerate([0.38, 0.20, 0.04, -0.12])
    ]
    result = _result(goal_detector, goal_cal, detections)
    _check("reverse crossing", {"direction": "goal-to-kicker", "v": [0.38, 0.20, 0.04, -0.12]}, "NO_GOAL", result.status)


def test_fast_one_frame_goal_opening_jump_is_detected_or_flagged_uncertain() -> None:
    goal_detector, goal_cal = _make_goal_cal()
    detections = [
        _detection(goal_cal, (0.50, -0.25), 0, False, speed=900.0),
        _detection(goal_cal, (0.50, 0.65), 1, True, speed=900.0),
    ]
    result = _result(goal_detector, goal_cal, detections)
    params = {"from_uv": (0.50, -0.25), "to_uv": (0.50, 0.65), "frame_delta": 1}
    print(f"[stress] fast one-frame crossing: parameters={params!r}; expected=GOAL or UNCERTAIN; actual={result.to_display_dict()!r}")
    assert result.status in {"GOAL", "UNCERTAIN"}, (
        f"fast one-frame crossing: parameters={params!r}; actual={result.to_display_dict()!r}"
    )


def test_ball_lost_near_goal_reports_verdict_and_diagnostics() -> None:
    goal_detector, goal_cal = _make_goal_cal()
    detections = _goal_trajectory(goal_cal, (0.50, 0.22), frame_gap=6)
    result = _result(goal_detector, goal_cal, detections)
    params = {"missing_frames_between_detections": 5, "last_uv": (0.50, 0.22)}
    print(
        f"[stress] lost-near-goal: parameters={params!r}; actual={result.to_display_dict()!r}; "
        "code-comment rule: unclear monocular path should be UNCERTAIN"
    )
    assert result.status in {"GOAL", "NO_GOAL", "UNCERTAIN"}


@pytest.mark.parametrize("drop_ratio", [0.05, 0.20, 0.40])
def test_random_dropped_frames_do_not_crash_or_return_invalid_status(drop_ratio: float) -> None:
    goal_detector, goal_cal = _make_goal_cal()
    original = _goal_trajectory(goal_cal, (-0.12, 0.08))
    rng = random.Random(20261216)
    drop_count = round(len(original) * drop_ratio)
    drop_indices = set(rng.sample(range(len(original)), drop_count))
    retained = [det for i, det in enumerate(original) if i not in drop_indices]
    result = _result(goal_detector, goal_cal, retained)
    params = {
        "drop_ratio": drop_ratio,
        "seed": 20261216,
        "dropped_indices": sorted(drop_indices),
        "remaining_frames": len(retained),
    }
    print(f"[stress] dropped frames: parameters={params!r}; actual={result.to_display_dict()!r}")
    assert result.status in {"NO_GOAL", "UNCERTAIN"}, (
        f"dropped frames: parameters={params!r}; actual={result.to_display_dict()!r}"
    )


@pytest.mark.parametrize("jitter_ms", [0, 30, 60, 120])
def test_speed_error_under_timestamp_arrival_jitter(jitter_ms: int) -> None:
    from analysis_types import BallFrameDetection
    from ball_detector import compute_ball_kinematics

    seed = 20261216
    rng = np.random.default_rng(seed)
    true_speed_px_s = 360.0
    detections = []
    previous_ts = -1.0
    for i in range(30):
        true_ts = i / FPS
        perturbation = float(rng.uniform(-jitter_ms, jitter_ms)) / 1000.0
        observed_ts = max(previous_ts + 0.001, true_ts + perturbation)
        previous_ts = observed_ts
        x = true_speed_px_s * true_ts
        detections.append(
            BallFrameDetection(
                frame_index=i,
                timestamp_sec=observed_ts,
                bbox_xyxy=(x - 7, 100 - 7, x + 7, 100 + 7),
                center_xy=(x, 100.0),
                confidence=0.95,
                in_flight=True,
                apparent_radius_px=7.0,
            )
        )
    summary = compute_ball_kinematics(
        detections, W, H, len(detections), True, launch_frame=0, smooth_window=5
    )
    valid_speeds = [
        det.smoothed_speed_px_s
        for det in summary.detections.values()
        if det.smoothed_speed_px_s is not None
    ]
    errors_pct = [
        abs(speed - true_speed_px_s) / true_speed_px_s * 100.0
        for speed in valid_speeds
    ]
    actual_speed = summary.peak_speed_px_s or 0.0
    mean_error = sum(errors_pct) / len(errors_pct) if errors_pct else math.inf
    worst_error = max(errors_pct, default=math.inf)
    err_pct = abs(actual_speed - true_speed_px_s) / true_speed_px_s * 100.0
    params = {"jitter_ms": jitter_ms, "seed": seed, "true_speed_px_s": true_speed_px_s}
    print(f"[stress] timestamp speed: parameters={params!r}; mean_error_pct={mean_error:.2f}; worst_error_pct={worst_error:.2f}; peak_error_pct={err_pct:.2f}; actual_speed_px_s={actual_speed:.2f}")
    assert math.isfinite(actual_speed) and actual_speed > 0.0, (
        f"timestamp speed: parameters={params!r}; actual_speed_px_s={actual_speed!r}"
    )


def test_ten_thousand_frames_without_ball_remain_bounded_and_responsive() -> None:
    from ball_tracker import ClickedBallTracker, create_ball_seed

    seed_frame = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.circle(seed_frame, (80, 120), 8, (0, 140, 255), -1)
    seed, message = create_ball_seed(seed_frame, (80, 120), radius_override=8.0)
    assert seed is not None, message
    tracker = ClickedBallTracker(seed, 320, 180)
    noise_rng = np.random.default_rng(20261216)
    no_ball = noise_rng.integers(0, 12, size=(180, 320, 3), dtype=np.uint8)

    tracemalloc.start()
    before_current, _ = tracemalloc.get_traced_memory()
    start = time.perf_counter()
    for frame_index in range(10_000):
        tracker.update(no_ball, frame_index, frame_index / FPS)
    duration = time.perf_counter() - start
    after_current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    growth_mb = max(0, after_current - before_current) / (1024 * 1024)
    params = {"frames": 10_000, "frame_size": (320, 180), "seed": 20261216}
    actual = {"python_heap_growth_mb": round(growth_mb, 2), "peak_mb": round(peak / (1024 * 1024), 2), "duration_sec": round(duration, 2)}
    print(f"[stress] long session: parameters={params!r}; actual={actual!r}")
    assert growth_mb < 50.0 and duration < 120.0, (
        f"long session: parameters={params!r}; actual={actual!r}"
    )


def test_camera_read_disconnect_is_controlled() -> None:
    from camera_capture import _LatestFrameReader

    class FailedCapture:
        def read(self):
            return False, None

        def get(self, _prop):
            return 0.0

    reader = _LatestFrameReader(FailedCapture())
    reader.start()
    time.sleep(0.03)
    reader.stop()
    params = {"read_result": (False, None), "duration_ms": 30}
    _check("camera disconnect", params, True, reader._read_errors > 0)


def test_empty_corrupt_and_missing_calibration_fail_safe(tmp_path: Path) -> None:
    from session_state import load_session_calibration

    cases = {
        "missing": tmp_path / "missing.json",
        "empty": tmp_path / "empty.json",
        "corrupt": tmp_path / "corrupt.json",
    }
    cases["empty"].write_text("", encoding="utf-8")
    cases["corrupt"].write_text("{broken", encoding="utf-8")
    actual = {name: load_session_calibration(path) for name, path in cases.items()}
    params = {name: str(path) for name, path in cases.items()}
    _check("invalid calibration", params, {"missing": None, "empty": None, "corrupt": None}, actual)
    _check(
        "invalid calibration message",
        params,
        True,
        False,  # Current loader returns None and does not expose a diagnostic string.
    )


def test_slow_kick_ten_kmh_over_six_tenths_seconds_returns_result() -> None:
    from ball_tracker import create_ball_seed
    from booth_controller import AutoTriggerMonitor
    from calibration import CalibrationData
    from config import AnalyserConfig

    goal_detector, goal_cal = _make_goal_cal()
    monitor = AutoTriggerMonitor(AnalyserConfig(auto_ball_rest_sec=REST_HOLD_SEC))
    seed_frame = _ball_frame((200, 250))
    seed, message = create_ball_seed(seed_frame, (200, 250), radius_override=16.0)
    assert seed is not None, message
    for i in range(31):
        monitor.step_auto_start(seed_frame, seed, now_ts=i / FPS, armed=True, kicker_override=True)
    launch_decisions = [
        monitor.step_auto_start(
            np.zeros((360, 640, 3), dtype=np.uint8),
            seed,
            now_ts=(31 + i) / FPS,
            armed=True,
            kicker_override=True,
        )
        for i in range(3)
    ]
    start = goal_cal.uv_to_px((0.50, -0.95), W, H)
    finish = goal_cal.uv_to_px((0.50, 0.22), W, H)
    assert start is not None and finish is not None
    distance_px = math.dist(start, finish)
    duration_sec = 0.6
    reference_length_m = (10.0 / 3.6) * duration_sec * 100.0 / distance_px
    calibration = CalibrationData((0.0, 0.0), (100.0, 0.0), reference_length_m)
    speed_kmh = calibration.px_per_sec_to_km_per_h(distance_px / duration_sec)
    detections = []
    for i in range(19):
        fraction = min(1.0, i / 15.0)
        v = -0.95 + (0.22 + 0.95) * fraction
        if i >= 15:
            v = 0.22
        detections.append(
            _detection(
                goal_cal,
                (0.50, v),
                i,
                i > 0,
                speed=distance_px / duration_sec if i < 15 else 10.0,
            )
        )
    result = _result(goal_detector, goal_cal, detections, seed_uv=(0.50, -0.95))
    params = {"speed_kmh_approx": round(speed_kmh or 0, 2), "flight_sec": duration_sec, "frames": len(detections)}
    actual = {
        "speed_kmh": round(speed_kmh or 0.0, 2),
        "triggered": any(decision.should_start for decision in launch_decisions),
        "verdict": result.status,
    }
    expected = {"speed_range_kmh": (7.0, 13.0), "triggered": True, "verdict": "GOAL"}
    print(f"[stress] slow kick: parameters={params!r}; expected={expected!r}; actual={actual!r}")
    assert (
        speed_kmh is not None
        and 7.0 <= speed_kmh <= 13.0
        and actual["triggered"] is True
        and result.status == "GOAL"
    ), (
        f"slow kick: parameters={params!r}; expected={expected!r}; actual={actual!r}"
    )
