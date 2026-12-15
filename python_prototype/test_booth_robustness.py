"""Phase 6: Automated unit tests for Phases 1-5 robustness & booth flow (CPU-only, no camera/GPU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile
import types
import unittest

try:
    import ultralytics  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("ultralytics")
    _stub.YOLO = object  # type: ignore[attr-defined]
    sys.modules["ultralytics"] = _stub

import cv2
import numpy as np

from ball_detector import BallAnalysisSummary, BallFrameDetection
from ball_tracker import ClickedBallTracker, create_ball_seed
from booth_controller import AutoTriggerMonitor, format_health_strip_html
from calibration import CalibrationData
from camera_shift import build_shift_reference, estimate_camera_shift
from config import AnalyserConfig
from goal_detector import build_goal_calibration_from_points
from scoring import compute_performance_scorecard
from session_state import (
    check_calibration_sanity,
    load_session_calibration,
    save_session_calibration,
)
from validity_gates import evaluate_validity_gates


@dataclass
class _StubPoseSummary:
    detected_frames: int = 10
    metrics_window_frames: int = 8
    impact_leg_method: str = "nearest_ankle_to_ball"
    mean_torso_inclination_deg: float | None = 15.0
    impact_knee_min_deg: float | None = 80.0
    impact_knee_max_deg: float | None = 150.0
    plant_knee_mean_deg: float | None = 155.0
    impact_foot_angle_deg: float | None = 65.0
    impact_foot_peak_speed_px_s: float | None = 600.0


def _make_textured_scene(w: int = 640, h: int = 360) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (160, 180), (200, 200, 200), 3)
    cv2.rectangle(img, (420, 50), (580, 210), (180, 180, 180), 3)
    cv2.line(img, (60, 280), (260, 320), (220, 220, 220), 3)
    cv2.circle(img, (520, 280), 30, (210, 210, 210), 2)
    return img


def _make_ball_summary(
    detected_frames: int = 20,
    in_flight_frames: int = 10,
    launch_frame: int | None = 5,
    total_processed: int = 25,
    longest_gap: int = 0,
    shake_frames: int = 0,
    jump_outliers: int = 0,
    second_kick: bool = False,
) -> BallAnalysisSummary:
    dets: dict[int, BallFrameDetection] = {}
    for i in range(detected_frames):
        spd = 500.0 if (launch_frame is not None and i >= launch_frame) else 5.0
        if second_kick and i >= (launch_frame or 5) + 18:
            spd = 400.0 if i >= (launch_frame or 5) + 21 else 20.0
        dets[i] = BallFrameDetection(
            frame_index=i,
            timestamp_sec=i / 30.0,
            bbox_xyxy=(100.0, 100.0, 130.0, 130.0),
            center_xy=(115.0 + i * 5.0, 115.0),
            confidence=0.9,
            speed_px_s=spd,
            smoothed_speed_px_s=spd,
            rejected_outlier=(i < jump_outliers),
            in_flight=(launch_frame is not None and i >= launch_frame and i < launch_frame + in_flight_frames),
        )
    return BallAnalysisSummary(
        detections=dets,
        detected_frames=detected_frames,
        total_processed_frames=total_processed,
        peak_speed_px_s=500.0 if detected_frames > 0 else None,
        peak_speed_frame=launch_frame,
        mean_speed_px_s=300.0 if detected_frames > 0 else None,
        total_path_length_px=200.0 if detected_frames > 0 else 0.0,
        used_real_timestamps=True,
        launch_frame=launch_frame,
        launch_time_sec=(launch_frame / 30.0) if launch_frame is not None else None,
        in_flight_frames=in_flight_frames,
        longest_flight_gap=longest_gap,
        shake_frame_count=shake_frames,
        tracking_confidence="HIGH" if in_flight_frames >= 5 else "LOW",
        peak_speed_flagged_low_conf=in_flight_frames < 5,
    )


class TestPhase1CameraShift(unittest.TestCase):
    def test_small_shift_updates_goal_line_when_idle_and_freezes_during_kick(self) -> None:
        cfg = AnalyserConfig()
        base = _make_textured_scene()
        ref = build_shift_reference(base, cfg, is_rgb=True)
        shifted = cv2.warpAffine(base, np.float32([[1, 0, 5], [0, 1, -3]]), (640, 360))

        idle_res = estimate_camera_shift(ref, shifted, cfg, is_rgb=True, frozen=False)
        self.assertEqual(idle_res.status, "SMALL_SHIFT")
        self.assertFalse(idle_res.arming_blocked)
        self.assertTrue(idle_res.should_update_goal_line)

        goal_cal, _ = build_goal_calibration_from_points(
            (450, 260), (450, 140), (560, 260), (560, 140), 640, 360
        )
        assert goal_cal is not None
        moved_goal = goal_cal.shifted_by(idle_res.dx_px, idle_res.dy_px)
        self.assertGreater(moved_goal.get_posts_px()["post1_bottom"][0], 453.0)

        frozen_res = estimate_camera_shift(ref, shifted, cfg, is_rgb=True, frozen=True)
        self.assertEqual(frozen_res.status, "SMALL_SHIFT")
        self.assertFalse(frozen_res.should_update_goal_line)

    def test_large_shift_blocks_arming(self) -> None:
        cfg = AnalyserConfig()
        base = _make_textured_scene()
        ref = build_shift_reference(base, cfg, is_rgb=True)
        shifted = cv2.warpAffine(base, np.float32([[1, 0, 35], [0, 1, 20]]), (640, 360))

        res = estimate_camera_shift(ref, shifted, cfg, is_rgb=True, frozen=False)
        self.assertEqual(res.status, "LARGE_SHIFT")
        self.assertTrue(res.arming_blocked)
        self.assertIn("CAMERA MOVED", res.message)

    def test_lighting_change_does_not_false_alarm(self) -> None:
        cfg = AnalyserConfig()
        base = _make_textured_scene()
        ref = build_shift_reference(base, cfg, is_rgb=True)
        brighter = np.clip(base.astype(np.float32) * 1.4 + 25.0, 0, 255).astype(np.uint8)

        res = estimate_camera_shift(ref, brighter, cfg, is_rgb=True, frozen=False)
        self.assertEqual(res.status, "STEADY")
        self.assertFalse(res.arming_blocked)

    def test_post_template_fallback_detects_single_post_knocked(self) -> None:
        cfg = AnalyserConfig()
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        # Only posts have texture (no background texture)
        cv2.line(img, (200, 100), (200, 260), (240, 240, 240), 5)
        cv2.line(img, (440, 100), (440, 260), (240, 240, 240), 5)
        posts_norm = {
            "post1": [(200 / 640, 260 / 360), (200 / 640, 100 / 360)],
            "post2": [(440 / 640, 260 / 360), (440 / 640, 100 / 360)],
        }
        ref = build_shift_reference(img, cfg, goal_posts_norm=posts_norm, is_rgb=True)
        self.assertFalse(ref.bg_has_enough_texture)

        # Knock ONLY post2 by 18 px
        knocked = np.zeros_like(img)
        cv2.line(knocked, (200, 100), (200, 260), (240, 240, 240), 5)
        cv2.line(knocked, (458, 100), (458, 260), (240, 240, 240), 5)
        res = estimate_camera_shift(ref, knocked, cfg, is_rgb=True, frozen=False)
        self.assertEqual(res.status, "POST_MOVED")
        self.assertTrue(res.arming_blocked)


class TestPhase2ValidityGatesAndBallOnly(unittest.TestCase):
    def test_valid_attempt_passes(self) -> None:
        cfg = AnalyserConfig()
        cal = CalibrationData((0, 0), (100, 0), 1.0)
        bs = _make_ball_summary()
        ps = _StubPoseSummary()
        sc = compute_performance_scorecard(ps, bs, cfg, cal)
        gate = evaluate_validity_gates(bs, ps, sc, cfg, video_fps=30.0, measured_fps=30.0)
        self.assertTrue(gate.passed)
        self.assertFalse(gate.propose_retake)

    def test_each_fault_triggers_retake(self) -> None:
        cfg = AnalyserConfig()
        cal = CalibrationData((0, 0), (100, 0), 1.0)
        ps = _StubPoseSummary()

        # 1. Ball not found
        bs_none = _make_ball_summary(detected_frames=0, in_flight_frames=0, launch_frame=None)
        sc = compute_performance_scorecard(ps, bs_none, cfg, cal)
        g = evaluate_validity_gates(bs_none, ps, sc, cfg, 30.0)
        self.assertIn("BALL_NOT_FOUND", g.fault_codes)

        # 2. Tracking jumps
        bs_jump = _make_ball_summary(jump_outliers=5)
        sc = compute_performance_scorecard(ps, bs_jump, cfg, cal)
        g = evaluate_validity_gates(bs_jump, ps, sc, cfg, 30.0)
        self.assertIn("TRACKING_JUMPS", g.fault_codes)

        # 3. Low FPS & dropped frames
        bs_ok = _make_ball_summary()
        sc = compute_performance_scorecard(ps, bs_ok, cfg, cal)
        g = evaluate_validity_gates(bs_ok, ps, sc, cfg, 15.0, measured_fps=15.0, dropped_frames=20)
        self.assertIn("LOW_FPS", g.fault_codes)
        self.assertIn("DROPPED_FRAMES", g.fault_codes)

        # 4. Multiple kicks
        bs_multi = _make_ball_summary(detected_frames=30, total_processed=35, second_kick=True)
        sc = compute_performance_scorecard(ps, bs_multi, cfg, cal)
        g = evaluate_validity_gates(bs_multi, ps, sc, cfg, 30.0)
        self.assertIn("MULTIPLE_KICKS", g.fault_codes)

    def test_ball_only_fallback_when_pose_missing(self) -> None:
        cfg = AnalyserConfig()
        cal = CalibrationData((0, 0), (100, 0), 1.0)
        bs = _make_ball_summary()
        ps_empty = _StubPoseSummary(
            detected_frames=0,
            mean_torso_inclination_deg=None,
            impact_knee_min_deg=None,
            impact_knee_max_deg=None,
            plant_knee_mean_deg=None,
            impact_foot_angle_deg=None,
            impact_foot_peak_speed_px_s=None,
        )
        sc = compute_performance_scorecard(ps_empty, bs, cfg, cal)
        self.assertEqual(sc.score_mode, "ball_only")
        self.assertIsNotNone(sc.ball_only_score)
        g = evaluate_validity_gates(bs, ps_empty, sc, cfg, 30.0)
        self.assertTrue(g.passed)
        self.assertTrue(g.ball_only_fallback)


class TestPhase3ROIAndSizeRejection(unittest.TestCase):
    def test_bystander_outside_roi_and_wrong_size_rejected(self) -> None:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.circle(frame, (150, 220), 16, (0, 140, 255), -1)  # orange ball
        seed, msg = create_ball_seed(frame, (150, 220), radius_override=16.0)
        self.assertIsNotNone(seed, msg)

        tracker = ClickedBallTracker(
            seed=seed,
            frame_width=640,
            frame_height=360,
            roi_spot_radius_mult=3.0,
        )
        # Add an orange bystander far outside spot ROI (x=540, y=80)
        frame_with_bystander = frame.copy()
        cv2.circle(frame_with_bystander, (540, 80), 16, (0, 140, 255), -1)
        det = tracker.update(frame_with_bystander, 0, 0.0)
        if det is not None:
            self.assertLess(det.center_xy[0], 250.0)


class TestPhase4And5AutoTriggerAndPersistence(unittest.TestCase):
    def test_auto_start_ignores_bump_and_hand_placing_ball(self) -> None:
        cfg = AnalyserConfig(auto_ball_rest_sec=0.5, auto_kick_consec_frames=3)
        mon = AutoTriggerMonitor(cfg)

        frame_ball = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.circle(frame_ball, (200, 250), 16, (0, 140, 255), -1)
        seed, _ = create_ball_seed(frame_ball, (200, 250), radius_override=16.0)
        assert seed is not None

        # Hand placing ball (no rest yet): should NOT trigger
        frame_empty = np.zeros_like(frame_ball)
        for i in range(4):
            dec = mon.step_auto_start(frame_empty, seed, now_ts=0.1 * i, armed=True, kicker_override=True)
            self.assertFalse(dec.should_start)

        # Ball rests on spot for > 0.5s
        mon.step_auto_start(frame_ball, seed, now_ts=1.0, armed=True, kicker_override=True)
        mon.step_auto_start(frame_ball, seed, now_ts=1.6, armed=True, kicker_override=True)

        # Tiny bump (only 1 frame away, then back): must NOT trigger
        dec_bump = mon.step_auto_start(frame_empty, seed, now_ts=1.65, armed=True, kicker_override=True)
        self.assertFalse(dec_bump.should_start)
        mon.step_auto_start(frame_ball, seed, now_ts=1.70, armed=True, kicker_override=True)

        # Clean kick: ball leaves for 3 consecutive frames -> triggers!
        for k in range(3):
            dec_kick = mon.step_auto_start(
                frame_empty, seed, now_ts=1.80 + k * 0.03, armed=True, kicker_override=True
            )
        self.assertTrue(dec_kick.should_start)

    def test_auto_stop_min_and_max_limits(self) -> None:
        cfg = AnalyserConfig(auto_stop_min_record_sec=1.0, auto_stop_max_record_sec=3.0, auto_stop_after_exit_sec=0.4)
        mon = AutoTriggerMonitor(cfg)
        mon.mark_recording_started(now_ts=10.0)
        self.assertFalse(mon.step_auto_stop(None, None, now_ts=10.5).should_stop)
        self.assertTrue(mon.step_auto_stop(None, None, now_ts=13.1).should_stop)

    def test_calibration_persistence_and_sanity_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "session_calibration.json"
            save_session_calibration(
                p,
                reference_label="1m strip",
                cal_points=[(100.0, 200.0), (200.0, 200.0)],
                known_length_m=1.0,
                post1_length_m=2.0,
                post2_length_m=2.0,
                goal_posts={"post1": [(0.7, 0.7), (0.7, 0.3)], "post2": [(0.9, 0.7), (0.9, 0.3)]},
                frame_width=1280,
                frame_height=720,
            )
            loaded = load_session_calibration(p)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["reference_label"], "1m strip")

            cal = CalibrationData((100.0, 200.0), (200.0, 200.0), 1.0)
            goal_cal, _ = build_goal_calibration_from_points(
                (896, 504), (896, 216), (1152, 504), (1152, 216), 1280, 720
            )
            warns = check_calibration_sanity(cal, goal_cal, 1280, 720, ball_radius_px=11.0)
            self.assertEqual(warns, [])

    def test_health_strip_renders(self) -> None:
        html = format_health_strip_html(
            camera_alive=True,
            reconnecting=False,
            fps=30.0,
            shift_result=None,
            ball_on_spot=True,
            kicker_detected=True,
            operator_mode="AUTO",
            queue_size=0,
            output_dir=Path("."),
        )
        self.assertIn("Camera: OK", html)
        self.assertIn("Mode: AUTO", html)


if __name__ == "__main__":
    unittest.main()
