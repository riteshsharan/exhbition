"""Unit tests for geometry, calibration, kick window, smoothing, impact leg, impact foot angle, and scoring.

Runs completely offline with no camera, no GPU, and no YOLO model weights loaded:
    python -m unittest test_pipeline.py -v
"""

import math
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock
import numpy as np

from ball_detector import (
    BallFrameDetection,
    compute_ball_kinematics,
    detect_kick_window,
    smooth_trajectory_speeds,
)
from calibration import (
    BALL_SIZE_FALLBACK_LABEL,
    build_ball_size_calibration,
    build_calibration_from_points,
    resolve_effective_calibration,
)
from camera_capture import cleanup_old_sessions
from config import AnalyserConfig, COCO_KEYPOINTS
from goal_detector import (
    GoalCalibrationData,
    build_goal_calibration_from_points,
    detect_goal_crossing,
)
from pose_analyser import (
    AsyncPoseWorker,
    PoseAnalyser,
    PoseFrameMetrics,
    _SHARED_ANALYSERS,
    apply_median_keypoint_smoothing,
    calculate_impact_foot_angle_deg,
    calculate_three_point_angle,
    calculate_torso_inclination_deg,
    draw_pose_skeleton,
    get_shared_pose_analyser,
    load_yolo_pose_model,
    select_kicker_index,
    summarise_pose_sequence,
)
from scoring import compute_performance_scorecard


class _FakeTensor:
    """Minimal tensor stub returning numpy arrays via .cpu().numpy()."""

    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr, dtype=np.float64)

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeKeypoints:
    def __init__(self, xy: np.ndarray, conf: np.ndarray):
        self.xy = _FakeTensor(xy)
        self.conf = _FakeTensor(conf)
        self._n = len(xy)

    def __len__(self) -> int:
        return self._n


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray):
        self.xyxy = _FakeTensor(xyxy)
        self._n = len(xyxy)

    def __len__(self) -> int:
        return self._n


class _MockYoloPoseModel:
    """Drop-in mock for ultralytics.YOLO so PoseAnalyser tests run without ultralytics."""

    def __init__(self, xy: np.ndarray, conf: np.ndarray, boxes: np.ndarray):
        self.xy = xy
        self.conf = conf
        self.boxes = boxes
        self.calls = []

    def predict(self, source, imgsz=320, verbose=False, device="cpu", conf=0.25):
        self.calls.append({"imgsz": imgsz, "device": device, "conf": conf})
        res = types.SimpleNamespace(
            keypoints=_FakeKeypoints(self.xy, self.conf),
            boxes=_FakeBoxes(self.boxes),
        )
        return [res]


def _make_pose_frame(
    frame_index: int,
    t_sec: float,
    left_ankle=(280.0, 560.0),
    right_ankle=(360.0, 580.0),
    left_knee=(295.0, 460.0),
    right_knee=(355.0, 460.0),
    left_hip=(305.0, 340.0),
    right_hip=(345.0, 340.0),
    shoulder_dx: float = 0.0,
    left_knee_angle: float = 95.0,
    right_knee_angle: float = 160.0,
) -> PoseFrameMetrics:
    xy = np.zeros((17, 2), dtype=np.float64)
    conf = np.full(17, 0.9, dtype=np.float64)
    xy[COCO_KEYPOINTS["left_shoulder"]] = [300.0 + shoulder_dx, 200.0]
    xy[COCO_KEYPOINTS["right_shoulder"]] = [350.0 + shoulder_dx, 200.0]
    xy[COCO_KEYPOINTS["left_hip"]] = list(left_hip)
    xy[COCO_KEYPOINTS["right_hip"]] = list(right_hip)
    xy[COCO_KEYPOINTS["left_knee"]] = list(left_knee)
    xy[COCO_KEYPOINTS["right_knee"]] = list(right_knee)
    xy[COCO_KEYPOINTS["left_ankle"]] = list(left_ankle)
    xy[COCO_KEYPOINTS["right_ankle"]] = list(right_ankle)
    return PoseFrameMetrics(
        frame_index=frame_index,
        timestamp_sec=t_sec,
        keypoints_xy=xy,
        keypoints_conf=conf,
        torso_inclination_deg=calculate_torso_inclination_deg(xy, conf, 0.5),
        _left_knee_angle_deg=left_knee_angle,
        _right_knee_angle_deg=right_knee_angle,
    )


class TestPenaltyPipeline(unittest.TestCase):
    def test_three_point_right_angle(self):
        angle = calculate_three_point_angle((0.0, 1.0), (0.0, 0.0), (1.0, 0.0))
        self.assertIsNotNone(angle)
        self.assertAlmostEqual(angle, 90.0, places=3)

    def test_impact_foot_angle_calculation(self):
        # Vertical shank pointing straight down => 90 deg
        self.assertAlmostEqual(
            calculate_impact_foot_angle_deg((300.0, 400.0), (300.0, 500.0)),
            90.0,
            places=3,
        )
        # Horizontal shank (either kicking direction) => 0 deg
        self.assertAlmostEqual(
            calculate_impact_foot_angle_deg((300.0, 400.0), (400.0, 400.0)),
            0.0,
            places=3,
        )
        self.assertAlmostEqual(
            calculate_impact_foot_angle_deg((300.0, 400.0), (200.0, 400.0)),
            0.0,
            places=3,
        )
        # 45 deg downward (both left-to-right and right-to-left) => 45 deg
        self.assertAlmostEqual(
            calculate_impact_foot_angle_deg((300.0, 400.0), (380.0, 480.0)),
            45.0,
            places=3,
        )
        self.assertAlmostEqual(
            calculate_impact_foot_angle_deg((300.0, 400.0), (220.0, 480.0)),
            45.0,
            places=3,
        )
        # Zero-length vector => None
        self.assertIsNone(calculate_impact_foot_angle_deg((300.0, 400.0), (300.0, 400.0)))

    def test_calibration_math_and_ball_size_fallback(self):
        # 2.0 metres spanning 200 pixels => 0.01 m/px
        op_cal = build_calibration_from_points((100, 100), (300, 100), 2.0, "2m floor tape")
        self.assertIsNotNone(op_cal)
        self.assertFalse(op_cal.is_fallback)
        self.assertAlmostEqual(op_cal.pixel_to_metre_ratio, 0.01, places=5)
        self.assertAlmostEqual(op_cal.px_per_sec_to_m_per_sec(1000.0), 10.0, places=4)
        self.assertAlmostEqual(op_cal.px_per_sec_to_km_per_h(1000.0), 36.0, places=4)

        # Invalid operator calibration returns None
        bad_cal = build_calibration_from_points((100, 100), (100, 100), 2.0)
        self.assertIsNone(bad_cal)

        # Ball-size fallback: r=22 px -> diameter=44 px -> 0.22 m / 44 px = 0.005 m/px
        ball_cal = build_ball_size_calibration(ball_radius_px=22.0, ball_diameter_m=0.22)
        self.assertIsNotNone(ball_cal)
        self.assertTrue(ball_cal.is_fallback)
        self.assertEqual(ball_cal.source_kind, "ball_size_fallback")
        self.assertEqual(ball_cal.scale_description, BALL_SIZE_FALLBACK_LABEL)
        self.assertAlmostEqual(ball_cal.pixel_to_metre_ratio, 0.005, places=6)

        # Operator calibration strictly takes priority over ball-size fallback
        eff_op = resolve_effective_calibration(op_cal, ball_radius_px=22.0, ball_diameter_m=0.22)
        self.assertEqual(eff_op.source_kind, "operator")
        eff_fb = resolve_effective_calibration(None, ball_radius_px=22.0, ball_diameter_m=0.22)
        self.assertEqual(eff_fb.source_kind, "ball_size_fallback")

    def test_kick_window_detection(self):
        # 150 frames at 30 FPS (5.0 s); launch at frame 90 (t = 3.0 s)
        ts = [i / 30.0 for i in range(150)]
        start_f, end_f = detect_kick_window(
            launch_frame=90,
            launch_time_sec=3.0,
            timestamps_sec=ts,
            total_frames=150,
            fps=30.0,
            before_sec=0.7,
            after_sec=0.5,
        )
        # 3.0 - 0.7 = 2.3 s (frame 69); 3.0 + 0.5 = 3.5 s (frame 105)
        self.assertEqual(start_f, 69)
        self.assertEqual(end_f, 105)

        # Fallback to full clip if no launch detected
        full_start, full_end = detect_kick_window(
            launch_frame=None,
            launch_time_sec=None,
            timestamps_sec=ts,
            total_frames=150,
            fps=30.0,
        )
        self.assertEqual((full_start, full_end), (0, 149))

    def test_ball_speed_uses_actual_timestamps(self):
        # Ball moves 100 px over 0.1s => 1000 px/s even if frame index skipped
        dets = [
            BallFrameDetection(0, 0.00, (90, 90, 110, 110), (100.0, 100.0), 0.9, in_flight=True),
            BallFrameDetection(3, 0.10, (190, 90, 210, 110), (200.0, 100.0), 0.9, in_flight=True),
        ]
        summary = compute_ball_kinematics(dets, 1280, 720, total_processed_frames=4, used_real_timestamps=True)
        self.assertAlmostEqual(summary.peak_speed_px_s, 1000.0, places=2)
        # Fewer than 5 in-flight frames must be flagged LOW confidence
        self.assertEqual(summary.tracking_confidence, "LOW")
        self.assertTrue(summary.peak_speed_flagged_low_conf)

    def test_trajectory_smoothing_suppresses_jitter_and_flags_high_conf(self):
        # True constant horizontal speed = 1500 px/s at 30 FPS (50 px/frame) + alternating +/- 4 px jitter
        dt = 1.0 / 30.0
        ts = [i * dt for i in range(10)]
        jitter = [(-1) ** i * 4.0 for i in range(10)]
        xs = [100.0 + 1500.0 * t + j for t, j in zip(ts, jitter)]
        ys = [500.0 - 200.0 * t + 300.0 * t * t for t in ts]

        smoothed = smooth_trajectory_speeds(ts, xs, ys, window=5)
        self.assertEqual(len(smoothed), 10)
        for spd in smoothed[2:8]:
            self.assertIsNotNone(spd)
            self.assertAlmostEqual(spd, 1510.0, delta=95.0)

        dets = [
            BallFrameDetection(
                frame_index=20 + i,
                timestamp_sec=ts[i],
                bbox_xyxy=(xs[i] - 10, ys[i] - 10, xs[i] + 10, ys[i] + 10),
                center_xy=(xs[i], ys[i]),
                confidence=0.9,
                in_flight=True,
            )
            for i in range(10)
        ]
        summary = compute_ball_kinematics(dets, 1280, 720, total_processed_frames=35, used_real_timestamps=True)
        self.assertEqual(summary.tracking_confidence, "HIGH")
        self.assertFalse(summary.peak_speed_flagged_low_conf)
        self.assertAlmostEqual(summary.peak_speed_px_s, 1513.0, delta=120.0)

    def test_kicker_selection_nearest_ball_not_largest_bbox(self):
        # Person 0: huge spectator close to camera far from ball (x ~ 100)
        # Person 1: smaller kicker whose ankles stand right beside ball seed (x=640, y=520)
        xy_all = np.zeros((2, 17, 2), dtype=np.float64)
        conf_all = np.full((2, 17), 0.9, dtype=np.float64)

        xy_all[0, COCO_KEYPOINTS["left_ankle"]] = [120.0, 620.0]
        xy_all[0, COCO_KEYPOINTS["right_ankle"]] = [180.0, 620.0]
        xy_all[1, COCO_KEYPOINTS["left_ankle"]] = [610.0, 525.0]
        xy_all[1, COCO_KEYPOINTS["right_ankle"]] = [655.0, 518.0]

        boxes = np.array(
            [
                [50.0, 100.0, 320.0, 650.0],  # area = 148,500
                [580.0, 260.0, 690.0, 540.0],  # area = 30,800
            ],
            dtype=np.float64,
        )
        chosen = select_kicker_index(xy_all, conf_all, boxes, ball_seed_xy=(640.0, 520.0), conf_threshold=0.5)
        self.assertEqual(chosen, 1)

    def test_pose_analyser_with_mock_model_without_ultralytics(self):
        xy = np.zeros((1, 17, 2), dtype=np.float64)
        conf = np.full((1, 17), 0.9, dtype=np.float64)
        xy[0, COCO_KEYPOINTS["left_shoulder"]] = [300.0, 200.0]
        xy[0, COCO_KEYPOINTS["right_shoulder"]] = [350.0, 200.0]
        xy[0, COCO_KEYPOINTS["left_hip"]] = [305.0, 340.0]
        xy[0, COCO_KEYPOINTS["right_hip"]] = [345.0, 340.0]
        xy[0, COCO_KEYPOINTS["left_knee"]] = [300.0, 460.0]
        xy[0, COCO_KEYPOINTS["right_knee"]] = [355.0, 460.0]
        xy[0, COCO_KEYPOINTS["left_ankle"]] = [300.0, 560.0]
        xy[0, COCO_KEYPOINTS["right_ankle"]] = [360.0, 580.0]
        boxes = np.array([[270.0, 160.0, 390.0, 600.0]], dtype=np.float64)

        mock_model = _MockYoloPoseModel(xy, conf, boxes)
        with mock.patch.dict(sys.modules, {"ultralytics": None}):
            analyser = PoseAnalyser(model_path="unused.pt", imgsz=320, model=mock_model)
            dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            metrics = analyser.detect_frame(dummy_frame, frame_index=5, timestamp_sec=0.16)

        self.assertIsNotNone(metrics)
        self.assertEqual(metrics.frame_index, 5)
        self.assertEqual(mock_model.calls[0]["imgsz"], 320)

        with mock.patch.dict(sys.modules, {"ultralytics": None}):
            with self.assertRaises(ImportError) as ctx:
                load_yolo_pose_model("yolov8n-pose.pt")
        self.assertIn("ultralytics", str(ctx.exception))

    def test_shared_pose_analyser_loads_once_and_reuses_instance(self):
        _SHARED_ANALYSERS.clear()
        xy = np.full((1, 17, 2), 200.0, dtype=np.float64)
        conf = np.full((1, 17), 0.9, dtype=np.float64)
        boxes = np.array([[150.0, 150.0, 250.0, 350.0]], dtype=np.float64)
        fake_model = _MockYoloPoseModel(xy, conf, boxes)
        with mock.patch("pose_analyser.load_yolo_pose_model", return_value=fake_model) as loader:
            a1 = get_shared_pose_analyser("yolov8n-pose.pt", imgsz=320, device="cpu")
            a2 = get_shared_pose_analyser("yolov8n-pose.pt", imgsz=320, device="cpu")
        self.assertIs(a1, a2)
        self.assertEqual(loader.call_count, 1)
        _SHARED_ANALYSERS.clear()

    def test_async_pose_worker_decoupled_no_person_and_missing_ultralytics(self):
        _SHARED_ANALYSERS.clear()
        with mock.patch.dict(sys.modules, {"ultralytics": None}):
            worker_missing = AsyncPoseWorker(model_path="yolov8n-pose.pt", imgsz=320, frame_stride=2)
        self.assertFalse(worker_missing.is_ready)
        self.assertIn("Pose unavailable", worker_missing.status_message)
        self.assertIsNone(worker_missing.get_latest_pose())
        worker_missing.stop()

        class _EmptyYoloModel:
            def predict(self, source, imgsz=320, verbose=False, device="cpu"):
                return [types.SimpleNamespace(keypoints=None, boxes=None)]

        empty_analyser = PoseAnalyser(model_path="unused.pt", imgsz=320, model=_EmptyYoloModel())
        worker = AsyncPoseWorker(analyser=empty_analyser, imgsz=320, frame_stride=2)
        try:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            self.assertTrue(worker.submit(frame, 1, 0.0))
            self.assertFalse(worker.submit(frame, 2, 0.03))
            self.assertTrue(worker.submit(frame, 3, 0.06))
            deadline = time.perf_counter() + 2.0
            while worker.processed_frames == 0 and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(worker.processed_frames, 1)
            self.assertIsNone(worker.get_latest_pose())
            out = draw_pose_skeleton(frame, None)
            self.assertEqual(out.shape, frame.shape)
        finally:
            worker.stop()

    def test_goal_detector_input_validation_no_crash(self):
        # 1. Zero-length frames -> safe MISSED / no valid kick fallback
        valid_cal, _ = build_goal_calibration_from_points(
            (880.0, 280.0), (880.0, 540.0), (1120.0, 310.0), (1120.0, 510.0), 1280, 720
        )
        self.assertIsNotNone(valid_cal)
        res_zero = detect_goal_crossing([], valid_cal, frame_width=0, frame_height=0)
        self.assertEqual(res_zero.status, "NO_GOAL")
        self.assertIn("MISSED / no valid kick", res_zero.reason)

        # 2. Inverted goal line (left > right) constructed directly
        inverted_cal = GoalCalibrationData(
            post1_bottom_norm=(1120.0 / 1280.0, 510.0 / 720.0),
            post1_top_norm=(1120.0 / 1280.0, 310.0 / 720.0),
            post2_bottom_norm=(880.0 / 1280.0, 540.0 / 720.0),
            post2_top_norm=(880.0 / 1280.0, 280.0 / 720.0),
            ref_frame_size=(1280, 720),
        )
        res_inv = detect_goal_crossing([], inverted_cal, frame_width=1280, frame_height=720)
        self.assertEqual(res_inv.status, "NO_GOAL")
        self.assertIn("MISSED / no valid kick", res_inv.reason)

        # 3. Empty trajectory, NaN/inf coords, and confidence outside 0-1
        bad_dets = [
            BallFrameDetection(0, 0.0, (0, 0, 10, 10), (math.nan, 400.0), 0.9, in_flight=True),
            BallFrameDetection(1, 0.03, (0, 0, 10, 10), (900.0, math.inf), 0.9, in_flight=True),
            BallFrameDetection(2, 0.06, (0, 0, 10, 10), (950.0, 420.0), 1.5, in_flight=True),
            BallFrameDetection(3, 0.09, (0, 0, 10, 10), (980.0, 420.0), -0.2, in_flight=True),
        ]
        res_bad = detect_goal_crossing(bad_dets, valid_cal, frame_width=1280, frame_height=720)
        self.assertEqual(res_bad.status, "NO_GOAL")
        self.assertIn("MISSED / no valid kick", res_bad.reason)

    def test_median_smoothing_fixed_impact_leg_at_launch_and_kick_subwindow(self):
        # 7 frames around launch at frame 4 (t = 1.00 s):
        # - Frame 0 (t=0.0s) and frame 6 (t=1.6s) are OUTSIDE [-0.3s, +0.1s] with huge torso lean
        # - Frame 2 has a 1-frame 80 px keypoint glitch on right_ankle that 3-frame median must remove
        # - At launch frame 4, left ankle (400, 560) is nearest ball (405, 560) and knee is at (300, 460)
        #   => dx = +100, dy = +100 => Impact Foot Angle = 45.0 deg
        frames = [
            _make_pose_frame(0, 0.00, left_knee=(290.0, 460.0), left_ankle=(220.0, 560.0), right_ankle=(340.0, 580.0), shoulder_dx=140.0),
            _make_pose_frame(1, 0.80, left_knee=(295.0, 460.0), left_ankle=(280.0, 560.0), right_ankle=(340.0, 580.0), shoulder_dx=15.0),
            _make_pose_frame(2, 0.90, left_knee=(300.0, 460.0), left_ankle=(340.0, 560.0), right_ankle=(420.0, 580.0), shoulder_dx=15.0),  # 1-frame spike on right_ankle
            _make_pose_frame(3, 0.95, left_knee=(300.0, 460.0), left_ankle=(400.0, 560.0), right_ankle=(340.0, 580.0), shoulder_dx=15.0),
            _make_pose_frame(4, 1.00, left_knee=(300.0, 460.0), left_ankle=(400.0, 560.0), right_ankle=(340.0, 580.0), shoulder_dx=15.0),
            _make_pose_frame(5, 1.05, left_knee=(300.0, 460.0), left_ankle=(400.0, 560.0), right_ankle=(340.0, 580.0), shoulder_dx=15.0),
            _make_pose_frame(6, 1.60, left_knee=(310.0, 460.0), left_ankle=(450.0, 540.0), right_ankle=(340.0, 580.0), shoulder_dx=140.0),
        ]

        # 3-frame median must suppress the single-frame 420.0 spike back to 340.0
        smoothed = apply_median_keypoint_smoothing(frames, conf_threshold=0.5)
        ra = COCO_KEYPOINTS["right_ankle"]
        self.assertAlmostEqual(float(smoothed[2].keypoints_xy[ra][0]), 340.0, places=3)

        pose_summary = summarise_pose_sequence(
            frames,
            total_processed_frames=7,
            conf_threshold=0.5,
            launch_frame=4,
            launch_time_sec=1.00,
            ball_pos_at_launch=(405.0, 560.0),
            metrics_before_sec=0.3,
            metrics_after_sec=0.1,
        )
        self.assertEqual(pose_summary.impact_leg_method, "nearest_ankle_at_launch")
        self.assertEqual(pose_summary._impact_leg_slot, "left")
        # Impact Foot Angle at launch: knee (300, 460) -> ankle (400, 560) => 45.0 deg
        self.assertIsNotNone(pose_summary.impact_foot_angle_deg)
        self.assertAlmostEqual(pose_summary.impact_foot_angle_deg, 45.0, delta=0.5)
        self.assertEqual(pose_summary.impact_foot_angle_frame, 4)
        # Torso lean must reflect only the 5 frames in [0.70 s, 1.10 s] (~6 deg), NOT frame 0 or 6
        self.assertEqual(pose_summary.metrics_window_frames, 5)
        self.assertLess(pose_summary.mean_torso_inclination_deg, 12.0)

    def test_power_scoring_impact_angle_hook_and_low_conf_flagged(self):
        frames = [
            _make_pose_frame(0, 0.00, left_knee=(300.0, 460.0), left_ankle=(260.0, 560.0), right_ankle=(340.0, 580.0)),
            _make_pose_frame(1, 0.05, left_knee=(300.0, 460.0), left_ankle=(340.0, 560.0), right_ankle=(340.0, 580.0)),
            _make_pose_frame(2, 0.10, left_knee=(300.0, 460.0), left_ankle=(400.0, 560.0), right_ankle=(340.0, 580.0)),
        ]
        pose_summary = summarise_pose_sequence(
            frames,
            total_processed_frames=3,
            conf_threshold=0.5,
            launch_frame=2,
            launch_time_sec=0.10,
            ball_pos_at_launch=(405.0, 560.0),
        )
        self.assertEqual(pose_summary.impact_leg_method, "nearest_ankle_at_launch")
        self.assertIsNotNone(pose_summary.impact_foot_angle_deg)

        high_conf_dets = [
            BallFrameDetection(
                i, i * 0.033, (390 + i * 40, 550, 410 + i * 40, 570), (400.0 + i * 40, 560.0), 0.9, in_flight=True
            )
            for i in range(6)
        ]
        ball_high = compute_ball_kinematics(high_conf_dets, 1280, 720, total_processed_frames=6, used_real_timestamps=True)
        self.assertEqual(ball_high.tracking_confidence, "HIGH")

        # 1. No calibration => Power and Overall omitted (never score raw px/s)
        sc_no_cal = compute_performance_scorecard(pose_summary, ball_high, AnalyserConfig(), calibration=None)
        self.assertIsNone(sc_no_cal.power_score)
        self.assertIsNone(sc_no_cal.overall_score)
        self.assertFalse(sc_no_cal.power_used_calibrated_kmh)
        self.assertFalse(sc_no_cal.impact_foot_angle_scored)

        # 2. Ball-size fallback calibration => Power and Overall computed; impact angle hook disabled by default
        ball_cal = build_ball_size_calibration(ball_radius_px=14.0, ball_diameter_m=0.22)
        sc_default = compute_performance_scorecard(pose_summary, ball_high, AnalyserConfig(), calibration=ball_cal)
        self.assertIsNotNone(sc_default.power_score)
        self.assertIsNotNone(sc_default.overall_score)
        self.assertTrue(sc_default.power_used_calibrated_kmh)
        self.assertEqual(sc_default.scale_source, "ball_size_fallback")
        self.assertFalse(sc_default.low_confidence)
        self.assertFalse(sc_default.impact_foot_angle_scored)

        # 3. Enabling provisional impact foot angle hook includes it in Technique scoring
        cfg_angle_on = AnalyserConfig(score_impact_foot_angle=True)
        sc_angle_on = compute_performance_scorecard(pose_summary, ball_high, cfg_angle_on, calibration=ball_cal)
        self.assertTrue(sc_angle_on.impact_foot_angle_scored)
        self.assertIsNotNone(sc_angle_on.technique_score)

        # 4. Fewer than 5 in-flight frames => scorecard flagged low_confidence=True
        ball_low = compute_ball_kinematics(high_conf_dets[:3], 1280, 720, total_processed_frames=3, used_real_timestamps=True)
        sc_low = compute_performance_scorecard(pose_summary, ball_low, AnalyserConfig(), calibration=ball_cal)
        self.assertTrue(sc_low.low_confidence)
        self.assertEqual(sc_low.tracking_confidence, "LOW")

    def test_cleanup_old_sessions_deletes_clips_and_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(6):
                stem = f"penalty_20260101_00000{i}"
                files = [
                    root / f"{stem}.mp4",
                    root / f"{stem}_timestamps.json",
                    root / f"{stem}_snap_1_launch.jpg",
                    root / f"{stem}_snap_2_peak.jpg",
                ]
                mtime = time.time() - (100 - i * 10)
                for p in files:
                    p.write_bytes(b"data")
                    os.utime(p, (mtime, mtime))

            deleted = cleanup_old_sessions(root, keep_last=3)
            self.assertEqual(deleted, 12)  # 3 old sessions * 4 files (mp4 + json + 2 jpgs)
            remaining_mp4s = sorted(p.name for p in root.glob("penalty_*[0-9].mp4"))
            self.assertEqual(
                remaining_mp4s,
                [
                    "penalty_20260101_000003.mp4",
                    "penalty_20260101_000004.mp4",
                    "penalty_20260101_000005.mp4",
                ],
            )
            remaining_jpgs = sorted(p.name for p in root.glob("*.jpg"))
            self.assertEqual(len(remaining_jpgs), 6)


if __name__ == "__main__":
    unittest.main()
