"""Unit tests for Overall-only missed-goal score penalty and kick-again handling.

Runs offline with no camera, no GPU, and no YOLO weights:
    python -m unittest test_miss_penalty.py -v
"""

import math
import sys
import unittest
from typing import Dict, Optional
from unittest import mock

from analysis_types import (
    BallAnalysisSummary,
    BallFrameDetection,
    GoalDetectionResult,
    PoseAnalysisSummary,
)
from config import AnalyserConfig
from preflight import check_dependency_versions
from scoring import (
    PerformanceScorecard,
    apply_miss_penalty,
    compute_performance_scorecard,
    is_result_unconfirmed,
)


def _make_scorecard(
    form: Optional[int] = 85,
    technique: Optional[int] = 80,
    power: Optional[int] = 75,
    overall: Optional[int] = 80,
) -> PerformanceScorecard:
    return PerformanceScorecard(
        form_score=form,
        technique_score=technique,
        power_score=power,
        overall_score=overall,
        raw_overall_score=overall,
        ball_power_subindex=78.0,
        foot_power_subindex=70.0,
        power_used_calibrated_kmh=True,
        scale_source="operator",
        tracking_confidence="HIGH",
        low_confidence=False,
        notes=[],
    )


def _make_goal(
    status: str,
    confidence: str,
    reason: str = "test",
    diagnostics: Optional[Dict[str, object]] = None,
) -> GoalDetectionResult:
    return GoalDetectionResult(
        status=status,
        reason=reason,
        confidence=confidence,
        diagnostics={} if diagnostics is None else diagnostics,
    )


class TestMissPenalty(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AnalyserConfig()

    def _assert_components_unchanged(
        self,
        before: PerformanceScorecard,
        after: PerformanceScorecard,
    ) -> None:
        self.assertEqual(after.form_score, before.form_score)
        self.assertEqual(after.technique_score, before.technique_score)
        self.assertEqual(after.power_score, before.power_score)
        self.assertEqual(after.ball_power_subindex, before.ball_power_subindex)
        self.assertEqual(after.foot_power_subindex, before.foot_power_subindex)

    def test_uncertain_triggers_kick_again(self) -> None:
        sc = _make_scorecard(form=92, technique=88, power=90, overall=90)
        goal = _make_goal("UNCERTAIN", "MEDIUM", diagnostics={"in_flight_frames": 9})
        self.assertTrue(is_result_unconfirmed(goal))

        res = apply_miss_penalty(sc, goal, self.config)

        self.assertTrue(res.kick_again)
        self.assertIsNotNone(res.kick_again_reason)
        self.assertIn(res.kick_again_reason, res.notes)
        self.assertIsNone(res.overall_score)
        self.assertEqual(res.raw_overall_score, 90)
        self.assertFalse(res.miss_penalty_applied)
        self._assert_components_unchanged(sc, res)

    def test_no_goal_low_confidence_triggers_kick_again(self) -> None:
        sc = _make_scorecard(form=82, technique=78, power=80, overall=80)
        goal = _make_goal("NO_GOAL", "LOW", diagnostics={"in_flight_frames": 6})
        self.assertTrue(is_result_unconfirmed(goal))

        res = apply_miss_penalty(sc, goal, self.config)

        self.assertTrue(res.kick_again)
        self.assertIsNotNone(res.kick_again_reason)
        self.assertIn(res.kick_again_reason, res.notes)
        self.assertIsNone(res.overall_score)
        self.assertEqual(res.raw_overall_score, 80)
        self.assertFalse(res.miss_penalty_applied)
        self._assert_components_unchanged(sc, res)

    def test_no_goal_zero_in_flight_frames_triggers_kick_again(self) -> None:
        sc = _make_scorecard(form=80, technique=75, power=70, overall=75)
        goal = _make_goal(
            status="NO_GOAL",
            confidence="HIGH",
            reason="No kick launch / in-flight ball movement detected.",
            diagnostics={"in_flight_frames": 0},
        )
        self.assertTrue(is_result_unconfirmed(goal))

        res = apply_miss_penalty(sc, goal, self.config)

        self.assertTrue(res.kick_again)
        self.assertIsNotNone(res.kick_again_reason)
        self.assertIn(res.kick_again_reason, res.notes)
        self.assertIsNone(res.overall_score)
        self.assertEqual(res.raw_overall_score, 75)
        self.assertFalse(res.miss_penalty_applied)
        self._assert_components_unchanged(sc, res)

    def test_no_goal_high_confidence_reduced_and_capped(self) -> None:
        # Capped case: 95 * 0.5 = 47.5 -> 48 -> capped at 40
        sc_high = _make_scorecard(form=95, technique=95, power=95, overall=95)
        goal = _make_goal("NO_GOAL", "HIGH", diagnostics={"in_flight_frames": 12})
        self.assertFalse(is_result_unconfirmed(goal))
        res_high = apply_miss_penalty(sc_high, goal, self.config)

        self.assertEqual(res_high.overall_score, 40)
        self.assertIsInstance(res_high.overall_score, int)
        self.assertEqual(res_high.raw_overall_score, 95)
        self.assertTrue(res_high.miss_penalty_applied)
        self.assertFalse(res_high.kick_again)
        self.assertIsNone(res_high.kick_again_reason)
        self.assertIn("Missed goal: Overall reduced (95 -> 40).", res_high.notes)
        self._assert_components_unchanged(sc_high, res_high)

        # Uncapped case: 60 * 0.5 = 30 (below cap 40)
        sc_mid = _make_scorecard(form=60, technique=60, power=60, overall=60)
        res_mid = apply_miss_penalty(sc_mid, goal, self.config)

        self.assertEqual(res_mid.overall_score, 30)
        self.assertEqual(res_mid.raw_overall_score, 60)
        self.assertTrue(res_mid.miss_penalty_applied)
        self.assertFalse(res_mid.kick_again)
        self.assertIn("Missed goal: Overall reduced (60 -> 30).", res_mid.notes)
        self._assert_components_unchanged(sc_mid, res_mid)

    def test_no_goal_medium_confidence_lighter_reduction_and_cap(self) -> None:
        # Capped case: 90 * 0.7 = 63 -> capped at 55
        sc_high = _make_scorecard(form=90, technique=90, power=90, overall=90)
        goal = _make_goal("NO_GOAL", "MEDIUM", diagnostics={"in_flight_frames": 10})
        self.assertFalse(is_result_unconfirmed(goal))
        res_high = apply_miss_penalty(sc_high, goal, self.config)

        self.assertEqual(res_high.overall_score, 55)
        self.assertIsInstance(res_high.overall_score, int)
        self.assertEqual(res_high.raw_overall_score, 90)
        self.assertTrue(res_high.miss_penalty_applied)
        self.assertFalse(res_high.kick_again)
        self.assertIn("Missed goal: Overall reduced (90 -> 55).", res_high.notes)
        self._assert_components_unchanged(sc_high, res_high)

        # Uncapped case: 60 * 0.7 = 42 (below cap 55)
        sc_mid = _make_scorecard(form=60, technique=60, power=60, overall=60)
        res_mid = apply_miss_penalty(sc_mid, goal, self.config)

        self.assertEqual(res_mid.overall_score, 42)
        self.assertEqual(res_mid.raw_overall_score, 60)
        self.assertTrue(res_mid.miss_penalty_applied)
        self.assertFalse(res_mid.kick_again)
        self._assert_components_unchanged(sc_mid, res_mid)

    def test_goal_not_calibrated_and_none_unchanged(self) -> None:
        sc = _make_scorecard(form=88, technique=84, power=86, overall=86)
        cases = [
            _make_goal("GOAL", "HIGH", diagnostics={"in_flight_frames": 14}),
            _make_goal("NOT_CALIBRATED", "N/A"),
            None,
        ]
        for goal in cases:
            with self.subTest(goal=goal.status if goal else None):
                self.assertFalse(is_result_unconfirmed(goal))
                res = apply_miss_penalty(sc, goal, self.config)
                self.assertEqual(res.overall_score, 86)
                self.assertEqual(res.raw_overall_score, 86)
                self.assertFalse(res.miss_penalty_applied)
                self.assertFalse(res.kick_again)
                self.assertIsNone(res.kick_again_reason)
                self._assert_components_unchanged(sc, res)

    def test_half_up_rounding_on_penalised_score(self) -> None:
        # 85 * 0.5 = 42.5 -> must round half-up to 43 (banker's round() gives 42)
        uncapped_cfg = AnalyserConfig(miss_score_cap_high=100)
        sc_85 = _make_scorecard(form=85, technique=85, power=85, overall=85)
        goal_high = _make_goal("NO_GOAL", "HIGH", diagnostics={"in_flight_frames": 11})
        res_85 = apply_miss_penalty(sc_85, goal_high, uncapped_cfg)
        self.assertEqual(res_85.overall_score, 43)
        self.assertEqual(res_85.raw_overall_score, 85)
        self.assertTrue(res_85.miss_penalty_applied)
        self.assertFalse(res_85.kick_again)

        # 77 * 0.5 = 38.5 -> 39 under default cap 40 (banker's round() gives 38)
        sc_77 = _make_scorecard(form=77, technique=77, power=77, overall=77)
        res_77 = apply_miss_penalty(sc_77, goal_high, self.config)
        self.assertEqual(res_77.overall_score, 39)

        # 35 * 0.7 = 24.5 (24.499999999999996 in float) -> must round half-up to 25
        sc_35 = _make_scorecard(form=35, technique=35, power=35, overall=35)
        goal_med = _make_goal("NO_GOAL", "MEDIUM", diagnostics={"in_flight_frames": 10})
        res_35 = apply_miss_penalty(sc_35, goal_med, self.config)
        self.assertEqual(res_35.overall_score, 25)

    def test_overall_score_none_remains_none(self) -> None:
        sc = _make_scorecard(form=80, technique=75, power=None, overall=None)
        goal = _make_goal("NO_GOAL", "HIGH", diagnostics={"in_flight_frames": 10})
        res = apply_miss_penalty(sc, goal, self.config)

        self.assertIsNone(res.overall_score)
        self.assertIsNone(res.raw_overall_score)
        self.assertFalse(res.miss_penalty_applied)
        self.assertFalse(res.kick_again)
        self._assert_components_unchanged(sc, res)

    def test_clamped_within_zero_and_raw_overall(self) -> None:
        sc_zero = _make_scorecard(form=0, technique=0, power=0, overall=0)
        goal = _make_goal("NO_GOAL", "HIGH", diagnostics={"in_flight_frames": 8})
        res_zero = apply_miss_penalty(sc_zero, goal, self.config)
        self.assertEqual(res_zero.overall_score, 0)
        self.assertLessEqual(res_zero.overall_score, sc_zero.overall_score)
        self.assertGreaterEqual(res_zero.overall_score, 0)
        self._assert_components_unchanged(sc_zero, res_zero)

    def test_scoring_is_standalone_without_cv2_pose_or_ultralytics(self) -> None:
        for mod in ("cv2", "ultralytics", "pose_analyser"):
            self.assertNotIn(mod, sys.modules)

    def test_scoring_input_validation_nan_empty_zero_frames_and_bad_conf(self) -> None:
        # 1. Zero-length frames / empty trajectories -> safe fallback, no crash
        empty_pose = PoseAnalysisSummary(
            frames={},
            detected_frames=0,
            total_processed_frames=0,
            mean_torso_inclination_deg=None,
            max_torso_inclination_deg=None,
            impact_knee_min_deg=None,
            impact_knee_max_deg=None,
            plant_knee_mean_deg=None,
            impact_foot_peak_speed_px_s=None,
            impact_foot_angle_deg=None,
            impact_foot_angle_frame=None,
            plant_foot_total_shift_px=None,
            impact_foot_total_travel_px=None,
        )
        empty_ball = BallAnalysisSummary(
            detections={},
            detected_frames=0,
            total_processed_frames=0,
            peak_speed_px_s=None,
            peak_speed_frame=None,
            mean_speed_px_s=None,
            total_path_length_px=0.0,
            used_real_timestamps=True,
            in_flight_frames=0,
        )
        sc_empty = compute_performance_scorecard(empty_pose, empty_ball, self.config, calibration=None)
        self.assertIsNone(sc_empty.overall_score)
        self.assertTrue(sc_empty.low_confidence)
        self.assertTrue(any("MISSED / no valid kick" in n for n in sc_empty.notes))

        # 2. NaN/inf inputs + out-of-range detection confidence -> no crash
        nan_pose = PoseAnalysisSummary(
            frames={},
            detected_frames=5,
            total_processed_frames=10,
            mean_torso_inclination_deg=math.nan,
            max_torso_inclination_deg=math.nan,
            impact_knee_min_deg=math.inf,
            impact_knee_max_deg=-math.inf,
            plant_knee_mean_deg=-math.inf,
            impact_foot_peak_speed_px_s=math.nan,
            impact_foot_angle_deg=math.nan,
            impact_foot_angle_frame=None,
            plant_foot_total_shift_px=None,
            impact_foot_total_travel_px=None,
        )
        bad_conf_det = BallFrameDetection(
            frame_index=1,
            timestamp_sec=0.03,
            bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
            center_xy=(5.0, 5.0),
            confidence=1.5,
            in_flight=True,
        )
        nan_ball = BallAnalysisSummary(
            detections={1: bad_conf_det},
            detected_frames=1,
            total_processed_frames=10,
            peak_speed_px_s=math.inf,
            peak_speed_frame=1,
            mean_speed_px_s=math.nan,
            total_path_length_px=0.0,
            used_real_timestamps=True,
            in_flight_frames=1,
            tracking_confidence="HIGH",
        )
        sc_nan = compute_performance_scorecard(
            nan_pose,
            nan_ball,
            AnalyserConfig(score_impact_foot_angle=True),
            calibration=None,
        )
        self.assertIsNone(sc_nan.form_score)
        self.assertIsNone(sc_nan.technique_score)
        self.assertIsNone(sc_nan.overall_score)
        self.assertTrue(sc_nan.low_confidence)
        self.assertTrue(any("MISSED / no valid kick" in n for n in sc_nan.notes))

    def test_startup_version_check_warns_on_numpy_2(self) -> None:
        fake_versions = {
            "numpy": "2.1.0",
            "opencv-python": "4.10.0.84",
            "ultralytics": None,
        }
        with mock.patch("preflight._get_installed_version", side_effect=lambda p, m: fake_versions.get(p)):
            with mock.patch("preflight._requirements_pins_numpy_under_2", return_value=True):
                versions, items = check_dependency_versions()
        self.assertEqual(versions["numpy"], "2.1.0")
        self.assertEqual(len(items), 1)
        self.assertFalse(items[0].passed)
        self.assertIn("numpy==2.1.0", items[0].detail)
        self.assertIn(">= 2.0", items[0].detail)


if __name__ == "__main__":
    unittest.main()
