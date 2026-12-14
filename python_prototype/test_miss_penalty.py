"""Unit tests for Overall-only missed-goal score penalty.

Runs offline with no camera, no GPU, and no YOLO weights:
    python -m unittest test_miss_penalty.py -v
"""

import unittest
from typing import Dict, Optional

from config import AnalyserConfig
from goal_detector import GoalDetectionResult
from scoring import PerformanceScorecard, apply_miss_penalty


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

    def test_no_goal_high_confidence_reduced_and_capped(self) -> None:
        # Capped case: 95 * 0.5 = 47.5 -> 48 -> capped at 40
        sc_high = _make_scorecard(form=95, technique=95, power=95, overall=95)
        goal = _make_goal("NO_GOAL", "HIGH", diagnostics={"in_flight_frames": 12})
        res_high = apply_miss_penalty(sc_high, goal, self.config)

        self.assertEqual(res_high.overall_score, 40)
        self.assertIsInstance(res_high.overall_score, int)
        self.assertEqual(res_high.raw_overall_score, 95)
        self.assertTrue(res_high.miss_penalty_applied)
        self.assertIn("Missed goal: Overall reduced (95 -> 40).", res_high.notes)
        self._assert_components_unchanged(sc_high, res_high)

        # Uncapped case: 60 * 0.5 = 30 (below cap 40)
        sc_mid = _make_scorecard(form=60, technique=60, power=60, overall=60)
        res_mid = apply_miss_penalty(sc_mid, goal, self.config)

        self.assertEqual(res_mid.overall_score, 30)
        self.assertEqual(res_mid.raw_overall_score, 60)
        self.assertTrue(res_mid.miss_penalty_applied)
        self.assertIn("Missed goal: Overall reduced (60 -> 30).", res_mid.notes)
        self._assert_components_unchanged(sc_mid, res_mid)

    def test_no_goal_medium_confidence_lighter_reduction_and_cap(self) -> None:
        # Capped case: 90 * 0.7 = 63 -> capped at 55
        sc_high = _make_scorecard(form=90, technique=90, power=90, overall=90)
        goal = _make_goal("NO_GOAL", "MEDIUM", diagnostics={"in_flight_frames": 10})
        res_high = apply_miss_penalty(sc_high, goal, self.config)

        self.assertEqual(res_high.overall_score, 55)
        self.assertIsInstance(res_high.overall_score, int)
        self.assertEqual(res_high.raw_overall_score, 90)
        self.assertTrue(res_high.miss_penalty_applied)
        self.assertIn("Missed goal: Overall reduced (90 -> 55).", res_high.notes)
        self._assert_components_unchanged(sc_high, res_high)

        # Uncapped case: 60 * 0.7 = 42 (below cap 55)
        sc_mid = _make_scorecard(form=60, technique=60, power=60, overall=60)
        res_mid = apply_miss_penalty(sc_mid, goal, self.config)

        self.assertEqual(res_mid.overall_score, 42)
        self.assertEqual(res_mid.raw_overall_score, 60)
        self.assertTrue(res_mid.miss_penalty_applied)
        self._assert_components_unchanged(sc_mid, res_mid)

    def test_no_goal_low_confidence_no_penalty(self) -> None:
        sc = _make_scorecard(form=82, technique=78, power=80, overall=80)
        goal = _make_goal("NO_GOAL", "LOW", diagnostics={"in_flight_frames": 6})
        res = apply_miss_penalty(sc, goal, self.config)

        self.assertEqual(res.overall_score, 80)
        self.assertEqual(res.raw_overall_score, 80)
        self.assertFalse(res.miss_penalty_applied)
        self.assertEqual(res.notes, [])
        self._assert_components_unchanged(sc, res)

    def test_goal_uncertain_not_calibrated_and_none_no_penalty(self) -> None:
        sc = _make_scorecard(form=88, technique=84, power=86, overall=86)
        cases = [
            _make_goal("GOAL", "HIGH", diagnostics={"in_flight_frames": 14}),
            _make_goal("UNCERTAIN", "MEDIUM", diagnostics={"in_flight_frames": 9}),
            _make_goal("NOT_CALIBRATED", "N/A"),
            None,
        ]
        for goal in cases:
            with self.subTest(goal=goal.status if goal else None):
                res = apply_miss_penalty(sc, goal, self.config)
                self.assertEqual(res.overall_score, 86)
                self.assertEqual(res.raw_overall_score, 86)
                self.assertFalse(res.miss_penalty_applied)
                self._assert_components_unchanged(sc, res)

    def test_no_goal_zero_in_flight_frames_no_penalty(self) -> None:
        sc = _make_scorecard(form=80, technique=75, power=70, overall=75)
        goal = _make_goal(
            status="NO_GOAL",
            confidence="HIGH",
            reason="No kick launch / in-flight ball movement detected.",
            diagnostics={"in_flight_frames": 0},
        )
        res = apply_miss_penalty(sc, goal, self.config)

        self.assertEqual(res.overall_score, 75)
        self.assertEqual(res.raw_overall_score, 75)
        self.assertFalse(res.miss_penalty_applied)
        self.assertEqual(res.notes, [])
        self._assert_components_unchanged(sc, res)

    def test_overall_score_none_remains_none(self) -> None:
        sc = _make_scorecard(form=80, technique=75, power=None, overall=None)
        goal = _make_goal("NO_GOAL", "HIGH", diagnostics={"in_flight_frames": 10})
        res = apply_miss_penalty(sc, goal, self.config)

        self.assertIsNone(res.overall_score)
        self.assertIsNone(res.raw_overall_score)
        self.assertFalse(res.miss_penalty_applied)
        self._assert_components_unchanged(sc, res)

    def test_clamped_within_zero_and_raw_overall(self) -> None:
        sc_zero = _make_scorecard(form=0, technique=0, power=0, overall=0)
        goal = _make_goal("NO_GOAL", "HIGH", diagnostics={"in_flight_frames": 8})
        res_zero = apply_miss_penalty(sc_zero, goal, self.config)
        self.assertEqual(res_zero.overall_score, 0)
        self.assertLessEqual(res_zero.overall_score, sc_zero.overall_score)
        self.assertGreaterEqual(res_zero.overall_score, 0)
        self._assert_components_unchanged(sc_zero, res_zero)


if __name__ == "__main__":
    unittest.main()
