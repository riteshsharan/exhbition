"""Unit tests for Session-level vs Individual-level calibration state.

Runs completely offline with no camera, no GPU, and no YOLO/Gradio dependencies:
    python -m unittest test_session_state.py -v
"""

import sys
import types
import unittest

from session_state import (
    IndividualCalibrationState,
    PersonSeed,
    SessionCalibrationState,
    reset_individual_calibration,
    validate_and_build_session_calibration,
)


class TestSessionCalibration(unittest.TestCase):
    def test_validate_session_requires_ref_known_len_and_post_lengths(self):
        posts = {
            "post1": [(0.34, 0.65), (0.35, 0.38)],
            "post2": [(0.63, 0.54), (0.625, 0.38)],
        }
        pts = [(400.0, 200.0), (400.0, 400.0)]

        # Missing reference label
        ok, _, _, _ = validate_and_build_session_calibration(
            "", pts, 2.44, 2.44, 2.44, posts, 1280, 720
        )
        self.assertFalse(ok)

        # Missing Post 2 length
        ok, _, _, _ = validate_and_build_session_calibration(
            "Goalpost", pts, 2.44, 2.44, None, posts, 1280, 720
        )
        self.assertFalse(ok)

        # Valid session setup
        ok, msg, cal, goal_cal = validate_and_build_session_calibration(
            "Goalpost", pts, 2.44, 2.44, 2.40, posts, 1280, 720
        )
        self.assertTrue(ok, msg)
        self.assertIsNotNone(cal)
        self.assertEqual(cal.reference_label, "Goalpost")
        self.assertAlmostEqual(cal.known_length_m, 2.44)
        self.assertIsNotNone(goal_cal)
        self.assertAlmostEqual(goal_cal.post1_length_m, 2.44)
        self.assertAlmostEqual(goal_cal.post2_length_m, 2.40)

    def test_reset_individual_retains_session_calibration(self):
        posts = {
            "post1": [(0.34, 0.65), (0.35, 0.38)],
            "post2": [(0.63, 0.54), (0.625, 0.38)],
        }
        pts = [(100.0, 500.0), (300.0, 500.0)]
        ok, _, cal, goal_cal = validate_and_build_session_calibration(
            "1m tape", pts, 1.0, 2.44, 2.44, posts, 1280, 720
        )
        self.assertTrue(ok)

        session = SessionCalibrationState(
            active=True,
            reference_label="1m tape",
            cal_points=pts,
            known_length_m=1.0,
            calibration=cal,
            post1_length_m=2.44,
            post2_length_m=2.44,
            goal_posts=posts,
            goal_calibration=goal_cal,
        )
        ind = IndividualCalibrationState(
            person_seed=PersonSeed(point_xy=(500.0, 350.0), frame_size=(1280, 720)),
            ball_seed=object(),
        )
        self.assertIsNotNone(ind.person_seed)
        self.assertIsNotNone(ind.ball_seed)

        next_ind = reset_individual_calibration()
        self.assertIsNone(next_ind.person_seed)
        self.assertIsNone(next_ind.ball_seed)

        # Session-level parameters must remain unchanged
        self.assertTrue(session.active)
        self.assertEqual(session.reference_label, "1m tape")
        self.assertEqual(session.known_length_m, 1.0)
        self.assertEqual(session.post1_length_m, 2.44)
        self.assertEqual(session.post2_length_m, 2.44)
        self.assertEqual(session.cal_points, pts)
        self.assertIs(session.calibration, cal)
        self.assertIs(session.goal_calibration, goal_cal)

    def test_select_kicker_index_prefers_person_seed_over_ball_proximity(self):
        import numpy as np

        if "ultralytics" not in sys.modules:
            sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=object)
        from pose_analyser import select_kicker_index

        # Person 0 is near the ball (x=640, y=520); Person 1 is clicked by operator (x=300, y=350)
        xy_all = np.zeros((2, 17, 2), dtype=np.float64)
        conf_all = np.full((2, 17), 0.9, dtype=np.float64)
        xy_all[0, :] = [640.0, 500.0]
        xy_all[1, :] = [300.0, 350.0]
        boxes = np.array(
            [
                [600.0, 380.0, 680.0, 540.0],
                [260.0, 220.0, 340.0, 480.0],
            ],
            dtype=np.float64,
        )

        # Without person_seed_xy, picks Person 0 (closest to ball)
        self.assertEqual(
            select_kicker_index(xy_all, conf_all, boxes, ball_seed_xy=(640.0, 520.0)),
            0,
        )
        # With person_seed_xy on Person 1, picks Person 1
        self.assertEqual(
            select_kicker_index(
                xy_all,
                conf_all,
                boxes,
                ball_seed_xy=(640.0, 520.0),
                person_seed_xy=(305.0, 340.0),
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()
