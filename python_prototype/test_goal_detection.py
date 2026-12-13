"""Technical validation tests for manual goalpost calibration and perspective goal detection.

Run with:
    python -m unittest test_goal_detection.py -v
"""

import math
import unittest
from typing import List, Tuple

import cv2
import numpy as np

from ball_detector import BallFrameDetection, compute_ball_kinematics
from ball_tracker import ClickedBallTracker, create_ball_seed
from goal_detector import (
    GOAL_MONOCULAR_LIMITATION,
    GoalCalibrationData,
    build_goal_calibration_from_points,
    detect_goal_crossing,
)


W, H = 1280, 720

# Asymmetric, tilted side-camera goalpost setup (Post 1 near-left, Post 2 far-right)
# Post 1 is 190 px tall and tilted; Post 2 is 115 px tall, higher up, and tilted differently.
P1_BOT = (440.0, 460.0)
P1_TOP = (452.0, 270.0)
P2_BOT = (810.0, 385.0)
P2_TOP = (802.0, 270.0)
SPOT_XY = (240.0, 560.0)


def _make_det(
    frame_idx: int,
    t_sec: float,
    xy: Tuple[float, float],
    r_px: float = 14.0,
    speed_px_s: float = 800.0,
    in_flight: bool = True,
) -> BallFrameDetection:
    x, y = xy
    return BallFrameDetection(
        frame_index=frame_idx,
        timestamp_sec=t_sec,
        bbox_xyxy=(x - r_px, y - r_px, x + r_px, y + r_px),
        center_xy=(x, y),
        confidence=0.92,
        speed_px_s=speed_px_s,
        smoothed_speed_px_s=speed_px_s,
        in_flight=in_flight,
        apparent_radius_px=r_px,
    )


class TestGoalCalibrationAndDetection(unittest.TestCase):
    def setUp(self):
        self.cal, msg = build_goal_calibration_from_points(
            P1_BOT, P1_TOP, P2_BOT, P2_TOP, W, H
        )
        self.assertIsNotNone(self.cal, msg)

    def test_posts_stored_relative_to_frame_and_order_invariant(self):
        # Clicking top-before-bottom and right-post-before-left-post yields identical canonical quad
        cal_swapped, msg = build_goal_calibration_from_points(
            P2_TOP, P2_BOT, P1_TOP, P1_BOT, W, H
        )
        self.assertIsNotNone(cal_swapped, msg)
        self.assertEqual(self.cal.get_canonical_quad_px(W, H), cal_swapped.get_canonical_quad_px(W, H))

        # Normalized storage scales cleanly to a different camera resolution (1920x1080)
        q_720 = self.cal.get_canonical_quad_px(1280, 720)
        q_1080 = self.cal.get_canonical_quad_px(1920, 1080)
        self.assertAlmostEqual(q_1080[0][0], q_720[0][0] * 1.5, places=3)
        self.assertAlmostEqual(q_1080[0][1], q_720[0][1] * 1.5, places=3)

        # Degenerate bowtie / collapsed selections are rejected
        bad_cal, _ = build_goal_calibration_from_points(
            (440.0, 460.0), (802.0, 270.0), (810.0, 385.0), (452.0, 270.0), W, H
        )
        self.assertIsNone(bad_cal)

    def test_perspective_homography_handles_unequal_tilted_posts(self):
        geom = self.cal.post_geometry_summary(W, H)
        self.assertGreater(geom["perspective_height_ratio"], 1.5)
        self.assertNotEqual(geom["post1_tilt_deg"], 0.0)
        self.assertNotEqual(geom["post2_tilt_deg"], 0.0)

        # Homography maps all 4 clicked corners exactly to unit square corners
        corners_px = [P1_BOT, P1_TOP, P2_TOP, P2_BOT]
        expected_uv = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)]
        for px, uv_exp in zip(corners_px, expected_uv):
            uv_got = self.cal.px_to_uv(px, W, H)
            self.assertIsNotNone(uv_got)
            self.assertAlmostEqual(uv_got[0], uv_exp[0], places=4)
            self.assertAlmostEqual(uv_got[1], uv_exp[1], places=4)

        # Round-trip perspective centre (0.5, 0.5)
        mid_px = self.cal.uv_to_px((0.5, 0.5), W, H)
        self.assertIsNotNone(mid_px)
        mid_uv = self.cal.px_to_uv(mid_px, W, H)
        self.assertAlmostEqual(mid_uv[0], 0.5, places=4)
        self.assertAlmostEqual(mid_uv[1], 0.5, places=4)

    def test_ground_goal_crossing_and_net_settle_registers_goal(self):
        # Ball moves from penalty spot across the tilted ground goal line and settles inside net
        dets = [
            _make_det(10, 0.30, SPOT_XY, r_px=15.0, speed_px_s=0.0, in_flight=False),
            _make_det(11, 0.33, (350.0, 505.0), r_px=14.0, speed_px_s=950.0),
            _make_det(12, 0.37, (510.0, 455.0), r_px=13.0, speed_px_s=920.0),
            # Crosses ground goal line around (615, 422) into interior (u ~ 0.55, v ~ 0.25)
            _make_det(13, 0.40, (625.0, 380.0), r_px=12.0, speed_px_s=700.0),
            _make_det(14, 0.43, (645.0, 365.0), r_px=12.0, speed_px_s=180.0),
            _make_det(15, 0.47, (648.0, 370.0), r_px=12.0, speed_px_s=40.0),
        ]
        res = detect_goal_crossing(dets, self.cal, W, H, ball_seed_xy=SPOT_XY, ball_seed_radius_px=15.0)
        self.assertEqual(res.status, "GOAL")
        self.assertEqual(res.confidence, "HIGH")
        self.assertIsNotNone(res.crossing_uv)
        self.assertTrue(0.0 <= res.crossing_uv[0] <= 1.0)

    def test_airborne_top_corner_goal_with_net_capture_registers_goal(self):
        # High angled shot entering upper-right corner (near smaller far post) and dropping in net
        p_entry = self.cal.uv_to_px((0.78, 0.72), W, H)
        p_net = self.cal.uv_to_px((0.82, 0.68), W, H)
        p_drop = self.cal.uv_to_px((0.81, 0.56), W, H)
        dets = [
            _make_det(10, 0.30, SPOT_XY, r_px=15.0, speed_px_s=0.0, in_flight=False),
            _make_det(11, 0.33, (360.0, 440.0), r_px=14.0, speed_px_s=1100.0),
            _make_det(12, 0.37, (540.0, 355.0), r_px=12.5, speed_px_s=1050.0),
            _make_det(13, 0.40, p_entry, r_px=11.0, speed_px_s=900.0),
            _make_det(14, 0.43, p_net, r_px=11.0, speed_px_s=210.0),
            _make_det(15, 0.47, p_drop, r_px=11.0, speed_px_s=95.0),
        ]
        res = detect_goal_crossing(dets, self.cal, W, H, ball_seed_xy=SPOT_XY, ball_seed_radius_px=15.0)
        self.assertEqual(res.status, "GOAL")
        self.assertIn("Top", res.spot_label or "")

    def test_2d_overlap_pass_through_wide_in_front_is_rejected(self):
        # Ball overlaps the 2D goal quad from left to right at full speed and exits past Post 2
        p_in_1 = self.cal.uv_to_px((0.25, 0.45), W, H)
        p_in_2 = self.cal.uv_to_px((0.75, 0.50), W, H)
        p_out = self.cal.uv_to_px((1.25, 0.55), W, H)
        dets = [
            _make_det(10, 0.30, SPOT_XY, r_px=15.0, speed_px_s=0.0, in_flight=False),
            _make_det(11, 0.33, (390.0, 430.0), r_px=16.0, speed_px_s=1200.0),
            _make_det(12, 0.37, p_in_1, r_px=17.0, speed_px_s=1180.0),
            _make_det(13, 0.40, p_in_2, r_px=17.5, speed_px_s=1160.0),
            _make_det(14, 0.43, p_out, r_px=18.0, speed_px_s=1140.0),
        ]
        res = detect_goal_crossing(dets, self.cal, W, H, ball_seed_xy=SPOT_XY, ball_seed_radius_px=15.0)
        self.assertEqual(res.status, "NO_GOAL")

    def test_2d_overlap_with_oversized_ball_vs_goal_height_is_rejected(self):
        # With optional goal_height_m=2.0 m, ball r=28 px when goal post height ~150 px (expected r ~8.2 px)
        # proves the ball is flying much closer to the camera in front of the goal
        cal_with_h, _ = build_goal_calibration_from_points(
            P1_BOT, P1_TOP, P2_BOT, P2_TOP, W, H, goal_height_m=2.0
        )
        p_mid = cal_with_h.uv_to_px((0.45, 0.50), W, H)
        dets = [
            _make_det(10, 0.30, SPOT_XY, r_px=15.0, speed_px_s=0.0, in_flight=False),
            _make_det(11, 0.33, (360.0, 440.0), r_px=22.0, speed_px_s=1000.0),
            _make_det(12, 0.37, p_mid, r_px=28.0, speed_px_s=950.0),
        ]
        res = detect_goal_crossing(dets, cal_with_h, W, H, ball_seed_xy=SPOT_XY, ball_seed_radius_px=15.0)
        self.assertEqual(res.status, "NO_GOAL")
        self.assertEqual(res.entry_mode, "2d_overlap_in_front")

    def test_over_crossbar_overlap_rejected(self):
        p_low = self.cal.uv_to_px((0.50, 0.55), W, H)
        p_high = self.cal.uv_to_px((0.52, 0.90), W, H)
        p_over = self.cal.uv_to_px((0.55, 1.25), W, H)
        dets = [
            _make_det(10, 0.30, SPOT_XY, r_px=15.0, speed_px_s=0.0, in_flight=False),
            _make_det(11, 0.33, (400.0, 420.0), r_px=13.5, speed_px_s=1150.0),
            _make_det(12, 0.37, p_low, r_px=12.5, speed_px_s=1120.0),
            _make_det(13, 0.40, p_high, r_px=12.0, speed_px_s=1090.0),
            _make_det(14, 0.43, p_over, r_px=11.5, speed_px_s=1060.0),
        ]
        res = detect_goal_crossing(dets, self.cal, W, H, ball_seed_xy=SPOT_XY, ball_seed_radius_px=15.0)
        self.assertEqual(res.status, "NO_GOAL")
        self.assertEqual(res.entry_mode, "over_crossbar")

    def test_post_edge_graze_and_rebound_rejected(self):
        p_graze = self.cal.uv_to_px((0.015, 0.40), W, H)
        dets = [
            _make_det(10, 0.30, SPOT_XY, r_px=15.0, speed_px_s=0.0, in_flight=False),
            _make_det(11, 0.33, (350.0, 440.0), r_px=14.0, speed_px_s=1000.0),
            _make_det(12, 0.37, p_graze, r_px=13.5, speed_px_s=950.0),
            _make_det(13, 0.40, (320.0, 480.0), r_px=14.5, speed_px_s=700.0),
        ]
        res = detect_goal_crossing(dets, self.cal, W, H, ball_seed_xy=SPOT_XY, ball_seed_radius_px=15.0)
        self.assertEqual(res.status, "NO_GOAL")
        self.assertEqual(res.entry_mode, "boundary_graze")

    def test_single_frame_jump_across_quad_rejected(self):
        p_before = self.cal.uv_to_px((-0.25, 0.45), W, H)
        p_after = self.cal.uv_to_px((1.25, 0.55), W, H)
        dets = [
            _make_det(10, 0.30, SPOT_XY, r_px=15.0, speed_px_s=0.0, in_flight=False),
            _make_det(11, 0.33, p_before, r_px=14.0, speed_px_s=1200.0),
            _make_det(12, 0.37, p_after, r_px=14.0, speed_px_s=1200.0),
        ]
        res = detect_goal_crossing(dets, self.cal, W, H, ball_seed_xy=SPOT_XY, ball_seed_radius_px=15.0)
        self.assertEqual(res.status, "NO_GOAL")

    def test_ambiguous_shallow_overlap_reports_uncertain_with_limitations(self):
        # Only 1 shallow detection near edge inside quad and clip ends immediately -> cannot verify depth/net
        p_shallow = self.cal.uv_to_px((0.50, 0.08), W, H)
        dets = [
            _make_det(10, 0.30, SPOT_XY, r_px=15.0, speed_px_s=0.0, in_flight=False),
            _make_det(11, 0.33, (400.0, 480.0), r_px=14.0, speed_px_s=950.0),
            _make_det(12, 0.37, p_shallow, r_px=14.0, speed_px_s=920.0),
        ]
        res = detect_goal_crossing(dets, self.cal, W, H, ball_seed_xy=SPOT_XY, ball_seed_radius_px=15.0)
        self.assertEqual(res.status, "UNCERTAIN")
        self.assertIn(GOAL_MONOCULAR_LIMITATION, res.limitations)
        self.assertTrue(any("Goal physical height not provided" in lim for lim in res.limitations))
        self.assertTrue(any("Strong perspective skew" in lim for lim in res.limitations))

    def test_end_to_end_synthetic_video_tracker_goal_vs_wide_overlap(self):
        """Run ClickedBallTracker + compute_ball_kinematics + detect_goal_crossing on synthetic frames."""
        def _run_synthetic_kick(positions: List[Tuple[float, float]]) -> Tuple[str, object]:
            rng = np.random.default_rng(7)
            bg = np.zeros((H, W, 3), dtype=np.uint8)
            bg[:] = (50, 120, 60)
            # Draw tilted perspective goalpost structure on background
            cv2.line(bg, (int(P1_BOT[0]), int(P1_BOT[1])), (int(P1_TOP[0]), int(P1_TOP[1])), (240, 240, 240), 5)
            cv2.line(bg, (int(P2_BOT[0]), int(P2_BOT[1])), (int(P2_TOP[0]), int(P2_TOP[1])), (240, 240, 240), 4)
            cv2.line(bg, (int(P1_TOP[0]), int(P1_TOP[1])), (int(P2_TOP[0]), int(P2_TOP[1])), (240, 240, 240), 4)

            frames = []
            # 30 stationary frames so MOG2 settles, then flight positions
            for k in range(30 + len(positions)):
                f = cv2.add(bg.copy(), rng.integers(0, 4, (H, W, 3), dtype=np.uint8))
                bx, by = SPOT_XY if k < 30 else positions[k - 30]
                cv2.circle(f, (int(round(bx)), int(round(by))), 14, (0, 140, 255), -1)
                frames.append(f)

            seed, msg = create_ball_seed(frames[0], SPOT_XY)
            self.assertIsNotNone(seed, msg)
            tracker = ClickedBallTracker(seed, W, H)
            raw_dets = []
            for idx, f in enumerate(frames):
                d = tracker.update(f, idx, idx / 30.0)
                if d is not None:
                    raw_dets.append(d)
            summary = compute_ball_kinematics(
                raw_dets, W, H, len(frames), True,
                launch_frame=tracker.launch_frame,
                launch_time_sec=tracker.launch_time_sec,
            )
            res = detect_goal_crossing(
                list(summary.detections.values()),
                self.cal,
                W,
                H,
                ball_seed_xy=seed.point_xy,
                ball_seed_radius_px=seed.radius_px,
                ball_seed_frame_size=seed.frame_size,
            )
            return res.status, res

        # 1) Ball enters perspective goal mouth and stops in net -> GOAL
        goal_path = [
            (310.0, 520.0), (390.0, 480.0), (470.0, 440.0), (550.0, 405.0),
            (620.0, 375.0), (640.0, 365.0), (642.0, 368.0), (642.0, 369.0), (642.0, 369.0),
        ]
        status_goal, res_goal = _run_synthetic_kick(goal_path)
        self.assertEqual(status_goal, "GOAL", res_goal.reason)

        # 2) Ball flies fast across the 2D quad and continues outside past Post 2 -> NO_GOAL
        wide_path = [
            (320.0, 500.0), (410.0, 445.0), (500.0, 400.0), (590.0, 375.0),
            (690.0, 355.0), (790.0, 340.0), (900.0, 330.0), (1010.0, 325.0),
        ]
        status_wide, res_wide = _run_synthetic_kick(wide_path)
        self.assertEqual(status_wide, "NO_GOAL", res_wide.reason)


if __name__ == "__main__":
    unittest.main()
