"""Synthetic tests for the click-to-select ball tracker (no camera, no YOLO needed).

Run with:
    python -m unittest test_ball_tracker.py -v
Covers:
- White and orange ball tracking through moving leg & white sock distractors
- Camera shake / global lighting shift (>40% foreground) protection
- Tracking quality summary (in-flight frames, longest gap, confidence)
- Post-pose foot/ankle overlap detection filtering
"""

import math
import sys
import unittest

import cv2
import numpy as np

from analysis_types import PoseFrameMetrics
from ball_detector import BallFrameDetection, compute_ball_kinematics
from ball_tracker import (
    ClickedBallTracker,
    create_ball_seed,
    filter_foot_overlap_detections,
)
from config import COCO_KEYPOINTS

W, H, FPS = 1280, 720, 30


def _make_clip(kind: str, seed_rng: int = 1, shake_frame: int = -1):
    rng = np.random.default_rng(seed_rng)
    bg = np.zeros((H, W, 3), np.uint8)
    bg[:] = (60, 140, 70)
    bg = cv2.add(bg, rng.integers(0, 25, (H, W, 3), dtype=np.uint8))
    cv2.rectangle(bg, (100, 600), (1180, 612), (240, 240, 240), -1)  # white pitch line
    cv2.circle(bg, (640, 520), 6, (245, 245, 245), -1)  # penalty spot
    cv2.rectangle(bg, (900, 200), (930, 250), (30, 30, 220), -1)  # red cone

    def ball(img, x, y, r, v=(0, 0)):
        steps = 4 if (v[0] or v[1]) else 1
        for j in range(steps):
            px, py = int(x - v[0] * 0.5 * j / steps), int(y - v[1] * 0.5 * j / steps)
            cv2.circle(img, (px, py), r, (245, 245, 245) if kind == "white" else (0, 140, 255), -1)
            for ang in (0, 72, 144, 216, 288):
                qx = int(px + 0.55 * r * math.cos(math.radians(ang)))
                qy = int(py + 0.55 * r * math.sin(math.radians(ang)))
                cv2.circle(
                    img,
                    (qx, qy),
                    max(2, r // 4),
                    (20, 20, 20) if kind == "white" else (0, 60, 150),
                    -1,
                )

    start, v, r = (500.0, 520.0), (65.0, -16.0), 14
    frames = []
    for k in range(95):
        f = cv2.add(bg.copy(), rng.integers(0, 6, (H, W, 3), dtype=np.uint8))
        if k == shake_frame:
            # Simulate a sudden global lighting flash / tripod bump (>40% foreground)
            f = cv2.add(f, np.full_like(f, 110))
        if 40 <= k < 52:
            lx = 300 + (k - 40) * 18
            cv2.rectangle(f, (lx, 440), (lx + 40, 600), (120, 40, 20), -1)  # leg
        if 50 <= k < 75:
            sx = 700 - (k - 50) * 14
            cv2.rectangle(f, (sx, 470), (sx + 22, 540), (250, 250, 250), -1)  # white sock
        if k < 55:
            ball(f, *start, r)
        else:
            n = k - 55
            p = (start[0] + v[0] * n, start[1] + v[1] * n + 0.8 * n * n)
            if 0 < p[0] < W and 0 < p[1] < H:
                ball(f, p[0], p[1], r, v=(v[0], v[1] + 1.6 * n))
        frames.append(f)
    return frames


class TestClickedBallTracker(unittest.TestCase):
    def _run(self, kind, shake_frame: int = -1):
        frames = _make_clip(kind, shake_frame=shake_frame)
        seed, msg = create_ball_seed(frames[0], (502, 519))  # slightly off-centre click
        self.assertIsNotNone(seed, msg)
        self.assertAlmostEqual(seed.radius_px, 14, delta=4)
        tracker = ClickedBallTracker(seed, W, H)
        dets = [d for i, f in enumerate(frames) if (d := tracker.update(f, i, i / FPS)) is not None]
        return dets, tracker

    def test_white_ball_tracked_through_distractors(self):
        dets, tracker = self._run("white")
        still = [d for d in dets if not d.in_flight]
        flying = [d for d in dets if d.in_flight]
        for d in still:
            self.assertLess(math.hypot(d.center_xy[0] - 500, d.center_xy[1] - 520), 4.0)
        self.assertGreaterEqual(len(flying), 10)

        quality = tracker.get_quality_summary()
        self.assertEqual(quality.confidence, "HIGH")
        self.assertGreaterEqual(quality.tracked_flight_frames, 10)
        self.assertIsNotNone(quality.launch_frame)

        summary = compute_ball_kinematics(
            dets,
            W,
            H,
            95,
            True,
            launch_frame=tracker.launch_frame,
            launch_time_sec=tracker.launch_time_sec,
            shake_frame_count=tracker.shake_frame_count,
        )
        self.assertEqual(summary.tracking_confidence, "HIGH")
        self.assertAlmostEqual(summary.peak_speed_px_s, 2008, delta=250)

    def test_orange_ball(self):
        dets, _ = self._run("orange")
        self.assertGreaterEqual(len([d for d in dets if d.in_flight]), 10)

    def test_camera_shake_frame_flagged_and_does_not_false_launch(self):
        # Global lighting flash at frame 25 (well before real kick at frame 55)
        _, tracker = self._run("orange", shake_frame=25)
        self.assertGreaterEqual(tracker.shake_frame_count, 1)
        self.assertIn(25, tracker.shake_frames)
        # Real launch must still happen near frame 55-56, not at shake frame 25
        self.assertIsNotNone(tracker.launch_frame)
        self.assertGreaterEqual(tracker.launch_frame, 55)

    def test_filter_foot_overlap_removes_boot_false_positive(self):
        xy = np.zeros((17, 2), dtype=np.float64)
        conf = np.full(17, 0.9, dtype=np.float64)
        xy[COCO_KEYPOINTS["right_ankle"]] = [520.0, 515.0]
        xy[COCO_KEYPOINTS["left_ankle"]] = [420.0, 560.0]

        pose_map = {
            56: PoseFrameMetrics(56, 1.87, xy, conf, 10.0, 150.0, 110.0),
            57: PoseFrameMetrics(57, 1.90, xy, conf, 10.0, 150.0, 110.0),
            58: PoseFrameMetrics(58, 1.93, xy, conf, 10.0, 150.0, 110.0),
        }
        raw = [
            # Launch frame (56): preserved even if near the ankle
            BallFrameDetection(56, 1.87, (510, 505, 530, 525), (520.0, 515.0), 0.9, in_flight=True),
            # Frame 57: false positive right on the right ankle -> MUST be filtered
            BallFrameDetection(57, 1.90, (512, 507, 532, 527), (522.0, 517.0), 0.85, in_flight=True),
            # Frame 58: true ball well away from ankles -> MUST be kept
            BallFrameDetection(58, 1.93, (640, 470, 660, 490), (650.0, 480.0), 0.9, in_flight=True),
        ]
        kept = filter_foot_overlap_detections(raw, pose_map, ball_radius_px=14.0, conf_threshold=0.5, launch_frame=56)
        self.assertEqual([d.frame_index for d in kept], [56, 58])

    def test_click_outside_image_rejected(self):
        frames = _make_clip("white")
        seed, _ = create_ball_seed(frames[0], (-5, 10))
        self.assertIsNone(seed)

    def test_no_ultralytics_dependency(self):
        self.assertNotIn("ultralytics", sys.modules)


if __name__ == "__main__":
    unittest.main()
