"""Synthetic 3D goal-plane regression tests; no camera, GPU, or CV dependencies."""

from __future__ import annotations

import math
import random
import unittest
from collections import defaultdict
from typing import Dict, Tuple

from penalty_booth import BallSample, CONFIG, GoalLineDetector, passes_jump_gate


class PinholeScene:
    """Off-axis pinhole camera looking toward a face-on goal plane."""

    frame_size = (1280, 720)
    fx = 900.0
    fy = 900.0
    cx = 640.0
    cy = 360.0
    goal_width = 1.2
    goal_height = 2.0
    ball_diameter = 0.22
    camera = (0.65, 1.1, -4.5)
    target = (0.0, 1.0, 0.0)

    @staticmethod
    def _dot(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _sub(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return tuple(x - y for x, y in zip(a, b))

    @staticmethod
    def _cross(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    @classmethod
    def _unit(cls, a: Tuple[float, float, float]) -> Tuple[float, float, float]:
        length = math.sqrt(cls._dot(a, a))
        return tuple(v / length for v in a)

    def __init__(self) -> None:
        forward = self._unit(self._sub(self.target, self.camera))
        right = self._unit(self._cross(forward, (0.0, 1.0, 0.0)))
        up = self._cross(right, forward)
        self.forward, self.right, self.up = forward, right, up

    def project(self, point: Tuple[float, float, float]) -> Tuple[float, float, float]:
        q = self._sub(point, self.camera)
        depth = self._dot(q, self.forward)
        return (
            self.cx + self.fx * self._dot(q, self.right) / depth,
            self.cy - self.fy * self._dot(q, self.up) / depth,
            depth,
        )

    def detector(self, layout: str = "auto") -> GoalLineDetector:
        boxes = []
        for world_x in (-self.goal_width / 2.0, self.goal_width / 2.0):
            bottom = self.project((world_x, 0.0, 0.0))
            top = self.project((world_x, self.goal_height, 0.0))
            boxes.append(
                (
                    bottom[0] - 1.0,
                    min(bottom[1], top[1]),
                    2.0,
                    abs(bottom[1] - top[1]),
                )
            )
        detector = GoalLineDetector(
            boxes[0],
            boxes[1],
            frame_size=self.frame_size,
            goal_width_m=self.goal_width,
            camera_intrinsics=(self.fx, self.fy, self.cx, self.cy),
            ball_diameter_m=self.ball_diameter,
            layout=layout,
        )
        start = self.project((0.0, 0.2, -1.8))
        detector.set_kicker_side_from_point(
            start[:2], self.fx * (self.ball_diameter / 2.0) / start[2]
        )
        return detector

    def trace(
        self,
        detector: GoalLineDetector,
        target_x: float,
        target_y: float,
        *,
        noisy: bool = False,
        dropped_plane_sample: bool = False,
        miss: bool = False,
        seed: int = 0,
    ) -> str:
        rng = random.Random(seed)
        speed_m_s = 3.0 + (seed % 8) * 2.0
        z_values = [
            -1.6,
            -0.8,
            -0.2 * speed_m_s / 10.0,
            0.0,
            0.25 * speed_m_s / 10.0,
            0.9 * speed_m_s / 10.0,
        ]
        if miss:
            z_values = [-1.6, -1.2, -0.8, -0.4]
        elif dropped_plane_sample:
            drop_index = min(range(1, len(z_values)), key=lambda idx: abs(z_values[idx]))
            z_values.pop(drop_index)
        samples = []
        for index, z in enumerate(z_values):
            world = (target_x + 0.025 * z, target_y + 0.06 * z, z)
            px, py, depth = self.project(world)
            radius = self.fx * (self.ball_diameter / 2.0) / depth
            if noisy:
                px += rng.gauss(0.0, 0.35)
                py += rng.gauss(0.0, 0.35)
                radius *= 1.0 + rng.gauss(0.0, 0.015)
            samples.append((px, py, radius, index / 60.0))

        result = None
        for previous, current in zip(samples, samples[1:]):
            if hasattr(detector, "_plane_normal"):
                result = detector.check_crossing(
                    previous[:2], current[:2], current[2], samples[0][2], radius_at_p1=previous[2]
                )
            else:
                result = detector.check_crossing(previous[:2], current[:2], current[2], samples[0][2])
            if result is not None:
                break
        return result.verdict if result is not None else "MISS"


class TestGoalPlaneDecision(unittest.TestCase):
    def setUp(self) -> None:
        self.scene = PinholeScene()

    def test_goal_at_bottom_and_top_of_posts(self) -> None:
        for height in (0.02, self.scene.goal_height - 0.02):
            with self.subTest(height=height):
                self.assertEqual(self.scene.trace(self.scene.detector(), 0.0, height), "GOAL")

    def test_goal_with_dropped_sample_at_plane(self) -> None:
        self.assertEqual(
            self.scene.trace(
                self.scene.detector(), 0.15, 1.1, dropped_plane_sample=True
            ),
            "GOAL",
        )

    def test_normal_and_reversed_labels_use_inferred_camera_geometry(self) -> None:
        for layout in ("auto", "behind", "reversed"):
            with self.subTest(layout=layout):
                self.assertEqual(
                    self.scene.trace(self.scene.detector(layout=layout), -0.1, 0.9),
                    "GOAL",
                )

    def test_wide_just_outside_post_centres(self) -> None:
        self.assertEqual(self.scene.trace(self.scene.detector(), 0.62, 1.0), "WIDE")

    def test_miss_without_plane_crossing(self) -> None:
        self.assertEqual(self.scene.trace(self.scene.detector(), 0.0, 1.0, miss=True), "MISS")

    def test_off_axis_noisy_goal_and_post_box_edge_sensitivity(self) -> None:
        detector = self.scene.detector()
        self.assertEqual(self.scene.trace(detector, -0.2, 1.3, noisy=True, seed=31), "GOAL")
        inner_gap_px = detector.right_box[0] - (
            detector.left_box[0] + detector.left_box[2]
        )
        self.assertAlmostEqual(
            detector.metres_per_pixel,
            self.scene.goal_width / inner_gap_px,
        )
        # A shared 2 px bottom-edge bias changes inferred post height by about 1 cm.
        original_height = detector.goal_height_m
        boxes = [
            (box[0], box[1], box[2], box[3] + 2.0)
            for box in (detector.left_box, detector.right_box)
        ]
        detector2 = GoalLineDetector(
            boxes[0],
            boxes[1],
            frame_size=self.scene.frame_size,
            goal_width_m=self.scene.goal_width,
            camera_intrinsics=(self.scene.fx, self.scene.fy, self.scene.cx, self.scene.cy),
            ball_diameter_m=self.scene.ball_diameter,
        )
        self.assertAlmostEqual(detector2.goal_height_m - original_height, 0.0104, places=3)

    def test_calibrated_batch_confusion_matrix(self) -> None:
        """Bounded 70-shot batch spans aim, height, speed spacing, noise, and dropouts."""
        scene = self.scene
        truth_and_params = []
        for i in range(30):
            target_x = -0.52 + (i % 10) * 0.115
            target_y = 0.08 + (i % 15) * 0.13
            truth_and_params.append(("GOAL", target_x, target_y, i % 2 == 0, i % 3 == 0, False, i))
        for i in range(20):
            side = -1.0 if i % 2 else 1.0
            truth_and_params.append(("WIDE", side * (0.62 + (i % 4) * 0.04), 0.2 + (i % 8) * 0.2, i % 2 == 0, i % 3 == 0, False, 100 + i))
        for i in range(20):
            truth_and_params.append(("MISS", 0.0, 0.2 + (i % 8) * 0.2, i % 2 == 0, False, True, 200 + i))

        matrix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        clean_goal_wides = 0
        for truth, x, y, noisy, dropped, miss, seed in truth_and_params:
            predicted = scene.trace(
                scene.detector(), x, y, noisy=noisy, dropped_plane_sample=dropped, miss=miss, seed=seed
            )
            matrix[truth][predicted] += 1
            if truth == "GOAL" and not noisy and predicted == "WIDE":
                clean_goal_wides += 1

        print("Synthetic calibrated confusion matrix (truth rows, verdict columns):")
        print({key: dict(value) for key, value in matrix.items()})
        self.assertEqual(sum(sum(row.values()) for row in matrix.values()), 70)
        self.assertEqual(clean_goal_wides, 0)
        correct = sum(matrix[label].get(label, 0) for label in ("GOAL", "WIDE", "MISS"))
        self.assertGreaterEqual(correct / 70.0, 0.95)

    def test_nonfinite_inputs_and_invalid_width_are_rejected_safely(self) -> None:
        detector = self.scene.detector()
        self.assertIsNone(detector.check_crossing((math.nan, 0.0), (1.0, 2.0)))
        invalid = BallSample(math.inf, 1.0, 4.0, 0.0)
        timeout = detector.check_timeout_or_occlusion([invalid], 4.0, timed_out=True)
        self.assertIsNotNone(timeout)
        self.assertEqual(timeout.verdict, "MISS")
        with self.assertRaisesRegex(ValueError, "--goal-width"):
            GoalLineDetector(
                (0.0, 0.0, 2.0, 20.0),
                (20.0, 0.0, 2.0, 20.0),
                goal_width_m=math.nan,
            )
        with self.assertRaisesRegex(ValueError, "--ball-diameter-m"):
            GoalLineDetector(
                (0.0, 0.0, 20.0, 200.0),
                (200.0, 0.0, 20.0, 200.0),
                goal_width_m=1.2,
                camera_intrinsics=(900.0, 900.0, 640.0, 360.0),
            )
        with self.assertRaisesRegex(ValueError, "camera intrinsics"):
            GoalLineDetector(
                (0.0, 0.0, 20.0, 200.0),
                (200.0, 0.0, 20.0, 200.0),
                goal_width_m=1.2,
                ball_diameter_m=self.scene.ball_diameter,
            )
        for radius in (1.0, 1000.0):
            coords = detector._plane_coordinates((640.0, 360.0), radius)
            self.assertIsNotNone(coords)
            self.assertTrue(all(math.isfinite(value) for value in coords))

    def test_frame_shrink_recomputes_plane_calibration(self) -> None:
        detector = self.scene.detector()
        original_width_px = detector.gap_width_px
        detector.rescale_if_needed(640, 360)
        self.assertAlmostEqual(detector.gap_width_px, original_width_px / 2.0)
        self.assertAlmostEqual(detector.goal_height_m, self.scene.goal_height, delta=0.02)

    def test_old_timeout_rule_reproduces_false_wide_and_new_plane_returns_miss(self) -> None:
        boxes = ((380.0, 260.0, 20.0, 180.0), (600.0, 280.0, 20.0, 160.0))
        old_image_detector = GoalLineDetector(
            *boxes,
            frame_size=self.scene.frame_size,
            goal_width_m=2.0,
            legacy_image_mode=True,
        )
        old_image_detector.set_kicker_side_from_point((500.0, 620.0))
        near_plane_outside_posts = BallSample(350.0, 352.0, 12.0, 1.0)
        # This is the exact old timeout predicate, retained here as a reproduction.
        old_u = old_image_detector.project_t((near_plane_outside_posts.x, near_plane_outside_posts.y))
        old_near_line = abs(old_image_detector.signed_distance_from_line(
            (near_plane_outside_posts.x, near_plane_outside_posts.y)
        )) <= float(CONFIG["GOAL_LINE_AREA_HEIGHT_FRAC"]) * old_image_detector.gap_height_px
        self.assertTrue(old_near_line and (old_u < 0.0 or old_u > 1.0))

        calibrated = self.scene.detector()
        new_result = calibrated.check_timeout_or_occlusion(
            [near_plane_outside_posts], 12.0, timed_out=True
        )
        self.assertIsNotNone(new_result)
        self.assertEqual(new_result.verdict, "MISS")

    def test_seeded_bad_coordinate_fuzz_does_not_raise(self) -> None:
        detector = self.scene.detector()
        rng = random.Random(20261216)
        bad_values = (math.nan, math.inf, -math.inf)
        for index in range(500):
            point1 = (
                rng.uniform(-1000.0, 2000.0) if index % 3 else bad_values[index % 3],
                rng.uniform(-1000.0, 2000.0),
            )
            point2 = (
                rng.uniform(-1000.0, 2000.0),
                bad_values[(index + 1) % 3] if index % 5 == 0 else rng.uniform(-1000.0, 2000.0),
            )
            result = detector.check_crossing(
                point1,
                point2,
                radius_at_p2=(-1.0 if index % 7 == 0 else rng.uniform(1.0, 50.0)),
                initial_radius=rng.uniform(1.0, 50.0),
            )
            self.assertTrue(result is None or result.verdict in {"GOAL", "WIDE", "OVER"})
            sample = BallSample(point1[0], point1[1], 5.0, index / 30.0)
            timeout = detector.check_timeout_or_occlusion([sample], 5.0, timed_out=True)
            self.assertIsNotNone(timeout)
            self.assertEqual(timeout.verdict, "MISS")

    def test_jump_gate_accepts_true_fast_projected_steps(self) -> None:
        dt = 1.0 / 60.0
        for speed_m_s in (3.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0):
            with self.subTest(speed_m_s=speed_m_s):
                points = [
                    self.scene.project((0.1 + 0.02 * z, 1.0 + 0.05 * z, z))[:2]
                    for z in (-2.0, -2.0 + speed_m_s * dt, -2.0 + 2.0 * speed_m_s * dt)
                ]
                before, previous, current = points
                vx = (previous[0] - before[0]) / dt
                vy = (previous[1] - before[1]) / dt
                self.assertTrue(
                    passes_jump_gate(
                        previous,
                        vx,
                        vy,
                        dt,
                        current,
                        ball_radius=12.0,
                        max_speed_px_s=20000.0,
                        in_flight=True,
                    )
                )


if __name__ == "__main__":
    unittest.main()
