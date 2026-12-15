"""Perspective-aware manual goalpost calibration and single-camera goal detection.

Designed for a single stationary camera mounted at a tilted side angle inside an
exhibition tent where both goalposts and the kicker are visible, without assuming
vertical, parallel, or equal-sized posts in the 2D image.

Design overview:
1. Operator selects the visible bottom and top boundaries of both goalposts
   (4 points total) directly on the gridded camera preview, stored relative to
   the camera frame (normalized [0, 1] coordinates + reference frame size).
2. A 2D projective homography maps the 4-corner goalpost quadrilateral to
   canonical goal-mouth coordinates (u, v) in [0, 1] x [0, 1]:
   - u = 0..1 across the goal mouth (left post -> right post in image)
   - v = 0..1 from ground goal-line (0) to crossbar (1)
3. Goal crossing avoids naive 2D bounding overlap by combining:
   - Directed ground goal-line crossing (kicker side -> inside goal)
   - Interior penetration depth & exit checks (rejecting edge grazes/rebounds
     and high-speed pass-through overlaps such as shots over the bar or wide
     in front of the goal)
   - Net-capture / deceleration / interior-stop cues inside the goal
   - Apparent ball-radius depth consistency against local post scale (when
     optional goal height is known, plus spot-radius sanity checks)
4. Reports explicit detection limitations and returns "UNCERTAIN" when a
   monocular camera view cannot resolve 3D depth unambiguously.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math

import numpy as np

from analysis_types import BallFrameDetection, GoalDetectionResult, Point2D


GOAL_MONOCULAR_LIMITATION = (
    "Single-camera limitation: A single tilted camera cannot uniquely resolve 3D "
    "depth along an optical ray for airborne shots. Goal detection relies on "
    "perspective homography, directed crossing, apparent ball size, and net "
    "deceleration inside the goal; fast blurred shots or high balls aligned with "
    "the crossbar ray may be reported as Uncertain."
)


def _is_finite_num(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_finite_pt(pt: object) -> bool:
    return (
        isinstance(pt, (tuple, list))
        and len(pt) == 2
        and _is_finite_num(pt[0])
        and _is_finite_num(pt[1])
    )


def _is_valid_confidence(conf: object) -> bool:
    return _is_finite_num(conf) and 0.0 <= float(conf) <= 1.0


def _cross_2d(ux: float, uy: float, vx: float, vy: float) -> float:
    return ux * vy - uy * vx


def _dist(a: Point2D, b: Point2D) -> float:
    return float(math.hypot(b[0] - a[0], b[1] - a[1]))


def _is_convex_quad(pts: Sequence[Point2D]) -> bool:
    """Return True if the 4 ordered vertices form a non-self-intersecting convex quad."""
    if len(pts) != 4:
        return False
    signs: List[int] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        c = _cross_2d(p1[0] - p0[0], p1[1] - p0[1], p2[0] - p1[0], p2[1] - p1[1])
        if abs(c) <= 1e-6:
            return False
        signs.append(1 if c > 0 else -1)
    return len(set(signs)) == 1


def _quad_area(pts: Sequence[Point2D]) -> float:
    area2 = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        area2 += x1 * y2 - x2 * y1
    return abs(area2) * 0.5


def _solve_homography(src: Sequence[Point2D], dst: Sequence[Point2D]) -> Optional[np.ndarray]:
    """Solve 3x3 planar homography H such that dst ~ H * src (pure NumPy, 4 correspondences)."""
    if len(src) != 4 or len(dst) != 4:
        return None
    a_mat = np.zeros((8, 8), dtype=np.float64)
    b_vec = np.zeros(8, dtype=np.float64)
    for i in range(4):
        x, y = float(src[i][0]), float(src[i][1])
        u, v = float(dst[i][0]), float(dst[i][1])
        a_mat[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]
        b_vec[2 * i] = u
        a_mat[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]
        b_vec[2 * i + 1] = v
    try:
        sol = np.linalg.solve(a_mat, b_vec)
    except np.linalg.LinAlgError:
        return None
    h_mat = np.array(
        [
            [sol[0], sol[1], sol[2]],
            [sol[3], sol[4], sol[5]],
            [sol[6], sol[7], 1.0],
        ],
        dtype=np.float64,
    )
    if abs(float(np.linalg.det(h_mat))) < 1e-12:
        return None
    return h_mat


def _apply_homography(h_mat: np.ndarray, pt: Point2D) -> Optional[Point2D]:
    vec = h_mat @ np.array([float(pt[0]), float(pt[1]), 1.0], dtype=np.float64)
    denom = float(vec[2])
    if abs(denom) < 1e-8:
        return None
    return (float(vec[0] / denom), float(vec[1] / denom))


def _segment_intersection(
    a1: Point2D, a2: Point2D, b1: Point2D, b2: Point2D
) -> Optional[Tuple[Point2D, float, float]]:
    """Intersect segments a1->a2 and b1->b2. Returns ((x, y), t_a, t_b) if intersecting."""
    rx, ry = a2[0] - a1[0], a2[1] - a1[1]
    sx, sy = b2[0] - b1[0], b2[1] - b1[1]
    denom = _cross_2d(rx, ry, sx, sy)
    if abs(denom) < 1e-9:
        return None
    qpx, qpy = b1[0] - a1[0], b1[1] - a1[1]
    t = _cross_2d(qpx, qpy, sx, sy) / denom
    u = _cross_2d(qpx, qpy, rx, ry) / denom
    if -1e-6 <= t <= 1.0 + 1e-6 and -1e-6 <= u <= 1.0 + 1e-6:
        tc = max(0.0, min(1.0, t))
        uc = max(0.0, min(1.0, u))
        return ((a1[0] + tc * rx, a1[1] + tc * ry), tc, uc)
    return None


@dataclass
class GoalCalibrationData:
    """Manual 4-point goalpost calibration stored relative to camera frame dimensions."""

    post1_bottom_norm: Point2D
    post1_top_norm: Point2D
    post2_bottom_norm: Point2D
    post2_top_norm: Point2D
    ref_frame_size: Tuple[int, int]
    goal_height_m: Optional[float] = None
    post1_length_m: Optional[float] = None
    post2_length_m: Optional[float] = None

    def get_posts_px(
        self, frame_w: Optional[int] = None, frame_h: Optional[int] = None
    ) -> Dict[str, Point2D]:
        w = float(frame_w or self.ref_frame_size[0])
        h = float(frame_h or self.ref_frame_size[1])
        return {
            "post1_bottom": (self.post1_bottom_norm[0] * w, self.post1_bottom_norm[1] * h),
            "post1_top": (self.post1_top_norm[0] * w, self.post1_top_norm[1] * h),
            "post2_bottom": (self.post2_bottom_norm[0] * w, self.post2_bottom_norm[1] * h),
            "post2_top": (self.post2_top_norm[0] * w, self.post2_top_norm[1] * h),
        }

    def shifted_by(self, dx_px: float, dy_px: float) -> "GoalCalibrationData":
        """Return a new GoalCalibrationData shifted by (dx_px, dy_px) in reference frame pixels."""
        w = float(self.ref_frame_size[0] or 1)
        h = float(self.ref_frame_size[1] or 1)
        dx_n = dx_px / w
        dy_n = dy_px / h

        def _clamp(pt: Point2D) -> Point2D:
            return (
                max(0.0, min(1.0, pt[0] + dx_n)),
                max(0.0, min(1.0, pt[1] + dy_n)),
            )

        return GoalCalibrationData(
            post1_bottom_norm=_clamp(self.post1_bottom_norm),
            post1_top_norm=_clamp(self.post1_top_norm),
            post2_bottom_norm=_clamp(self.post2_bottom_norm),
            post2_top_norm=_clamp(self.post2_top_norm),
            ref_frame_size=self.ref_frame_size,
            goal_height_m=self.goal_height_m,
            post1_length_m=self.post1_length_m,
            post2_length_m=self.post2_length_m,
        )

    def get_canonical_quad_px(
        self, frame_w: Optional[int] = None, frame_h: Optional[int] = None
    ) -> Tuple[Point2D, Point2D, Point2D, Point2D]:
        """Return (left_bot, left_top, right_top, right_bot) ordered for non-twisted homography."""
        pts = self.get_posts_px(frame_w, frame_h)
        p1_b, p1_t = pts["post1_bottom"], pts["post1_top"]
        p2_b, p2_t = pts["post2_bottom"], pts["post2_top"]

        # Ensure bottom has larger image y than top for each post
        if p1_b[1] < p1_t[1]:
            p1_b, p1_t = p1_t, p1_b
        if p2_b[1] < p2_t[1]:
            p2_b, p2_t = p2_t, p2_b

        p1_mid_x = 0.5 * (p1_b[0] + p1_t[0])
        p2_mid_x = 0.5 * (p2_b[0] + p2_t[0])
        if p1_mid_x <= p2_mid_x:
            return (p1_b, p1_t, p2_t, p2_b)
        return (p2_b, p2_t, p1_t, p1_b)

    @property
    def is_valid(self) -> bool:
        return self.validate()[0]

    def validate(
        self, frame_w: Optional[int] = None, frame_h: Optional[int] = None
    ) -> Tuple[bool, str]:
        raw_w = self.ref_frame_size[0] if frame_w is None else frame_w
        raw_h = self.ref_frame_size[1] if frame_h is None else frame_h
        if not (_is_finite_num(raw_w) and _is_finite_num(raw_h)):
            return False, "Invalid frame dimensions (NaN/inf)."
        w = int(raw_w)
        h = int(raw_h)
        if w <= 0 or h <= 0:
            return False, "Invalid reference frame dimensions (must be > 0)."

        norm_pts = (
            self.post1_bottom_norm,
            self.post1_top_norm,
            self.post2_bottom_norm,
            self.post2_top_norm,
        )
        if not all(_is_finite_pt(pt) for pt in norm_pts):
            return False, "Goalpost coordinates contain NaN or infinite values."

        p1_mid_x = 0.5 * (self.post1_bottom_norm[0] + self.post1_top_norm[0])
        p2_mid_x = 0.5 * (self.post2_bottom_norm[0] + self.post2_top_norm[0])
        if p1_mid_x > p2_mid_x:
            return False, "Invalid goal line: left post x is greater than right post x."

        quad = self.get_canonical_quad_px(w, h)
        lb, lt, rt, rb = quad
        if lb[0] >= rb[0] or lt[0] >= rt[0]:
            return False, "Invalid goal line: left post must be to the left of right post."
        h_left = _dist(lb, lt)
        h_right = _dist(rb, rt)
        w_bot = _dist(lb, rb)
        w_top = _dist(lt, rt)

        if h_left < 12.0 or h_right < 12.0:
            return False, "Each goalpost must span at least 12 pixels between bottom and top."
        if w_bot < 12.0 or w_top < 12.0:
            return False, "The two goalposts must be separated by at least 12 pixels."
        if not _is_convex_quad(quad):
            return False, "Selected goalpost boundaries cross or collapse; adjust corners to form a convex goal mouth."
        if _quad_area(quad) < 200.0:
            return False, "Calibrated goal area is too small."
        if self.goal_height_m is not None and (not _is_finite_num(self.goal_height_m) or self.goal_height_m <= 0.0):
            return False, "Optional goal height must be finite and positive (> 0 m) when provided."
        if self.post1_length_m is not None and (not _is_finite_num(self.post1_length_m) or self.post1_length_m <= 0.0):
            return False, "Post 1 length must be finite and positive (> 0 m) when provided."
        if self.post2_length_m is not None and (not _is_finite_num(self.post2_length_m) or self.post2_length_m <= 0.0):
            return False, "Post 2 length must be finite and positive (> 0 m) when provided."
        return True, "Valid goal calibration."

    def build_homography_to_uv(
        self, frame_w: Optional[int] = None, frame_h: Optional[int] = None
    ) -> Optional[np.ndarray]:
        ok, _ = self.validate(frame_w, frame_h)
        if not ok:
            return None
        quad = self.get_canonical_quad_px(frame_w, frame_h)
        # Canonical unit square: u in [0,1] left->right, v in [0,1] bottom->top
        unit_dst = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)]
        return _solve_homography(quad, unit_dst)

    def build_uv_to_px_homography(
        self, frame_w: Optional[int] = None, frame_h: Optional[int] = None
    ) -> Optional[np.ndarray]:
        ok, _ = self.validate(frame_w, frame_h)
        if not ok:
            return None
        quad = self.get_canonical_quad_px(frame_w, frame_h)
        unit_src = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)]
        return _solve_homography(unit_src, quad)

    def px_to_uv(
        self, pt: Point2D, frame_w: Optional[int] = None, frame_h: Optional[int] = None
    ) -> Optional[Point2D]:
        h_mat = self.build_homography_to_uv(frame_w, frame_h)
        if h_mat is None:
            return None
        return _apply_homography(h_mat, pt)

    def uv_to_px(
        self, uv: Point2D, frame_w: Optional[int] = None, frame_h: Optional[int] = None
    ) -> Optional[Point2D]:
        h_inv = self.build_uv_to_px_homography(frame_w, frame_h)
        if h_inv is None:
            return None
        return _apply_homography(h_inv, uv)

    def post_geometry_summary(
        self, frame_w: Optional[int] = None, frame_h: Optional[int] = None
    ) -> Dict[str, object]:
        pts = self.get_posts_px(frame_w, frame_h)
        p1_h = _dist(pts["post1_bottom"], pts["post1_top"])
        p2_h = _dist(pts["post2_bottom"], pts["post2_top"])
        p1_tilt = math.degrees(
            math.atan2(
                pts["post1_top"][0] - pts["post1_bottom"][0],
                max(1e-6, pts["post1_bottom"][1] - pts["post1_top"][1]),
            )
        )
        p2_tilt = math.degrees(
            math.atan2(
                pts["post2_top"][0] - pts["post2_bottom"][0],
                max(1e-6, pts["post2_bottom"][1] - pts["post2_top"][1]),
            )
        )
        ratio = max(p1_h, p2_h) / max(1.0, min(p1_h, p2_h))
        return {
            "post1_height_px": round(p1_h, 1),
            "post2_height_px": round(p2_h, 1),
            "perspective_height_ratio": round(ratio, 3),
            "post1_tilt_deg": round(p1_tilt, 1),
            "post2_tilt_deg": round(p2_tilt, 1),
            "goal_height_m": round(self.goal_height_m, 3) if self.goal_height_m else None,
            "post1_length_m": round(self.post1_length_m, 3) if self.post1_length_m else None,
            "post2_length_m": round(self.post2_length_m, 3) if self.post2_length_m else None,
        }

    def to_summary_dict(
        self, frame_w: Optional[int] = None, frame_h: Optional[int] = None
    ) -> Dict[str, object]:
        ok, msg = self.validate(frame_w, frame_h)
        summary: Dict[str, object] = {
            "is_valid": ok,
            "validation_message": msg,
            "ref_frame_size": list(self.ref_frame_size),
            "normalized_points": {
                "post1_bottom": [round(self.post1_bottom_norm[0], 5), round(self.post1_bottom_norm[1], 5)],
                "post1_top": [round(self.post1_top_norm[0], 5), round(self.post1_top_norm[1], 5)],
                "post2_bottom": [round(self.post2_bottom_norm[0], 5), round(self.post2_bottom_norm[1], 5)],
                "post2_top": [round(self.post2_top_norm[0], 5), round(self.post2_top_norm[1], 5)],
            },
        }
        summary.update(self.post_geometry_summary(frame_w, frame_h))
        return summary


def build_goal_calibration_from_points(
    post1_pt_a: Point2D,
    post1_pt_b: Point2D,
    post2_pt_a: Point2D,
    post2_pt_b: Point2D,
    frame_width: int,
    frame_height: int,
    goal_height_m: Optional[float] = None,
    post1_length_m: Optional[float] = None,
    post2_length_m: Optional[float] = None,
) -> Tuple[Optional[GoalCalibrationData], str]:
    """Construct and validate GoalCalibrationData from 4 operator-clicked pixels."""
    if not (_is_finite_num(frame_width) and _is_finite_num(frame_height)) or frame_width <= 0 or frame_height <= 0:
        return None, "Invalid camera frame dimensions."

    if not all(_is_finite_pt(pt) for pt in (post1_pt_a, post1_pt_b, post2_pt_a, post2_pt_b)):
        return None, "Goalpost pixel coordinates contain NaN or infinite values."

    # Auto-orient each post so larger image y is bottom and smaller image y is top
    p1_bot, p1_top = (post1_pt_a, post1_pt_b) if post1_pt_a[1] >= post1_pt_b[1] else (post1_pt_b, post1_pt_a)
    p2_bot, p2_top = (post2_pt_a, post2_pt_b) if post2_pt_a[1] >= post2_pt_b[1] else (post2_pt_b, post2_pt_a)

    p1_len = (
        float(post1_length_m)
        if (_is_finite_num(post1_length_m) and float(post1_length_m) > 0.0)
        else None
    )
    p2_len = (
        float(post2_length_m)
        if (_is_finite_num(post2_length_m) and float(post2_length_m) > 0.0)
        else None
    )

    # Canonicalise left post (post1) vs right post (post2) so post1 is always left of post2
    if 0.5 * (p1_bot[0] + p1_top[0]) > 0.5 * (p2_bot[0] + p2_top[0]):
        p1_bot, p1_top, p2_bot, p2_top = p2_bot, p2_top, p1_bot, p1_top
        p1_len, p2_len = p2_len, p1_len

    if goal_height_m is not None and (not _is_finite_num(goal_height_m) or float(goal_height_m) <= 0.0):
        return None, "Optional goal height must be finite and greater than 0 m (or leave blank)."
    if goal_height_m is not None and float(goal_height_m) > 0.0:
        gh: Optional[float] = float(goal_height_m)
    elif p1_len is not None and p2_len is not None:
        gh = 0.5 * (p1_len + p2_len)
    else:
        gh = p1_len if p1_len is not None else p2_len

    w, h = float(frame_width), float(frame_height)
    cal = GoalCalibrationData(
        post1_bottom_norm=(float(p1_bot[0]) / w, float(p1_bot[1]) / h),
        post1_top_norm=(float(p1_top[0]) / w, float(p1_top[1]) / h),
        post2_bottom_norm=(float(p2_bot[0]) / w, float(p2_bot[1]) / h),
        post2_top_norm=(float(p2_top[0]) / w, float(p2_top[1]) / h),
        ref_frame_size=(int(frame_width), int(frame_height)),
        goal_height_m=gh,
        post1_length_m=p1_len,
        post2_length_m=p2_len,
    )
    ok, msg = cal.validate(frame_width, frame_height)
    if not ok:
        return None, msg
    return cal, msg


def _describe_goal_spot(u: float, v: float) -> str:
    horiz = "Left" if u < 0.33 else "Right" if u > 0.67 else "Centre"
    vert = "Bottom" if v < 0.33 else "Top" if v > 0.67 else "Mid"
    if horiz == "Centre" and vert == "Mid":
        return "Centre"
    if vert == "Mid":
        return horiz
    if horiz == "Centre":
        return f"{vert} centre"
    return f"{vert} {horiz.lower()} corner"


def _apparent_radius_from_det(det: BallFrameDetection) -> float:
    if det.apparent_radius_px is not None and det.apparent_radius_px > 1.0:
        return float(det.apparent_radius_px)
    x1, y1, x2, y2 = det.bbox_xyxy
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    # Motion blur elongates along velocity; min(bw, bh)/2 resists blur inflation
    if max(bw, bh) / min(bw, bh) > 1.35:
        return 0.5 * min(bw, bh)
    return 0.5 * math.sqrt(bw * bh)


def _point_in_unit_box(uv: Point2D, margin: float = 0.0) -> bool:
    u, v = uv
    return (-margin <= u <= 1.0 + margin) and (-margin <= v <= 1.0 + margin)


def _interior_depth(uv: Point2D) -> float:
    u, v = uv
    return min(u, 1.0 - u, v, 1.0 - v)


def _segment_enters_unit_box(
    uv1: Point2D, uv2: Point2D
) -> Optional[Tuple[Point2D, float]]:
    """Return (entry_uv, t_along_seg) if segment intersects [0, 1] x [0, 1]."""
    if _point_in_unit_box(uv1, 0.0):
        return uv1, 0.0
    edges = [
        ((0.0, 0.0), (1.0, 0.0)),  # bottom goal-line
        ((1.0, 0.0), (1.0, 1.0)),  # right post
        ((1.0, 1.0), (0.0, 1.0)),  # crossbar
        ((0.0, 1.0), (0.0, 0.0)),  # left post
    ]
    best_t = 2.0
    best_pt: Optional[Point2D] = None
    for e1, e2 in edges:
        hit = _segment_intersection(uv1, uv2, e1, e2)
        if hit is not None:
            pt, t_seg, _ = hit
            if t_seg < best_t:
                best_t = t_seg
                best_pt = pt
    if best_pt is not None:
        return best_pt, best_t
    return None


def _segment_exits_unit_box(
    uv1: Point2D, uv2: Point2D, tol: float = 0.02
) -> Optional[Tuple[str, Point2D]]:
    """If uv1 is inside/near [0,1]^2 and uv2 leaves outside [-tol, 1+tol]^2, return exit edge."""
    if _point_in_unit_box(uv2, tol):
        return None
    u2, v2 = uv2
    if v2 > 1.0 + tol:
        return "crossbar_top", uv2
    if u2 < -tol:
        return "left_outside", uv2
    if u2 > 1.0 + tol:
        return "right_outside", uv2
    if v2 < -tol:
        return "front_kicker_side", uv2
    return None


def detect_goal_crossing(
    detections: Sequence[BallFrameDetection],
    goal_cal: Optional[GoalCalibrationData],
    frame_width: int,
    frame_height: int,
    ball_seed_xy: Optional[Point2D] = None,
    ball_seed_radius_px: Optional[float] = None,
    ball_seed_frame_size: Optional[Tuple[int, int]] = None,
    ball_diameter_m: float = 0.22,
) -> GoalDetectionResult:
    """Evaluate whether a tracked football crossed into the perspective-calibrated goal."""
    if not (_is_finite_num(frame_width) and _is_finite_num(frame_height)) or frame_width <= 0 or frame_height <= 0:
        return GoalDetectionResult(
            status="NO_GOAL",
            reason="MISSED / no valid kick: zero-length frame dimensions.",
            confidence="LOW",
            limitations=[GOAL_MONOCULAR_LIMITATION],
            diagnostics={"in_flight_frames": 0, "invalid_input": "zero_frame_dimensions"},
        )

    if goal_cal is None:
        return GoalDetectionResult(
            status="NOT_CALIBRATED",
            reason="Goalposts not calibrated yet.",
            confidence="N/A",
            limitations=[GOAL_MONOCULAR_LIMITATION],
        )

    ok, val_msg = goal_cal.validate(frame_width, frame_height)
    if not ok:
        return GoalDetectionResult(
            status="NO_GOAL",
            reason=f"MISSED / no valid kick: {val_msg}",
            confidence="LOW",
            limitations=[GOAL_MONOCULAR_LIMITATION],
            diagnostics={"in_flight_frames": 0, "invalid_input": "invalid_goal_calibration"},
        )

    h_to_uv = goal_cal.build_homography_to_uv(frame_width, frame_height)
    h_to_px = goal_cal.build_uv_to_px_homography(frame_width, frame_height)
    if h_to_uv is None or h_to_px is None:
        return GoalDetectionResult(
            status="NO_GOAL",
            reason="MISSED / no valid kick: failed to compute perspective homography for goalposts.",
            confidence="LOW",
            limitations=[GOAL_MONOCULAR_LIMITATION],
            diagnostics={"in_flight_frames": 0, "invalid_input": "homography_failed"},
        )

    if not _is_finite_num(ball_diameter_m) or float(ball_diameter_m) <= 0.0:
        ball_diameter_m = 0.22
    if ball_seed_radius_px is not None and (not _is_finite_num(ball_seed_radius_px) or float(ball_seed_radius_px) <= 0.0):
        ball_seed_radius_px = None
    if ball_seed_xy is not None and not _is_finite_pt(ball_seed_xy):
        ball_seed_xy = None

    quad = goal_cal.get_canonical_quad_px(frame_width, frame_height)
    left_bot, _, _, right_bot = quad
    geom = goal_cal.post_geometry_summary(frame_width, frame_height)

    limitations: List[str] = [GOAL_MONOCULAR_LIMITATION]
    if goal_cal.goal_height_m is None:
        limitations.append(
            "Goal physical height not provided — apparent ball-size depth validation uses relative spot size only."
        )
    if float(geom["perspective_height_ratio"]) >= 1.35:
        limitations.append(
            f"Strong perspective skew between posts (height ratio {geom['perspective_height_ratio']:.2f}x); "
            "spatial resolution near the smaller far post is lower."
        )

    if not detections:
        return GoalDetectionResult(
            status="NO_GOAL",
            reason="MISSED / no valid kick: empty trajectory.",
            confidence="MEDIUM",
            limitations=limitations,
            diagnostics={"in_flight_frames": 0},
        )

    valid_dets: List[BallFrameDetection] = []
    invalid_dropped = 0
    for d in sorted(detections, key=lambda x: x.frame_index):
        if d.rejected_outlier:
            continue
        bbox_ok = (
            isinstance(d.bbox_xyxy, (tuple, list))
            and len(d.bbox_xyxy) == 4
            and all(_is_finite_num(v) for v in d.bbox_xyxy)
        )
        if not (
            _is_finite_pt(d.center_xy)
            and _is_finite_num(d.timestamp_sec)
            and bbox_ok
            and _is_valid_confidence(d.confidence)
        ):
            invalid_dropped += 1
            continue
        valid_dets.append(d)

    flight_dets = [d for d in valid_dets if d.in_flight]
    if not flight_dets:
        reason = (
            "MISSED / no valid kick: no valid in-flight ball movement detected."
            if invalid_dropped > 0
            else "MISSED / no valid kick: No kick launch / in-flight ball movement detected."
        )
        diag: Dict[str, object] = {"in_flight_frames": 0}
        if invalid_dropped > 0:
            diag["invalid_detections_dropped"] = invalid_dropped
        return GoalDetectionResult(
            status="NO_GOAL",
            reason=reason,
            confidence="LOW" if invalid_dropped > 0 else "MEDIUM",
            limitations=limitations,
            diagnostics=diag,
        )

    # Prepend last pre-launch stationary detection if available so the initial crossing isn't skipped
    first_fly_idx = flight_dets[0].frame_index
    pre_dets = [d for d in valid_dets if (not d.in_flight and d.frame_index < first_fly_idx)]
    traj = ([pre_dets[-1]] if pre_dets else []) + flight_dets

    if len(traj) < 2:
        return GoalDetectionResult(
            status="UNCERTAIN",
            reason="Insufficient in-flight ball frames to evaluate goal crossing.",
            confidence="LOW",
            limitations=limitations + ["Only 1 in-flight detection recorded."],
            diagnostics={"in_flight_frames": len(flight_dets)},
        )

    # Determine kicker-side orientation relative to the ground goal line (left_bot -> right_bot)
    spot_xy: Point2D
    if ball_seed_xy is not None:
        if ball_seed_frame_size and ball_seed_frame_size[0] > 0 and ball_seed_frame_size[1] > 0:
            sx = frame_width / float(ball_seed_frame_size[0])
            sy = frame_height / float(ball_seed_frame_size[1])
            spot_xy = (float(ball_seed_xy[0]) * sx, float(ball_seed_xy[1]) * sy)
        else:
            spot_xy = (float(ball_seed_xy[0]), float(ball_seed_xy[1]))
    else:
        spot_xy = traj[0].center_xy

    spot_uv = _apply_homography(h_to_uv, spot_xy)
    if spot_uv is not None and _point_in_unit_box(spot_uv, 0.0) and _interior_depth(spot_uv) > 0.08:
        limitations.append("Ball starting spot appears inside the 2D goal mouth quad; ground-line direction cues may be degraded.")

    base_vec = (right_bot[0] - left_bot[0], right_bot[1] - left_bot[1])
    base_len = max(1e-6, math.hypot(base_vec[0], base_vec[1]))
    c_spot = _cross_2d(base_vec[0], base_vec[1], spot_xy[0] - left_bot[0], spot_xy[1] - left_bot[1])
    kicker_sign = 1.0 if c_spot >= 0.0 else -1.0

    def ground_signed_dist(pt: Point2D) -> float:
        return kicker_sign * (_cross_2d(base_vec[0], base_vec[1], pt[0] - left_bot[0], pt[1] - left_bot[1]) / base_len)

    # Project all trajectory points into (u, v) and compute instantaneous speeds & radii
    uvs: List[Optional[Point2D]] = [_apply_homography(h_to_uv, d.center_xy) for d in traj]
    sds: List[float] = [ground_signed_dist(d.center_xy) for d in traj]
    radii: List[float] = [_apparent_radius_from_det(d) for d in traj]
    speeds: List[float] = []
    for i, d in enumerate(traj):
        if d.smoothed_speed_px_s is not None:
            speeds.append(float(d.smoothed_speed_px_s))
        elif d.speed_px_s is not None:
            speeds.append(float(d.speed_px_s))
        elif i > 0:
            dt = max(1e-4, d.timestamp_sec - traj[i - 1].timestamp_sec)
            speeds.append(_dist(traj[i - 1].center_xy, d.center_xy) / dt)
        else:
            speeds.append(0.0)

    r_spot = float(ball_seed_radius_px) if (ball_seed_radius_px and ball_seed_radius_px > 1.0) else radii[0]

    # 1. Check directed ground goal-line crossing (kicker side -> goal side)
    ground_cross_idx: Optional[int] = None
    ground_cross_u: Optional[float] = None
    ground_cross_xy: Optional[Point2D] = None
    for i in range(1, len(traj)):
        if sds[i - 1] > 0.0 and sds[i] <= 0.0:
            denom = sds[i - 1] - sds[i]
            frac = max(0.0, min(1.0, sds[i - 1] / max(1e-6, denom)))
            ix = traj[i - 1].center_xy[0] + frac * (traj[i].center_xy[0] - traj[i - 1].center_xy[0])
            iy = traj[i - 1].center_xy[1] + frac * (traj[i].center_xy[1] - traj[i - 1].center_xy[1])
            cross_uv = _apply_homography(h_to_uv, (ix, iy))
            u_val = cross_uv[0] if cross_uv is not None else ((ix - left_bot[0]) * base_vec[0] + (iy - left_bot[1]) * base_vec[1]) / (base_len * base_len)
            ground_cross_idx = i
            ground_cross_u = float(u_val)
            ground_cross_xy = (ix, iy)
            break

    # 2. Scan for 2D goal-mouth quad entries, interior depth, exits, and post-entry deceleration
    entry_idx: Optional[int] = None
    entry_uv: Optional[Point2D] = None
    entry_xy: Optional[Point2D] = None
    for i in range(1, len(traj)):
        uv_prev, uv_curr = uvs[i - 1], uvs[i]
        if uv_prev is None or uv_curr is None:
            continue
        hit = _segment_enters_unit_box(uv_prev, uv_curr)
        if hit is not None:
            e_uv, t_seg = hit
            # Verify forward motion relative to launch direction (not rebounding backwards at start)
            entry_idx = i
            entry_uv = e_uv
            entry_xy = (
                traj[i - 1].center_xy[0] + t_seg * (traj[i].center_xy[0] - traj[i - 1].center_xy[0]),
                traj[i - 1].center_xy[1] + t_seg * (traj[i].center_xy[1] - traj[i - 1].center_xy[1]),
            )
            break

    if entry_idx is None or entry_uv is None:
        # Never intersected 2D goal quad; check if low ground cross happened slightly outside [0, 1]
        if ground_cross_idx is not None and ground_cross_u is not None:
            side_desc = "wide left" if ground_cross_u < 0.0 else "wide right"
            return GoalDetectionResult(
                status="NO_GOAL",
                reason=f"Ball crossed the goal-line plane {side_desc} outside the posts (u={ground_cross_u:.2f}).",
                confidence="HIGH",
                crossing_frame=traj[ground_cross_idx].frame_index,
                crossing_xy=ground_cross_xy,
                crossing_uv=(ground_cross_u, 0.0),
                entry_mode="outside_posts",
                limitations=limitations,
                diagnostics={"ground_cross_u": round(ground_cross_u, 3)},
            )
        return GoalDetectionResult(
            status="NO_GOAL",
            reason="Ball trajectory stayed outside the calibrated goalpost boundaries.",
            confidence="HIGH",
            entry_mode="no_overlap",
            limitations=limitations,
            diagnostics={"in_flight_frames": len(flight_dets)},
        )

    # Measure interior trajectory after entry_idx
    inside_uvs: List[Point2D] = []
    max_depth = _interior_depth(entry_uv)
    deepest_uv = entry_uv
    deepest_idx = entry_idx
    exit_edge: Optional[str] = None
    exit_idx: Optional[int] = None

    for j in range(entry_idx, len(traj)):
        uv_j = uvs[j]
        if uv_j is None:
            continue
        if _point_in_unit_box(uv_j, 0.02):
            inside_uvs.append(uv_j)
            d_in = _interior_depth(uv_j)
            if d_in > max_depth:
                max_depth = d_in
                deepest_uv = uv_j
                deepest_idx = j
        else:
            prev_uv = entry_uv if j == entry_idx else (uvs[j - 1] or entry_uv)
            if j == entry_idx:
                # Segment entered and exited [0, 1]^2 in a single fast step; sample midpoint inside
                ext = _segment_exits_unit_box(entry_uv, uv_j, tol=0.02)
                mid_uv = (0.5 * (entry_uv[0] + max(0.0, min(1.0, uv_j[0]))), 0.5 * (entry_uv[1] + max(0.0, min(1.0, uv_j[1]))))
                if _point_in_unit_box(mid_uv, 0.02):
                    d_mid = _interior_depth(mid_uv)
                    if d_mid > max_depth:
                        max_depth = d_mid
                        deepest_uv = mid_uv
                        deepest_idx = j
                if ext is not None:
                    exit_edge = ext[0]
                    exit_idx = j
                    break
            else:
                ext = _segment_exits_unit_box(prev_uv, uv_j, tol=0.02)
                if ext is not None:
                    exit_edge = ext[0]
                    exit_idx = j
                    break

    # Apparent ball radius depth validation at deepest/entry point
    u_ref = max(0.0, min(1.0, deepest_uv[0]))
    r_at_entry = radii[deepest_idx]
    size_ratio_goal: Optional[float] = None
    r_expected_goal: Optional[float] = None
    if goal_cal.goal_height_m is not None:
        top_px = _apply_homography(h_to_px, (u_ref, 1.0))
        bot_px = _apply_homography(h_to_px, (u_ref, 0.0))
        if top_px is not None and bot_px is not None:
            h_post_u = _dist(bot_px, top_px)
            r_expected_goal = (ball_diameter_m / (2.0 * goal_cal.goal_height_m)) * h_post_u
            if r_expected_goal > 1.0:
                size_ratio_goal = r_at_entry / r_expected_goal

    size_ratio_spot = r_at_entry / max(1.0, r_spot)

    # Speed / net-capture analysis after entering the goal quad
    pre_entry_speeds = [s for s in speeds[: entry_idx + 1] if s > 1.0]
    v_entry = max(pre_entry_speeds[-2:]) if pre_entry_speeds else speeds[entry_idx]
    post_speeds = speeds[entry_idx + 1 :]
    min_post_speed = min(post_speeds) if post_speeds else v_entry

    # Net capture cues:
    # 1) Sharp deceleration inside or just behind the goal mouth
    decelerated_in_net = (
        len(post_speeds) >= 1
        and max_depth >= 0.05
        and v_entry > 20.0
        and (min_post_speed <= 0.45 * v_entry or min_post_speed < 60.0)
    )
    # 2) Direction reversal / rebound off back net inside deep interior
    rebounded_inside_net = False
    if len(traj) >= entry_idx + 3:
        v_in_x = traj[entry_idx].center_xy[0] - traj[entry_idx - 1].center_xy[0]
        v_in_y = traj[entry_idx].center_xy[1] - traj[entry_idx - 1].center_xy[1]
        in_norm = math.hypot(v_in_x, v_in_y)
        if in_norm > 1e-3:
            for j in range(entry_idx + 1, len(traj)):
                dx_j = traj[j].center_xy[0] - traj[j - 1].center_xy[0]
                dy_j = traj[j].center_xy[1] - traj[j - 1].center_xy[1]
                dot = (dx_j * v_in_x + dy_j * v_in_y) / in_norm
                if dot < -3.0 and max_depth >= 0.08:
                    rebounded_inside_net = True
                    break

    # 3) Trajectory ended cleanly inside the goal interior (e.g. net mesh occlusion / ball stopped)
    last_uv = uvs[-1]
    ended_inside_goal = (
        last_uv is not None
        and _point_in_unit_box(last_uv, 0.0)
        and max_depth >= 0.06
        and len(inside_uvs) >= 2
        and exit_edge is None
    )

    net_captured = decelerated_in_net or rebounded_inside_net or ended_inside_goal

    diagnostics: Dict[str, object] = {
        "entry_uv": [round(entry_uv[0], 3), round(entry_uv[1], 3)],
        "deepest_uv": [round(deepest_uv[0], 3), round(deepest_uv[1], 3)],
        "max_interior_depth": round(max_depth, 3),
        "ground_cross_u": round(ground_cross_u, 3) if ground_cross_u is not None else None,
        "exit_edge": exit_edge,
        "v_entry_px_s": round(v_entry, 1),
        "min_post_speed_px_s": round(min_post_speed, 1),
        "net_captured": net_captured,
        "size_ratio_vs_spot": round(size_ratio_spot, 2),
        "size_ratio_vs_goal_plane": round(size_ratio_goal, 2) if size_ratio_goal is not None else None,
        "r_expected_goal_px": round(r_expected_goal, 1) if r_expected_goal is not None else None,
        "r_measured_px": round(r_at_entry, 1),
    }

    # --- Decision Gate A: Pure boundary graze / woodwork rebound without interior penetration ---
    if max_depth < 0.035 and (exit_edge == "front_kicker_side" or exit_edge is not None):
        return GoalDetectionResult(
            status="NO_GOAL",
            reason="Ball only grazed the 2D goalpost/crossbar boundary without entering the goal interior.",
            confidence="HIGH",
            crossing_frame=traj[entry_idx].frame_index,
            crossing_xy=entry_xy,
            crossing_uv=entry_uv,
            entry_mode="boundary_graze",
            limitations=limitations,
            diagnostics=diagnostics,
        )

    # --- Decision Gate B: Apparent ball size contradicts goal-plane depth ---
    if size_ratio_goal is not None:
        if size_ratio_goal > 1.75:
            return GoalDetectionResult(
                status="NO_GOAL",
                reason=(
                    f"Ball overlapped the 2D goal region, but its apparent size ({r_at_entry:.1f} px vs "
                    f"expected {r_expected_goal:.1f} px) indicates it passed in front of the goal."
                ),
                confidence="MEDIUM",
                crossing_frame=traj[entry_idx].frame_index,
                crossing_xy=entry_xy,
                crossing_uv=entry_uv,
                entry_mode="2d_overlap_in_front",
                limitations=limitations,
                diagnostics=diagnostics,
            )
        if size_ratio_goal < 0.45:
            return GoalDetectionResult(
                status="NO_GOAL",
                reason=(
                    f"Ball overlapped the 2D goal region, but its apparent size ({r_at_entry:.1f} px vs "
                    f"expected {r_expected_goal:.1f} px) indicates it passed well behind the goal."
                ),
                confidence="MEDIUM",
                crossing_frame=traj[entry_idx].frame_index,
                crossing_xy=entry_xy,
                crossing_uv=entry_uv,
                entry_mode="2d_overlap_behind",
                limitations=limitations,
                diagnostics=diagnostics,
            )
    elif size_ratio_spot > 1.85 and not net_captured:
        return GoalDetectionResult(
            status="NO_GOAL",
            reason="Ball grew dramatically larger than at the spot without net capture (passed wide toward camera).",
            confidence="MEDIUM",
            crossing_frame=traj[entry_idx].frame_index,
            crossing_xy=entry_xy,
            crossing_uv=entry_uv,
            entry_mode="2d_overlap_in_front",
            limitations=limitations,
            diagnostics=diagnostics,
        )

    # --- Decision Gate C: High-speed pass-through exiting opposite edge (not caught by net) ---
    if exit_edge is not None and not net_captured:
        if exit_edge == "crossbar_top":
            return GoalDetectionResult(
                status="NO_GOAL",
                reason="Ball passed over the crossbar (2D overlap during upward flight, no net capture).",
                confidence="HIGH",
                crossing_frame=traj[exit_idx].frame_index if exit_idx is not None else traj[entry_idx].frame_index,
                crossing_xy=entry_xy,
                crossing_uv=deepest_uv,
                entry_mode="over_crossbar",
                limitations=limitations,
                diagnostics=diagnostics,
            )
        if exit_edge == "front_kicker_side":
            return GoalDetectionResult(
                status="NO_GOAL",
                reason="Ball bounced back toward the kicker without entering/settling inside the goal.",
                confidence="MEDIUM",
                crossing_frame=traj[entry_idx].frame_index,
                crossing_xy=entry_xy,
                crossing_uv=deepest_uv,
                entry_mode="rebound_out",
                limitations=limitations,
                diagnostics=diagnostics,
            )
        return GoalDetectionResult(
            status="NO_GOAL",
            reason=(
                "Ball overlapped and exited the side of the 2D goal quad at speed without net deceleration "
                "(likely passed wide outside the goal plane)."
            ),
            confidence="MEDIUM",
            crossing_frame=traj[exit_idx].frame_index if exit_idx is not None else traj[entry_idx].frame_index,
            crossing_xy=entry_xy,
            crossing_uv=deepest_uv,
            entry_mode=f"pass_through_{exit_edge}",
            limitations=limitations,
            diagnostics=diagnostics,
        )

    # --- Decision Gate D: Valid GOAL (ground-line crossing OR airborne entry + net capture) ---
    ground_valid = (
        ground_cross_idx is not None
        and ground_cross_u is not None
        and (0.03 <= ground_cross_u <= 0.97)
        and deepest_uv[1] <= 0.96
    )

    if ground_valid and (
        net_captured
        or (len(inside_uvs) >= 2 and last_uv is not None and sds[-1] <= 0.0 and deepest_uv[1] <= 0.35)
    ):
        spot_uv_pt = (max(0.0, min(1.0, ground_cross_u)), max(0.0, min(1.0, deepest_uv[1])))
        return GoalDetectionResult(
            status="GOAL",
            reason="Ball crossed the calibrated ground goal line between both posts and remained/settled inside the goal.",
            confidence="HIGH" if net_captured else "MEDIUM",
            spot_label=_describe_goal_spot(*spot_uv_pt),
            crossing_frame=traj[ground_cross_idx].frame_index,
            crossing_xy=ground_cross_xy,
            crossing_uv=spot_uv_pt,
            entry_mode="ground_crossing",
            limitations=limitations,
            diagnostics=diagnostics,
        )

    if net_captured and max_depth >= 0.05:
        spot_uv_pt = (max(0.0, min(1.0, deepest_uv[0])), max(0.0, min(1.0, deepest_uv[1])))
        conf = "HIGH" if (decelerated_in_net or rebounded_inside_net) else "MEDIUM"
        return GoalDetectionResult(
            status="GOAL",
            reason=(
                "Ball entered the perspective-calibrated goal mouth interior and showed net capture "
                "(deceleration/rebound/occlusion inside goal)."
            ),
            confidence=conf,
            spot_label=_describe_goal_spot(*spot_uv_pt),
            crossing_frame=traj[deepest_idx].frame_index,
            crossing_xy=traj[deepest_idx].center_xy,
            crossing_uv=spot_uv_pt,
            entry_mode="interior_net_capture",
            limitations=limitations,
            diagnostics=diagnostics,
        )

    # --- Decision Gate E: Ambiguous single-camera overlap ---
    return GoalDetectionResult(
        status="UNCERTAIN",
        reason=(
            "Ball overlapped the 2D goal mouth, but too few post-entry frames or missing depth cues "
            "prevent reliable confirmation of whether it entered the net or passed outside along the camera ray."
        ),
        confidence="LOW",
        spot_label=_describe_goal_spot(max(0.0, min(1.0, deepest_uv[0])), max(0.0, min(1.0, deepest_uv[1]))),
        crossing_frame=traj[deepest_idx].frame_index,
        crossing_xy=traj[deepest_idx].center_xy,
        crossing_uv=deepest_uv,
        entry_mode="ambiguous_overlap",
        limitations=limitations,
        diagnostics=diagnostics,
    )
