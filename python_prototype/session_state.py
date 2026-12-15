"""Session-level vs individual-level calibration state management.

Session-level parameters (fixed throughout a session):
- Reference object (clicked endpoints + label)
- Known reference object length (metres)
- Post 1 length (metres, plus Post 1 frame points)
- Post 2 length (metres, plus Post 2 frame points)

Individual-level parameters (recalibrated for every new person):
- Person (clicked point identifying the kicker)
- Ball centre (clicked BallSeed)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import math

from calibration import CalibrationData, build_calibration_from_points
from config import AnalyserConfig
from goal_detector import GoalCalibrationData, build_goal_calibration_from_points


@dataclass
class PersonSeed:
    """Operator-clicked point identifying the person (kicker) for an attempt."""

    point_xy: Tuple[float, float]
    frame_size: Tuple[int, int]  # (width, height)

    def scaled_xy(self, target_width: int, target_height: int) -> Tuple[float, float]:
        sx = target_width / float(self.frame_size[0]) if self.frame_size[0] else 1.0
        sy = target_height / float(self.frame_size[1]) if self.frame_size[1] else 1.0
        return (self.point_xy[0] * sx, self.point_xy[1] * sy)


@dataclass
class SessionCalibrationState:
    active: bool = False
    reference_label: str = ""
    cal_points: List[Tuple[float, float]] = field(default_factory=list)
    known_length_m: Optional[float] = None
    calibration: Optional[CalibrationData] = None
    post1_length_m: Optional[float] = None
    post2_length_m: Optional[float] = None
    goal_posts: Dict[str, List[Tuple[float, float]]] = field(
        default_factory=lambda: {"post1": [], "post2": []}
    )
    goal_calibration: Optional[GoalCalibrationData] = None


@dataclass
class IndividualCalibrationState:
    person_seed: Optional[PersonSeed] = None
    ball_seed: Optional[object] = None


def validate_and_build_session_calibration(
    reference_label: str,
    cal_points: List[Tuple[float, float]],
    known_length_m: Optional[float],
    post1_length_m: Optional[float],
    post2_length_m: Optional[float],
    goal_posts: Optional[Dict[str, List[Tuple[float, float]]]],
    frame_width: int,
    frame_height: int,
) -> Tuple[bool, str, Optional[CalibrationData], Optional[GoalCalibrationData]]:
    """Validate and build fixed session-level calibration parameters."""
    label = (reference_label or "").strip()
    if not label:
        return (
            False,
            "Enter a Reference Object label before starting a session.",
            None,
            None,
        )

    if len(cal_points) != 2:
        return (
            False,
            "Click two endpoints of the Reference Object on the gridded camera frame before starting a session.",
            None,
            None,
        )

    if known_length_m is None or float(known_length_m) <= 0.0:
        return (
            False,
            "Enter a positive Known Reference Object Length (> 0 m).",
            None,
            None,
        )

    cal = build_calibration_from_points(
        cal_points[0],
        cal_points[1],
        float(known_length_m),
        label,
    )
    if cal is None:
        return (
            False,
            "Reference Object endpoints must be two distinct points.",
            None,
            None,
        )

    if post1_length_m is None or float(post1_length_m) <= 0.0:
        return (
            False,
            "Enter a positive Post 1 length (> 0 m).",
            None,
            None,
        )

    if post2_length_m is None or float(post2_length_m) <= 0.0:
        return (
            False,
            "Enter a positive Post 2 length (> 0 m).",
            None,
            None,
        )

    posts = goal_posts or {"post1": [], "post2": []}
    p1_pts = posts.get("post1") or []
    p2_pts = posts.get("post2") or []
    if (len(p1_pts) == 1 or len(p2_pts) == 1) or (
        (len(p1_pts) > 0) != (len(p2_pts) > 0)
    ):
        return (
            False,
            "Finish marking both bottom and top points of Post 1 and Post 2 (or clear incomplete post points).",
            None,
            None,
        )

    goal_cal: Optional[GoalCalibrationData] = None
    if len(p1_pts) == 2 and len(p2_pts) == 2:
        w = float(frame_width)
        h = float(frame_height)
        goal_cal, msg = build_goal_calibration_from_points(
            (p1_pts[0][0] * w, p1_pts[0][1] * h),
            (p1_pts[1][0] * w, p1_pts[1][1] * h),
            (p2_pts[0][0] * w, p2_pts[0][1] * h),
            (p2_pts[1][0] * w, p2_pts[1][1] * h),
            frame_width,
            frame_height,
            post1_length_m=float(post1_length_m),
            post2_length_m=float(post2_length_m),
        )
        if goal_cal is None:
            return False, f"Invalid goalpost calibration: {msg}", None, None

    return True, "Session started. Reference object, known length, Post 1 length, and Post 2 length are locked.", cal, goal_cal


def reset_individual_calibration() -> IndividualCalibrationState:
    """Reset ONLY individual-level parameters (Person and Ball centre) for a new person."""
    return IndividualCalibrationState(person_seed=None, ball_seed=None)


def check_calibration_sanity(
    cal: Optional[CalibrationData],
    goal_cal: Optional[GoalCalibrationData],
    frame_width: int,
    frame_height: int,
    config: Optional[AnalyserConfig] = None,
    ball_radius_px: Optional[float] = None,
) -> List[str]:
    """Return a list of sanity warnings if post geometry or scale looks implausible."""
    cfg = config or AnalyserConfig()
    warnings: List[str] = []

    if goal_cal is not None and goal_cal.is_valid:
        posts = goal_cal.get_posts_px(frame_width, frame_height)
        p1b, p1t = posts["post1_bottom"], posts["post1_top"]
        p2b, p2t = posts["post2_bottom"], posts["post2_top"]
        p1_len = math.hypot(p1t[0] - p1b[0], p1t[1] - p1b[1])
        p2_len = math.hypot(p2t[0] - p2b[0], p2t[1] - p2b[1])
        mid1 = (0.5 * (p1b[0] + p1t[0]), 0.5 * (p1b[1] + p1t[1]))
        mid2 = (0.5 * (p2b[0] + p2t[0]), 0.5 * (p2b[1] + p2t[1]))
        post_dist_px = math.hypot(mid2[0] - mid1[0], mid2[1] - mid1[1])

        if post_dist_px < float(cfg.cal_sanity_min_post_dist_px):
            warnings.append(
                f"Goalposts look very close together ({post_dist_px:.0f} px < {cfg.cal_sanity_min_post_dist_px:.0f} px)."
            )

        max_len = max(p1_len, p2_len, 1.0)
        diff_ratio = abs(p1_len - p2_len) / max_len
        if diff_ratio > float(cfg.cal_sanity_max_post_height_diff_ratio):
            warnings.append(
                f"Post 1 ({p1_len:.0f} px) and Post 2 ({p2_len:.0f} px) heights differ by {diff_ratio * 100:.0f}%."
            )

        if cal is not None and cal.is_valid and cal.pixel_to_metre_ratio is not None:
            post_dist_m = post_dist_px * cal.pixel_to_metre_ratio
            if post_dist_m < 0.4 or post_dist_m > 9.0:
                warnings.append(
                    f"Estimated goalpost separation ({post_dist_m:.2f} m) looks unusual for a booth goal."
                )

    if (
        cal is not None
        and cal.is_valid
        and cal.pixel_to_metre_ratio is not None
        and ball_radius_px is not None
        and ball_radius_px > 2.0
    ):
        ball_ratio = float(cfg.ball_diameter_m) / (2.0 * float(ball_radius_px))
        rel_diff = abs(cal.pixel_to_metre_ratio - ball_ratio) / max(cal.pixel_to_metre_ratio, ball_ratio, 1e-6)
        if rel_diff > float(cfg.cal_sanity_ball_scale_tolerance):
            warnings.append(
                f"Reference scale ({cal.pixel_to_metre_ratio:.5f} m/px) differs from ball-size scale "
                f"({ball_ratio:.5f} m/px) by {rel_diff * 100:.0f}%."
            )

    return warnings


def save_session_calibration(
    path: Path,
    reference_label: str,
    cal_points: List[Tuple[float, float]],
    known_length_m: float,
    post1_length_m: float,
    post2_length_m: float,
    goal_posts: Dict[str, List[Tuple[float, float]]],
    frame_width: int,
    frame_height: int,
) -> Path:
    """Persist session calibration to JSON so restarts do not require re-clicking."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reference_label": reference_label,
        "cal_points": [list(pt) for pt in cal_points],
        "known_length_m": float(known_length_m),
        "post1_length_m": float(post1_length_m),
        "post2_length_m": float(post2_length_m),
        "goal_posts": {
            "post1": [list(pt) for pt in (goal_posts.get("post1") or [])],
            "post2": [list(pt) for pt in (goal_posts.get("post2") or [])],
        },
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def load_session_calibration(path: Path) -> Optional[dict]:
    """Load saved session calibration JSON if it exists and is valid."""
    target = Path(path)
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        if len(data.get("cal_points") or []) != 2:
            return None
        return data
    except Exception:
        return None
