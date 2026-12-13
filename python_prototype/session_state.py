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
from typing import Dict, List, Optional, Tuple

from calibration import CalibrationData, build_calibration_from_points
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
