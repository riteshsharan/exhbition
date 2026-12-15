"""Stage 5: Known-length pixel-to-metre physical speed calibration.

Supports two physical scale sources (operator calibration always takes priority):
1. Operator calibration: operator clicks two pixel coordinates of a known physical
   reference length in metres.
2. Ball-size fallback: uses the clicked ball's pixel diameter and a configurable
   real diameter (default 0.22 m for a size 5 football). Clearly labelled as
   "approximate, ball-size scale, assumes ball moves near the camera plane".

Formula:
    pixel_to_metre = known_length_m / reference_length_px
    speed_m_s = speed_px_s * pixel_to_metre
    speed_km_h = speed_m_s * 3.6
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import math


PERSPECTIVE_LIMITATION_NOTE = (
    "Calibration limitation: A single pixel-to-metre ratio assumes the football "
    "travels close to the same depth plane as the reference object. Significant "
    "perspective change along the kick trajectory will reduce physical speed accuracy."
)

BALL_SIZE_FALLBACK_LABEL = (
    "approximate, ball-size scale, assumes ball moves near the camera plane"
)


@dataclass
class CalibrationData:
    point_a: Tuple[float, float]
    point_b: Tuple[float, float]
    known_length_m: float
    reference_label: str = "User reference object"
    source_kind: str = "operator"  # "operator" or "ball_size_fallback"

    @property
    def reference_length_px(self) -> float:
        dx = self.point_b[0] - self.point_a[0]
        dy = self.point_b[1] - self.point_a[1]
        return float(math.hypot(dx, dy))

    @property
    def is_valid(self) -> bool:
        return self.known_length_m > 0.0 and self.reference_length_px > 1.0

    @property
    def is_fallback(self) -> bool:
        return self.source_kind == "ball_size_fallback"

    @property
    def scale_description(self) -> str:
        if self.is_fallback:
            return BALL_SIZE_FALLBACK_LABEL
        return f"operator calibration ({self.reference_label})"

    @property
    def pixel_to_metre_ratio(self) -> Optional[float]:
        if not self.is_valid:
            return None
        return self.known_length_m / self.reference_length_px

    def px_per_sec_to_m_per_sec(self, speed_px_s: Optional[float]) -> Optional[float]:
        if speed_px_s is None or not self.is_valid:
            return None
        ratio = self.pixel_to_metre_ratio
        if ratio is None:
            return None
        return float(speed_px_s * ratio)

    def px_per_sec_to_km_per_h(self, speed_px_s: Optional[float]) -> Optional[float]:
        m_s = self.px_per_sec_to_m_per_sec(speed_px_s)
        if m_s is None:
            return None
        return float(m_s * 3.6)

    def shifted_by(self, dx_px: float, dy_px: float) -> "CalibrationData":
        """Return a copy with reference endpoints shifted by (dx_px, dy_px)."""
        return CalibrationData(
            point_a=(self.point_a[0] + dx_px, self.point_a[1] + dy_px),
            point_b=(self.point_b[0] + dx_px, self.point_b[1] + dy_px),
            known_length_m=self.known_length_m,
            reference_label=self.reference_label,
            source_kind=self.source_kind,
        )

    def to_summary_dict(self) -> dict:
        return {
            "is_valid": self.is_valid,
            "source_kind": self.source_kind,
            "scale_description": self.scale_description,
            "reference_label": self.reference_label,
            "known_length_m": round(self.known_length_m, 4),
            "reference_length_px": round(self.reference_length_px, 2),
            "pixel_to_metre_ratio": (
                round(self.pixel_to_metre_ratio, 6)
                if self.pixel_to_metre_ratio is not None
                else None
            ),
            "limitation_note": (
                BALL_SIZE_FALLBACK_LABEL if self.is_fallback else PERSPECTIVE_LIMITATION_NOTE
            ),
        }


def build_calibration_from_points(
    point_a: Tuple[float, float],
    point_b: Tuple[float, float],
    known_length_m: float,
    reference_label: str = "User reference object",
) -> Optional[CalibrationData]:
    """Validate operator inputs and construct CalibrationData, or None if invalid."""
    if known_length_m is None or known_length_m <= 0:
        return None
    cal = CalibrationData(
        point_a=(float(point_a[0]), float(point_a[1])),
        point_b=(float(point_b[0]), float(point_b[1])),
        known_length_m=float(known_length_m),
        reference_label=reference_label.strip() or "User reference object",
        source_kind="operator",
    )
    return cal if cal.is_valid else None


def build_ball_size_calibration(
    ball_radius_px: float,
    ball_diameter_m: float = 0.22,
) -> Optional[CalibrationData]:
    """Build fallback pixel-to-metre scale from the clicked ball's pixel diameter."""
    if ball_radius_px is None or ball_radius_px < 3.0:
        return None
    if ball_diameter_m is None or ball_diameter_m <= 0.0:
        return None
    diameter_px = 2.0 * float(ball_radius_px)
    cal = CalibrationData(
        point_a=(0.0, 0.0),
        point_b=(diameter_px, 0.0),
        known_length_m=float(ball_diameter_m),
        reference_label=f"Ball diameter ({ball_diameter_m:.2f} m, {diameter_px:.1f} px)",
        source_kind="ball_size_fallback",
    )
    return cal if cal.is_valid else None


def resolve_effective_calibration(
    operator_calibration: Optional[CalibrationData],
    ball_radius_px: Optional[float] = None,
    ball_diameter_m: float = 0.22,
) -> Optional[CalibrationData]:
    """Return valid operator calibration if present, otherwise ball-size fallback."""
    if operator_calibration is not None and operator_calibration.is_valid:
        return operator_calibration
    if ball_radius_px is not None:
        return build_ball_size_calibration(ball_radius_px, ball_diameter_m)
    return None
