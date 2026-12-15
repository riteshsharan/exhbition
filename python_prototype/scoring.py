"""Stage 6 & Part 9: Provisional Prototype Performance Index scoring.

Preserves the confirmed baseline architecture:
    overall = int((form_score + technique_score + power_score) / 3)

Important methodological disclosures:
1. All target angles and reference speed ceilings are PROVISIONAL prototype
   assumptions — they are NOT scientifically validated coaching standards.
2. Left/right leg identity is never used in scoring; all leg metrics refer to
   the impact leg (nearest ankle to ball at launch) and the plant leg.
3. Impact foot angle (shank-angle proxy) has provisional scoring hooks in
   config.py (`score_impact_foot_angle = False` by default — display only).
4. Ball speed and impact-leg ankle speed are converted using the same metric
   scale (operator calibration, or ball-size fallback) before normalising into
   0-100 sub-indices. Raw uncalibrated px/s is NEVER scored for Power.
5. If tracking confidence is LOW (fewer than 5 in-flight ball frames), scores
   are flagged `low_confidence=True` so the UI displays "low confidence".
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import TYPE_CHECKING, List, Optional

from ball_detector import BallAnalysisSummary
from calibration import CalibrationData
from config import AnalyserConfig
from pose_analyser import PoseAnalysisSummary

if TYPE_CHECKING:
    from goal_detector import GoalDetectionResult


PROVISIONAL_DISCLAIMER = (
    "Prototype Performance Index: Calculated from 2D single-camera keypoints and "
    "provisional heuristic targets. Thresholds are for school exhibition "
    "demonstration only and are not scientifically validated coaching standards."
)


@dataclass
class PerformanceScorecard:
    form_score: Optional[int]
    technique_score: Optional[int]
    power_score: Optional[int]
    overall_score: Optional[int]
    ball_power_subindex: Optional[float]
    foot_power_subindex: Optional[float]
    power_used_calibrated_kmh: bool
    scale_source: str = "none"  # "operator", "ball_size_fallback", or "none"
    tracking_confidence: str = "HIGH"  # "HIGH" or "LOW"
    low_confidence: bool = False
    impact_foot_angle_scored: bool = False
    score_mode: str = "full"  # "full" or "ball_only"
    ball_only_score: Optional[int] = None
    notes: List[str] = field(default_factory=list)
    disclaimer: str = PROVISIONAL_DISCLAIMER
    raw_overall_score: Optional[int] = None
    miss_penalty_applied: bool = False
    kick_again: bool = False
    kick_again_reason: Optional[str] = None


def _clamp_score(value: float) -> int:
    return int(round(max(0.0, min(100.0, value))))


def _proximity_score(measured: float, target: float, tolerance: float) -> float:
    """Linear decay from 100 at target down to 0 at |measured - target| >= tolerance."""
    if tolerance <= 0:
        return 0.0
    error = abs(measured - target)
    return max(0.0, 100.0 * (1.0 - error / tolerance))


def compute_performance_scorecard(
    pose_summary: PoseAnalysisSummary,
    ball_summary: BallAnalysisSummary,
    config: AnalyserConfig,
    calibration: Optional[CalibrationData] = None,
) -> PerformanceScorecard:
    """Calculate Form, Technique, Power, and Overall Prototype Performance Index."""
    notes: List[str] = []

    tracking_conf = ball_summary.tracking_confidence
    low_confidence = tracking_conf == "LOW" or pose_summary.detected_frames == 0
    if tracking_conf == "LOW":
        notes.append(
            f"Tracking confidence is LOW (only {ball_summary.in_flight_frames} in-flight ball frames; "
            "need at least 5). Scores are shown as low confidence."
        )

    # ------------------------------------------------------------------
    # 1. FORM SCORE: Torso posture & plant-leg balance (kick sub-window)
    # ------------------------------------------------------------------
    form_components: List[float] = []
    if pose_summary.mean_torso_inclination_deg is not None:
        form_components.append(
            _proximity_score(
                pose_summary.mean_torso_inclination_deg,
                config.provisional_ideal_torso_deg,
                config.provisional_torso_tolerance_deg,
            )
        )
    else:
        notes.append("Form: Torso inclination unavailable (shoulders/hips below confidence threshold).")

    if pose_summary.plant_knee_mean_deg is not None:
        form_components.append(
            _proximity_score(
                pose_summary.plant_knee_mean_deg,
                config.provisional_ideal_plant_knee_deg,
                config.provisional_plant_knee_tolerance_deg,
            )
        )
    else:
        notes.append("Form: Plant-leg knee angle unavailable.")

    form_score = _clamp_score(sum(form_components) / len(form_components)) if form_components else None

    # ------------------------------------------------------------------
    # 2. TECHNIQUE SCORE: Impact-leg knee flexion, ROM, optional impact foot angle hook
    # ------------------------------------------------------------------
    technique_components: List[float] = []
    impact_angle_scored = False

    if pose_summary.impact_knee_min_deg is not None:
        technique_components.append(
            _proximity_score(
                pose_summary.impact_knee_min_deg,
                config.provisional_ideal_impact_knee_min_deg,
                config.provisional_knee_tolerance_deg,
            )
        )
        if pose_summary.impact_knee_max_deg is not None:
            rom_deg = max(0.0, pose_summary.impact_knee_max_deg - pose_summary.impact_knee_min_deg)
            technique_components.append(min(100.0, (rom_deg / 70.0) * 100.0))
    else:
        notes.append("Technique: Impact-leg knee landmarks unavailable.")

    if config.score_impact_foot_angle and pose_summary.impact_foot_angle_deg is not None:
        technique_components.append(
            _proximity_score(
                pose_summary.impact_foot_angle_deg,
                config.provisional_ideal_impact_foot_angle_deg,
                config.provisional_impact_foot_angle_tolerance_deg,
            )
        )
        impact_angle_scored = True

    technique_score = (
        _clamp_score(sum(technique_components) / len(technique_components))
        if technique_components
        else None
    )

    # ------------------------------------------------------------------
    # 3. POWER SCORE: Metric scale only (never score Power from raw px/s)
    # ------------------------------------------------------------------
    ball_sub: Optional[float] = None
    foot_sub: Optional[float] = None
    has_metric_scale = calibration is not None and calibration.is_valid
    scale_source = calibration.source_kind if has_metric_scale else "none"

    if not has_metric_scale:
        notes.append("Power: Omitted because no metric scale (operator or ball-size) is available.")
    else:
        if calibration.is_fallback:
            notes.append(f"Power: Using {calibration.scale_description}.")

        if ball_summary.peak_speed_px_s is not None:
            ball_kmh = calibration.px_per_sec_to_km_per_h(ball_summary.peak_speed_px_s)
            if ball_kmh is not None:
                ball_sub = min(100.0, (ball_kmh / config.provisional_ball_speed_ref_kmh) * 100.0)
        else:
            notes.append("Power: No reliable football speed detected.")

        if pose_summary.impact_foot_peak_speed_px_s is not None:
            foot_kmh = calibration.px_per_sec_to_km_per_h(pose_summary.impact_foot_peak_speed_px_s)
            if foot_kmh is not None:
                foot_sub = min(100.0, (foot_kmh / config.provisional_foot_speed_ref_kmh) * 100.0)
        else:
            notes.append("Power: Impact-leg ankle speed unavailable.")

    if ball_sub is not None and foot_sub is not None:
        power_score: Optional[int] = _clamp_score(0.65 * ball_sub + 0.35 * foot_sub)
    elif ball_sub is not None:
        power_score = _clamp_score(ball_sub)
    elif foot_sub is not None:
        power_score = _clamp_score(foot_sub)
    else:
        power_score = None

    # ------------------------------------------------------------------
    # 4. COMBINED OVERALL SCORE (preserves exact baseline formula)
    # ------------------------------------------------------------------
    score_mode = "full"
    ball_only_score: Optional[int] = None
    if form_score is not None and technique_score is not None and power_score is not None:
        overall_score: Optional[int] = int((form_score + technique_score + power_score) / 3)
    else:
        overall_score = None
        if (
            tracking_conf == "HIGH"
            and power_score is not None
            and (pose_summary.detected_frames == 0 or (form_score is None and technique_score is None))
        ):
            score_mode = "ball_only"
            ball_only_score = power_score
            low_confidence = False
            notes.append(
                "BALL-ONLY SCORE: Pose data unavailable or low confidence; "
                "scored from ball speed only (form & technique omitted)."
            )
        else:
            notes.append(
                "Overall score omitted because one or more component scores lacked reliable CV detections."
            )

    return PerformanceScorecard(
        form_score=form_score,
        technique_score=technique_score,
        power_score=power_score,
        overall_score=overall_score,
        raw_overall_score=overall_score,
        ball_power_subindex=round(ball_sub, 1) if ball_sub is not None else None,
        foot_power_subindex=round(foot_sub, 1) if foot_sub is not None else None,
        power_used_calibrated_kmh=has_metric_scale,
        scale_source=scale_source,
        tracking_confidence=tracking_conf,
        low_confidence=low_confidence,
        impact_foot_angle_scored=impact_angle_scored,
        score_mode=score_mode,
        ball_only_score=ball_only_score,
        notes=notes,
    )


def _round_half_up(value: float) -> int:
    """Round non-negative score values using standard half-up rounding (x.5 -> x + 1)."""
    return int(math.floor(value + 0.5 + 1e-9))


def is_result_unconfirmed(goal_result: Optional[GoalDetectionResult]) -> bool:
    """Return True when the camera could not confirm whether the kick scored or missed."""
    if goal_result is None:
        return False

    if goal_result.status == "UNCERTAIN":
        return True

    if goal_result.status == "NO_GOAL":
        if goal_result.confidence == "LOW":
            return True
        diagnostics = goal_result.diagnostics or {}
        if diagnostics.get("in_flight_frames") == 0:
            return True

    return False


def apply_miss_penalty(
    scorecard: PerformanceScorecard,
    goal_result: Optional[GoalDetectionResult],
    config: AnalyserConfig,
) -> PerformanceScorecard:
    """Adjust Overall score based on goal outcome without altering component scores.

    1. If `is_result_unconfirmed(goal_result)` is True, the attempt is flagged
       `kick_again=True` and `overall_score` is set to None (preserving
       `raw_overall_score`, Form, Technique, and Power).
    2. Otherwise, if `goal_result` reports a confirmed miss (`status == "NO_GOAL"`
       at HIGH or MEDIUM confidence), `overall_score` is reduced by the configured
       factor (rounded half-up) and capped, leaving Form, Technique, and Power
       untouched.
    3. `GOAL`, `NOT_CALIBRATED`, and `None` leave the scorecard unchanged.
    """
    if goal_result is None:
        return scorecard

    raw_overall = (
        scorecard.raw_overall_score
        if scorecard.raw_overall_score is not None
        else scorecard.overall_score
    )

    if is_result_unconfirmed(goal_result):
        diagnostics = goal_result.diagnostics or {}
        if goal_result.status == "NO_GOAL" and diagnostics.get("in_flight_frames") == 0:
            reason = (
                "Result could not be confirmed (no in-flight ball movement detected). "
                "Please kick again."
            )
        else:
            reason = "Result could not be confirmed (ball path unclear). Please kick again."

        updated_notes = list(scorecard.notes)
        updated_notes.append(reason)
        return replace(
            scorecard,
            overall_score=None,
            raw_overall_score=raw_overall,
            miss_penalty_applied=False,
            kick_again=True,
            kick_again_reason=reason,
            notes=updated_notes,
        )

    if scorecard.overall_score is None:
        return scorecard

    if goal_result.status != "NO_GOAL":
        return scorecard

    confidence = goal_result.confidence
    if confidence == "HIGH":
        factor = config.miss_penalty_factor_high
        cap = config.miss_score_cap_high
    elif confidence == "MEDIUM":
        factor = config.miss_penalty_factor_medium
        cap = config.miss_score_cap_medium
    else:
        return scorecard

    scaled = _round_half_up(raw_overall * factor)
    penalised = max(0, min(raw_overall, min(int(cap), scaled)))

    updated_notes = list(scorecard.notes)
    updated_notes.append(f"Missed goal: Overall reduced ({raw_overall} -> {penalised}).")

    return replace(
        scorecard,
        overall_score=penalised,
        raw_overall_score=raw_overall,
        miss_penalty_applied=True,
        kick_again=False,
        kick_again_reason=None,
        notes=updated_notes,
    )
