"""Phase 2: Post-analysis validity gates, fault logging, and 'Let's try again' retakes.

Protects visitors from wrong results caused by technical faults (missing ball,
tracking jumps, camera shift, low FPS/dropped frames, multiple kicks, or
unusable pose+ball). Never triggers a retake for a genuine miss/wide/over shot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
import json

from ball_detector import BallAnalysisSummary
from camera_shift import ShiftCheckResult
from config import AnalyserConfig
from pose_analyser import PoseAnalysisSummary
from scoring import PerformanceScorecard


@dataclass
class ValidityGateResult:
    passed: bool
    propose_retake: bool
    fault_codes: List[str] = field(default_factory=list)
    fault_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    ball_only_fallback: bool = False
    second_kick_detected: bool = False
    headline: str = "Valid attempt"

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "propose_retake": self.propose_retake,
            "fault_codes": list(self.fault_codes),
            "fault_reasons": list(self.fault_reasons),
            "warnings": list(self.warnings),
            "ball_only_fallback": self.ball_only_fallback,
            "second_kick_detected": self.second_kick_detected,
            "headline": self.headline,
        }


def detect_second_kick(
    ball_summary: BallAnalysisSummary,
    config: AnalyserConfig,
) -> bool:
    """Detect if a second distinct kick occurred after the first launch."""
    if ball_summary.launch_frame is None or ball_summary.peak_speed_px_s is None:
        return False
    peak = float(ball_summary.peak_speed_px_s)
    if peak <= 1e-3:
        return False

    cooldown_end = ball_summary.launch_frame + int(config.validity_second_kick_cooldown_frames)
    relaunch_thresh = peak * float(config.validity_second_kick_speed_ratio)
    slow_thresh = peak * 0.20

    saw_slow_after_first = False
    consecutive_fast = 0
    for idx in sorted(ball_summary.detections.keys()):
        if idx <= cooldown_end:
            continue
        det = ball_summary.detections[idx]
        if det.rejected_outlier:
            continue
        spd = det.smoothed_speed_px_s if det.smoothed_speed_px_s is not None else det.speed_px_s
        if spd is None:
            continue
        if not saw_slow_after_first:
            if spd <= slow_thresh or not det.in_flight:
                saw_slow_after_first = True
            continue
        if spd >= relaunch_thresh:
            consecutive_fast += 1
            if consecutive_fast >= 2:
                return True
        else:
            consecutive_fast = 0
    return False


def evaluate_validity_gates(
    ball_summary: BallAnalysisSummary,
    pose_summary: PoseAnalysisSummary,
    scorecard: PerformanceScorecard,
    config: AnalyserConfig,
    video_fps: float,
    measured_fps: Optional[float] = None,
    dropped_frames: int = 0,
    post_kick_shift: Optional[ShiftCheckResult] = None,
) -> ValidityGateResult:
    """Run all technical validity gates after analysis."""
    fault_codes: List[str] = []
    fault_reasons: List[str] = []
    warnings: List[str] = []

    def _add_fault(code: str, reason: str) -> None:
        fault_codes.append(code)
        fault_reasons.append(reason)

    # 1. Ball never found or found too late
    if ball_summary.detected_frames == 0 or ball_summary.launch_frame is None:
        _add_fault("BALL_NOT_FOUND", "Ball was not reliably tracked or launch was not detected.")
    else:
        if ball_summary.in_flight_frames < int(config.validity_min_flight_frames):
            _add_fault(
                "BALL_TOO_FEW_FLIGHT_FRAMES",
                f"Only {ball_summary.in_flight_frames} in-flight ball frames detected "
                f"(need >= {config.validity_min_flight_frames}).",
            )
        remaining = ball_summary.total_processed_frames - 1 - ball_summary.launch_frame
        if remaining < int(config.validity_min_post_launch_frames):
            _add_fault(
                "BALL_FOUND_TOO_LATE",
                f"Kick launch occurred too close to the end of the clip ({remaining} frames remaining).",
            )

    # 2. Tracking jumps
    jump_outliers = sum(1 for d in ball_summary.detections.values() if d.rejected_outlier)
    if jump_outliers > int(config.validity_max_jump_outliers):
        _add_fault(
            "TRACKING_JUMPS",
            f"Too many sudden ball tracking jumps ({jump_outliers} > {config.validity_max_jump_outliers}).",
        )
    if ball_summary.longest_flight_gap > int(config.validity_max_flight_gap_frames):
        _add_fault(
            "TRACKING_GAP",
            f"Ball lost for {ball_summary.longest_flight_gap} consecutive frames during flight.",
        )

    # 3. Camera shifted (Phase 1) or severe global shake
    if post_kick_shift is not None and post_kick_shift.status != "STEADY":
        _add_fault(
            "CAMERA_SHIFTED",
            f"Camera moved during/after kick ({post_kick_shift.status}: {post_kick_shift.message}).",
        )
    if ball_summary.shake_frame_count > int(config.validity_max_shake_frames):
        _add_fault(
            "CAMERA_OR_LIGHTING_SHAKE",
            f"Global shake/lighting shift on {ball_summary.shake_frame_count} frames.",
        )

    # 4. Frame rate too low or many dropped frames
    eff_fps = float(measured_fps) if (measured_fps is not None and measured_fps > 0) else float(video_fps)
    if eff_fps > 0 and eff_fps < float(config.min_recommended_fps):
        _add_fault(
            "LOW_FPS",
            f"Frame rate too low ({eff_fps:.1f} FPS < {config.min_recommended_fps:.0f} FPS).",
        )
    total_expected = max(1, ball_summary.total_processed_frames + max(0, int(dropped_frames)))
    dropped_ratio = float(dropped_frames) / float(total_expected)
    if (
        dropped_frames > int(config.validity_max_dropped_frames)
        or dropped_ratio > float(config.validity_max_dropped_ratio)
    ):
        _add_fault(
            "DROPPED_FRAMES",
            f"Too many dropped frames ({dropped_frames}, {dropped_ratio * 100:.0f}%).",
        )

    # 5. More than one kick detected (only the first counts)
    second_kick = detect_second_kick(ball_summary, config)
    if second_kick:
        _add_fault(
            "MULTIPLE_KICKS",
            "More than one kick detected in the clip (only the first kick counts).",
        )

    # 6. Kicker / pose confidence too low (with ball-only fallback if ball tracking is good)
    ball_only_fallback = False
    if pose_summary.detected_frames < int(config.validity_min_pose_frames):
        if scorecard.score_mode == "ball_only" and scorecard.ball_only_score is not None:
            ball_only_fallback = True
            warnings.append(
                "Pose confidence too low — showing BALL-ONLY score (only the first kick / ball speed)."
            )
        else:
            _add_fault(
                "LOW_POSE_CONFIDENCE",
                f"Kicker pose detected on too few frames ({pose_summary.detected_frames} < {config.validity_min_pose_frames}) "
                "and ball-only fallback was unavailable.",
            )

    passed = len(fault_codes) == 0
    if passed:
        headline = (
            "Valid attempt (BALL-ONLY score)"
            if ball_only_fallback
            else "Valid attempt"
        )
    else:
        headline = "Let's try again — a technical glitch affected this clip."

    return ValidityGateResult(
        passed=passed,
        propose_retake=(not passed),
        fault_codes=fault_codes,
        fault_reasons=fault_reasons,
        warnings=warnings,
        ball_only_fallback=ball_only_fallback,
        second_kick_detected=second_kick,
        headline=headline,
    )


def append_fault_log(
    out_dir: Path,
    gate_result: ValidityGateResult,
    video_path: Optional[Path] = None,
) -> Path:
    """Append a fault record to session_outputs/fault_log.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "fault_log.jsonl"
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "video": str(video_path) if video_path is not None else None,
        "fault_codes": gate_result.fault_codes,
        "fault_reasons": gate_result.fault_reasons,
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return log_path
