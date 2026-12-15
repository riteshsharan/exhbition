"""Phase 1: Automatic camera-shift detection and goal-line correction (CPU-only).

Uses structure (normalized Sobel gradient magnitude) rather than raw brightness so
venue lighting changes do not trigger false alarms. Masks out dynamic regions
(ball spot, kicker area) and the goalposts themselves, then runs downscaled
phase correlation. Falls back to post-template matching only when the static
background lacks enough texture or correlation confidence is low.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math

import cv2
import numpy as np

from config import AnalyserConfig


@dataclass
class CameraShiftReference:
    """Reference static-background structure captured at session calibration."""

    ref_frame_size: Tuple[int, int]  # (width, height)
    downscale_size: Tuple[int, int]  # (dw, dh)
    bg_grad_norm: np.ndarray  # float32 (dh, dw)
    static_mask: np.ndarray  # float32 (dh, dw) in {0.0, 1.0}
    hann_window: np.ndarray  # float32 (dh, dw)
    bg_has_enough_texture: bool
    valid_mask_ratio: float
    bg_edge_energy: float
    # Keyed by "post1" / "post2": (patch_grad_float32, (center_x_full, center_y_full))
    post_patches: Dict[str, Tuple[np.ndarray, Tuple[int, int]]] = field(default_factory=dict)


@dataclass
class ShiftCheckResult:
    """Outcome of comparing a live or post-kick frame against the calibration reference."""

    status: str  # "STEADY", "SMALL_SHIFT", "LARGE_SHIFT", "POST_MOVED", "UNRELIABLE"
    dx_px: float
    dy_px: float
    magnitude_px: float
    method: str  # "bg_phase_corr", "post_template_fallback", "none"
    confidence: float
    arming_blocked: bool
    should_update_goal_line: bool
    message: str


def _to_gray(frame: np.ndarray, is_rgb: bool) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    code = cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(frame, code)


def _compute_grad_magnitude(gray: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude (brightness-invariant structure)."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _normalize_masked_grad(grad: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-mean / unit-std normalize gradient magnitude inside the static mask."""
    valid = mask > 0.5
    if not np.any(valid):
        return np.zeros_like(grad, dtype=np.float32)
    vals = grad[valid]
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    if std < 1e-5:
        return np.zeros_like(grad, dtype=np.float32)
    normed = (grad - mean) / std
    return (normed * mask).astype(np.float32)


def _extract_post_patch(
    full_grad: np.ndarray,
    center_xy: Tuple[float, float],
    half_px: int,
) -> Optional[Tuple[np.ndarray, Tuple[int, int]]]:
    fh, fw = full_grad.shape[:2]
    cx = int(round(center_xy[0]))
    cy = int(round(center_xy[1]))
    x0 = cx - half_px
    y0 = cy - half_px
    x1 = cx + half_px + 1
    y1 = cy + half_px + 1
    if x0 < 0 or y0 < 0 or x1 > fw or y1 > fh:
        return None
    patch = full_grad[y0:y1, x0:x1].astype(np.float32)
    if float(np.std(patch)) < 1e-4:
        return None
    return (patch, (cx, cy))


def build_shift_reference(
    frame: np.ndarray,
    config: AnalyserConfig,
    ball_xy: Optional[Tuple[float, float]] = None,
    person_xy: Optional[Tuple[float, float]] = None,
    goal_posts_norm: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    is_rgb: bool = True,
) -> CameraShiftReference:
    """Build a downscaled, masked structural reference from the calibration photo."""
    fh, fw = frame.shape[:2]
    dw = max(64, int(config.shift_downscale_width))
    scale = dw / float(fw)
    dh = max(48, int(round(fh * scale)))

    gray_full = _to_gray(frame, is_rgb=is_rgb)
    gray_small = cv2.resize(gray_full, (dw, dh), interpolation=cv2.INTER_AREA)
    grad_small = _compute_grad_magnitude(gray_small)

    # Build static background mask (1 = static, 0 = masked dynamic/post region)
    mask = np.ones((dh, dw), dtype=np.float32)
    if ball_xy is not None:
        bx = int(round(ball_xy[0] * scale))
        by = int(round(ball_xy[1] * scale))
        br = max(4, int(round(config.shift_ball_mask_radius_px * scale)))
        cv2.circle(mask, (bx, by), br, 0.0, -1)

    if person_xy is not None:
        px = int(round(person_xy[0] * scale))
        py = int(round(person_xy[1] * scale))
        pr = max(6, int(round(config.shift_kicker_mask_radius_px * scale)))
        cv2.circle(mask, (px, py), pr, 0.0, -1)

    post_patches: Dict[str, Tuple[np.ndarray, Tuple[int, int]]] = {}
    if goal_posts_norm:
        full_grad = _compute_grad_magnitude(gray_full)
        post_thick = max(3, int(round(config.shift_post_mask_half_width_px * 2.0 * scale)))
        for key in ("post1", "post2"):
            pts = goal_posts_norm.get(key) or []
            if len(pts) == 2:
                p0 = (int(round(pts[0][0] * dw)), int(round(pts[0][1] * dh)))
                p1 = (int(round(pts[1][0] * dw)), int(round(pts[1][1] * dh)))
                cv2.line(mask, p0, p1, 0.0, post_thick)

                mid_x = 0.5 * (pts[0][0] + pts[1][0]) * fw
                mid_y = 0.5 * (pts[0][1] + pts[1][1]) * fh
                patch_item = _extract_post_patch(
                    full_grad, (mid_x, mid_y), int(config.shift_post_patch_half_px)
                )
                if patch_item is not None:
                    post_patches[key] = patch_item

    valid = mask > 0.5
    valid_ratio = float(np.mean(valid))
    bg_energy = float(np.mean(grad_small[valid])) if np.any(valid) else 0.0
    bg_ok = (
        valid_ratio >= float(config.shift_min_valid_mask_ratio)
        and bg_energy >= float(config.shift_min_bg_edge_energy)
    )

    bg_norm = _normalize_masked_grad(grad_small, mask)
    hann = cv2.createHanningWindow((dw, dh), cv2.CV_32F)

    return CameraShiftReference(
        ref_frame_size=(fw, fh),
        downscale_size=(dw, dh),
        bg_grad_norm=bg_norm,
        static_mask=mask,
        hann_window=hann,
        bg_has_enough_texture=bg_ok,
        valid_mask_ratio=valid_ratio,
        bg_edge_energy=bg_energy,
        post_patches=post_patches,
    )


def _classify_shift(
    dx_px: float,
    dy_px: float,
    method: str,
    confidence: float,
    config: AnalyserConfig,
    frozen: bool,
) -> ShiftCheckResult:
    mag = float(math.hypot(dx_px, dy_px))
    if mag <= float(config.shift_deadband_px):
        return ShiftCheckResult(
            status="STEADY",
            dx_px=0.0,
            dy_px=0.0,
            magnitude_px=mag,
            method=method,
            confidence=confidence,
            arming_blocked=False,
            should_update_goal_line=False,
            message=f"Camera steady (shift {mag:.1f} px <= {config.shift_deadband_px:.1f} px).",
        )
    if mag <= float(config.shift_small_max_px):
        return ShiftCheckResult(
            status="SMALL_SHIFT",
            dx_px=dx_px,
            dy_px=dy_px,
            magnitude_px=mag,
            method=method,
            confidence=confidence,
            arming_blocked=False,
            should_update_goal_line=(not frozen),
            message=(
                f"Small camera shift ({dx_px:+.1f}, {dy_px:+.1f} px; {mag:.1f} px). "
                + ("Goal line frozen during kick." if frozen else "Goal line & scale adjusted.")
            ),
        )
    return ShiftCheckResult(
        status="LARGE_SHIFT",
        dx_px=dx_px,
        dy_px=dy_px,
        magnitude_px=mag,
        method=method,
        confidence=confidence,
        arming_blocked=True,
        should_update_goal_line=False,
        message=f"CAMERA MOVED - recalibrate (shift {mag:.1f} px > {config.shift_small_max_px:.1f} px).",
    )


def _check_post_template_fallback(
    ref: CameraShiftReference,
    gray_full: np.ndarray,
    config: AnalyserConfig,
    frozen: bool,
) -> ShiftCheckResult:
    if len(ref.post_patches) < 2:
        return ShiftCheckResult(
            status="UNRELIABLE",
            dx_px=0.0,
            dy_px=0.0,
            magnitude_px=0.0,
            method="post_template_fallback",
            confidence=0.0,
            arming_blocked=True,
            should_update_goal_line=False,
            message="CAMERA MOVED - recalibrate (insufficient static background & post templates).",
        )

    live_grad = _compute_grad_magnitude(gray_full)
    fh, fw = live_grad.shape[:2]
    half = int(config.shift_post_patch_half_px)
    pad = int(config.shift_post_search_pad_px)
    offsets: Dict[str, Tuple[float, float, float]] = {}

    for key in ("post1", "post2"):
        patch, (cx, cy) = ref.post_patches[key]
        sx0 = max(0, cx - half - pad)
        sy0 = max(0, cy - half - pad)
        sx1 = min(fw, cx + half + 1 + pad)
        sy1 = min(fh, cy + half + 1 + pad)
        search = live_grad[sy0:sy1, sx0:sx1]
        if search.shape[0] < patch.shape[0] or search.shape[1] < patch.shape[1]:
            continue
        res = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val >= float(config.shift_post_min_match_score):
            matched_cx = sx0 + max_loc[0] + half
            matched_cy = sy0 + max_loc[1] + half
            offsets[key] = (float(matched_cx - cx), float(matched_cy - cy), float(max_val))

    if len(offsets) == 1:
        return ShiftCheckResult(
            status="POST_MOVED",
            dx_px=0.0,
            dy_px=0.0,
            magnitude_px=0.0,
            method="post_template_fallback",
            confidence=0.0,
            arming_blocked=True,
            should_update_goal_line=False,
            message="Post knocked or hidden (only one goalpost matched). Check posts before arming.",
        )

    if len(offsets) == 0:
        return ShiftCheckResult(
            status="UNRELIABLE",
            dx_px=0.0,
            dy_px=0.0,
            magnitude_px=0.0,
            method="post_template_fallback",
            confidence=0.0,
            arming_blocked=True,
            should_update_goal_line=False,
            message="CAMERA MOVED - recalibrate (could not match static background or goalposts).",
        )

    dx1, dy1, c1 = offsets["post1"]
    dx2, dy2, c2 = offsets["post2"]
    disagree = float(math.hypot(dx1 - dx2, dy1 - dy2))
    if disagree > float(config.shift_post_agreement_max_px):
        return ShiftCheckResult(
            status="POST_MOVED",
            dx_px=0.0,
            dy_px=0.0,
            magnitude_px=disagree,
            method="post_template_fallback",
            confidence=min(c1, c2),
            arming_blocked=True,
            should_update_goal_line=False,
            message=(
                f"Post knocked or hidden (post1/post2 offset disagreement {disagree:.1f} px > "
                f"{config.shift_post_agreement_max_px:.1f} px)."
            ),
        )

    dx_avg = 0.5 * (dx1 + dx2)
    dy_avg = 0.5 * (dy1 + dy2)
    return _classify_shift(
        dx_avg,
        dy_avg,
        method="post_template_fallback",
        confidence=min(c1, c2),
        config=config,
        frozen=frozen,
    )


def estimate_camera_shift(
    ref: Optional[CameraShiftReference],
    live_frame: Optional[np.ndarray],
    config: AnalyserConfig,
    is_rgb: bool = True,
    frozen: bool = False,
) -> ShiftCheckResult:
    """Compare live_frame against calibration reference and classify camera shift."""
    if ref is None or live_frame is None:
        return ShiftCheckResult(
            status="UNRELIABLE",
            dx_px=0.0,
            dy_px=0.0,
            magnitude_px=0.0,
            method="none",
            confidence=0.0,
            arming_blocked=True,
            should_update_goal_line=False,
            message="CAMERA MOVED - recalibrate (no shift reference or live frame).",
        )

    fh, fw = live_frame.shape[:2]
    dw, dh = ref.downscale_size
    gray_full = _to_gray(live_frame, is_rgb=is_rgb)
    if (fw, fh) != ref.ref_frame_size:
        gray_full = cv2.resize(gray_full, ref.ref_frame_size, interpolation=cv2.INTER_AREA)

    if ref.bg_has_enough_texture:
        gray_small = cv2.resize(gray_full, (dw, dh), interpolation=cv2.INTER_AREA)
        grad_small = _compute_grad_magnitude(gray_small)
        live_norm = _normalize_masked_grad(grad_small, ref.static_mask)

        (shift_x, shift_y), response = cv2.phaseCorrelate(
            ref.bg_grad_norm * ref.hann_window,
            live_norm * ref.hann_window,
        )
        if float(response) >= float(config.shift_min_phase_response):
            scale_x = ref.ref_frame_size[0] / float(dw)
            scale_y = ref.ref_frame_size[1] / float(dh)
            return _classify_shift(
                float(shift_x) * scale_x,
                float(shift_y) * scale_y,
                method="bg_phase_corr",
                confidence=float(response),
                config=config,
                frozen=frozen,
            )

    return _check_post_template_fallback(ref, gray_full, config, frozen=frozen)
