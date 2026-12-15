"""Click-to-select ball tracker for a STATIONARY camera (CPU-light, no YOLO).

Why this instead of YOLO "sports ball":
- The operator clicks the brightly coloured ball once on a camera frame. We learn
  that ball's colour (HSV histogram) and size (radius in pixels) from the click, so
  ONLY an object that looks like THAT ball is ever treated as the ball.
- The camera never moves, so a background subtractor (MOG2) tells us what is
  moving. A kicked ball is "ball-coloured AND moving AND the right size".
- Safeguards included:
  * Camera-shake / global-lighting-shift detection (>40% foreground -> skip motion gating).
  * Foot/ankle overlap rejection once the ball is in flight.
  * Tracking quality summary (in-flight frames, longest gap, shake frames, HIGH/LOW confidence).

Feed it EVERY frame in order (MOG2 needs consecutive frames).
Start the recording ~1 s before the kick so the background model has settled.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math

import cv2
import numpy as np

from ball_detector import BallFrameDetection
from config import COCO_KEYPOINTS

HIST_BINS = [12, 8, 8]  # H, S, V
HIST_RANGES = [0, 180, 0, 256, 0, 256]


@dataclass
class BallSeed:
    """What the operator's click taught us about the ball."""

    hist: np.ndarray  # 3-D HSV histogram, float32, peak = 255
    radius_px: float
    point_xy: Tuple[float, float]
    frame_size: Tuple[int, int]  # (width, height) of the frame it was taken on


@dataclass
class BallTrackingQuality:
    """Diagnostic summary of how cleanly the ball was tracked in flight."""

    launch_frame: Optional[int]
    launch_time_sec: Optional[float]
    tracked_flight_frames: int
    longest_flight_gap: int
    shake_frame_count: int
    confidence: str  # "HIGH" or "LOW"


def _to_hsv(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Hue is meaningless for grey/white pixels; pin it for stability.
    hsv[..., 0][hsv[..., 1] < 40] = 0
    return hsv


_HUE_BIN = (np.arange(256) * HIST_BINS[0] // 180).clip(0, HIST_BINS[0] - 1).astype(np.int32)


def _backproject(hsv: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """How ball-like is each pixel (0-255)? Pure NumPy lookup into the ball histogram."""
    idx = (_HUE_BIN[hsv[..., 0]] * HIST_BINS[1] + (hsv[..., 1] >> 5)) * HIST_BINS[2] + (hsv[..., 2] >> 5)
    lut = np.clip(hist, 0, 255).astype(np.uint8).reshape(-1)
    return lut[idx]


def _smooth_hist(hist: np.ndarray) -> np.ndarray:
    """Light 3-D smoothing so small lighting shifts still match the ball."""
    h = hist.astype(np.float32)
    h = 0.25 * np.roll(h, 1, 0) + 0.5 * h + 0.25 * np.roll(h, -1, 0)  # hue wraps
    for ax in (1, 2):
        pad = [(1, 1) if a == ax else (0, 0) for a in range(3)]
        p = np.pad(h, pad, mode="edge")

        def sl(start: int, ax=ax):
            return tuple(slice(start, start + h.shape[a]) if a == ax else slice(None) for a in range(3))

        h = 0.25 * p[sl(0)] + 0.5 * p[sl(1)] + 0.25 * p[sl(2)]
    return np.ascontiguousarray(h, dtype=np.float32)


def _radius_from_hough(frame_bgr: np.ndarray, cx: int, cy: int) -> Optional[float]:
    h, w = frame_bgr.shape[:2]
    win = 90
    x0, y0 = max(0, cx - win), max(0, cy - win)
    x1, y1 = min(w, cx + win), min(h, cy + win)
    gray = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=10,
        param1=100,
        param2=22,
        minRadius=5,
        maxRadius=80,
    )
    if circles is None:
        return None
    best_r, best_d = None, 1e9
    for x, y, r in circles[0]:
        d = math.hypot(x + x0 - cx, y + y0 - cy)
        if d <= r and d < best_d:  # the click must lie inside the circle
            best_r, best_d = float(r), d
    return best_r


def _radius_from_colour(frame_bgr: np.ndarray, cx: int, cy: int) -> Optional[float]:
    h, w = frame_bgr.shape[:2]
    win = 90
    x0, y0 = max(0, cx - win), max(0, cy - win)
    x1, y1 = min(w, cx + win), min(h, cy + win)
    lab = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    px, py = cx - x0, cy - y0
    patch = lab[max(0, py - 2) : py + 3, max(0, px - 2) : px + 3].reshape(-1, 3)
    seed_col = np.median(patch, axis=0)
    mask = (np.linalg.norm(lab - seed_col, axis=2) < 22).astype(np.uint8)
    _, labels = cv2.connectedComponents(mask)
    lbl = labels[py, px]
    if lbl == 0:
        return None
    area = float(np.count_nonzero(labels == lbl))
    return math.sqrt(area / math.pi)


def create_ball_seed(
    frame_bgr: np.ndarray,
    click_xy: Tuple[float, float],
    radius_override: float = 0.0,
) -> Tuple[Optional[BallSeed], str]:
    """Learn the ball's colour + size from one click on a camera frame."""
    h, w = frame_bgr.shape[:2]
    cx, cy = int(round(click_xy[0])), int(round(click_xy[1]))
    if not (0 <= cx < w and 0 <= cy < h):
        return None, "That click was outside the camera frame."

    if radius_override and radius_override >= 3:
        radius, how = float(radius_override), "manual"
    else:
        radius, how = _radius_from_hough(frame_bgr, cx, cy), "auto: circle"
        if radius is None:
            radius, how = _radius_from_colour(frame_bgr, cx, cy), "auto: colour"

    # Adaptive fallback so patterned/multi-panel footballs still lock on a single click
    if radius is None or radius < 5 or radius > 80:
        radius = float(max(10, min(28, int(round(h * 0.025)))))
        how = "auto: adaptive"

    hsv = _to_hsv(frame_bgr)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (cx, cy), max(4, int(radius * 0.85)), 255, -1)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, HIST_BINS, HIST_RANGES)
    if float(hist.sum()) < 20:
        return None, "Click closer to the centre of the ball inside the camera frame."
    hist = _smooth_hist(hist)
    cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)

    seed = BallSeed(
        hist=hist,
        radius_px=float(radius),
        point_xy=(float(cx), float(cy)),
        frame_size=(w, h),
    )
    return seed, f"Ball locked at ({cx}, {cy}), r={radius:.1f} px ({how}). Ready to record."


@dataclass
class _Cand:
    cx: float
    cy: float
    bbox: Tuple[int, int, int, int]
    area: float
    colour: float  # 0..1, how ball-like the colour is
    motion: float  # 0..1, fraction of the box that is moving


class ClickedBallTracker:
    # WARNING (Exhibition Setup): If the goalposts/cones are the same colour as the
    # football (e.g. orange cones + orange ball), the HSV backprojection can match
    # the cones when the ball passes near the goal line. Use contrasting cone/ball
    # colours where possible; ROI + motion + size gating below mitigates this risk.
    def __init__(
        self,
        seed: BallSeed,
        frame_width: int,
        frame_height: int,
        colour_thresh: int = 35,
        max_lost_frames: int = 12,
        shake_fg_ratio_threshold: float = 0.40,
        min_flight_frames_for_high_conf: int = 5,
        goal_center_xy: Optional[Tuple[float, float]] = None,
        roi_spot_radius_mult: float = 4.0,
        roi_corridor_half_width_px: float = 160.0,
        min_radius_ratio: float = 0.45,
        max_radius_ratio: float = 2.20,
        score_weights: Tuple[float, float, float, float] = (0.35, 0.25, 0.20, 0.20),
    ) -> None:
        scale = frame_width / float(seed.frame_size[0]) if seed.frame_size[0] else 1.0
        self.seed = seed
        self.r = max(3.0, seed.radius_px * scale)
        self.seed_xy = (seed.point_xy[0] * scale, seed.point_xy[1] * scale)
        self.diag = math.hypot(frame_width, frame_height)
        self.colour_thresh = colour_thresh
        self.max_lost = max_lost_frames
        self.shake_fg_ratio_threshold = float(shake_fg_ratio_threshold)
        self.min_flight_frames_for_high_conf = int(min_flight_frames_for_high_conf)
        self.goal_center_xy = goal_center_xy
        self.roi_spot_radius_px = max(30.0, float(roi_spot_radius_mult) * self.r)
        self.roi_corridor_half_width_px = max(40.0, float(roi_corridor_half_width_px))
        self.min_radius_ratio = float(min_radius_ratio)
        self.max_radius_ratio = float(max_radius_ratio)
        self.score_weights = score_weights

        expected = math.pi * self.r * self.r
        self.expected_area = expected
        self.min_area = 0.2 * expected
        self.max_area = 6.0 * expected

        self.mog = cv2.createBackgroundSubtractorMOG2(
            history=120, varThreshold=32, detectShadows=False
        )
        self.k_open = np.ones((3, 3), np.uint8)
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.k_fg = np.ones((9, 9), np.uint8)

        self.state = "seeking"
        self._frames = 0
        self._pending: Optional[_Cand] = None
        self._stable = 0
        self.lock_pos: Tuple[float, float] = self.seed_xy
        self._last_still_t = 0.0
        # flying state: (t, x, y, vx, vy)
        self._fly_last: Optional[Tuple[float, float, float, float, float]] = None
        self._misses = 0

        # Kick launch & tracking quality telemetry
        self.launch_frame: Optional[int] = None
        self.launch_time_sec: Optional[float] = None
        self.flight_frame_indices: List[int] = []
        self.shake_frames: List[int] = []
        self._early_flight_steps: int = 0

    @property
    def shake_frame_count(self) -> int:
        return len(self.shake_frames)

    def get_quality_summary(self) -> BallTrackingQuality:
        """Return tracking quality metrics (tracked flight frames, longest gap, confidence)."""
        n_flight = len(self.flight_frame_indices)
        longest_gap = 0
        for i in range(1, n_flight):
            gap = max(0, self.flight_frame_indices[i] - self.flight_frame_indices[i - 1] - 1)
            if gap > longest_gap:
                longest_gap = gap
        conf = "HIGH" if n_flight >= self.min_flight_frames_for_high_conf else "LOW"
        return BallTrackingQuality(
            launch_frame=self.launch_frame,
            launch_time_sec=self.launch_time_sec,
            tracked_flight_frames=n_flight,
            longest_flight_gap=longest_gap,
            shake_frame_count=len(self.shake_frames),
            confidence=conf,
        )

    def _candidates(self, frame_bgr: np.ndarray, frame_index: int) -> Tuple[List[_Cand], bool]:
        hsv = _to_hsv(frame_bgr)
        bp = _backproject(hsv, self.seed.hist)
        bp = cv2.GaussianBlur(bp, (5, 5), 0)
        _, mask = cv2.threshold(bp, self.colour_thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)

        fg_raw = self.mog.apply(frame_bgr)  # always update, every frame
        fg_ratio = float(np.count_nonzero(fg_raw)) / float(max(1, fg_raw.size))
        # Frame 0 of MOG2 is always 100% foreground during warm-up; flag shake from frame 1 onward
        is_shake = self._frames > 0 and fg_ratio > self.shake_fg_ratio_threshold
        if is_shake:
            self.shake_frames.append(frame_index)

        fg = cv2.dilate(fg_raw, self.k_fg)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: List[_Cand] = []
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < self.min_area or area > self.max_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if max(w, h) / float(max(1, min(w, h))) > 4.5:
                continue
            # Size check: reject candidates whose apparent radius is far from expected ball radius
            cand_r = (
                0.5 * min(w, h)
                if max(w, h) / float(max(1, min(w, h))) > 1.35
                else math.sqrt(max(1.0, area) / math.pi)
            )
            r_ratio = cand_r / max(1.0, self.r)
            if r_ratio < self.min_radius_ratio or r_ratio > self.max_radius_ratio:
                continue
            cx_c, cy_c = x + w / 2.0, y + h / 2.0
            if not self._in_search_roi(cx_c, cy_c):
                continue
            roi_bp = bp[y : y + h, x : x + w]
            roi_m = mask[y : y + h, x : x + w]
            colour = float(cv2.mean(roi_bp, mask=roi_m)[0]) / 255.0
            motion = float(np.count_nonzero(fg[y : y + h, x : x + w])) / float(w * h)
            out.append(_Cand(cx_c, cy_c, (x, y, x + w, y + h), area, colour, motion))
        out.sort(key=lambda k: abs(math.log(max(k.area, 1.0) / self.expected_area)))
        return out[:40], is_shake

    @staticmethod
    def _point_to_segment_dist(
        px: float, py: float, ax: float, ay: float, bx: float, by: float
    ) -> float:
        vx, vy = bx - ax, by - ay
        denom = vx * vx + vy * vy
        if denom <= 1e-6:
            return math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
        return math.hypot(px - (ax + t * vx), py - (ay + t * vy))

    def _in_search_roi(self, cx: float, cy: float) -> bool:
        """Restrict ball search to spot ROI before kick, then flight corridor toward goal."""
        if self.state in ("seeking", "stationary"):
            ref_x, ref_y = self.seed_xy if self.state == "seeking" else self.lock_pos
            return math.hypot(cx - ref_x, cy - ref_y) <= self.roi_spot_radius_px

        # Flying state: corridor along predicted flight path (and toward goal if calibrated)
        lx0, ly0 = self.lock_pos
        if self.goal_center_xy is not None:
            gx, gy = self.goal_center_xy
            # Extend corridor slightly past goal center for net depth
            end_x = lx0 + 1.20 * (gx - lx0)
            end_y = ly0 + 1.20 * (gy - ly0)
            if self._point_to_segment_dist(cx, cy, lx0, ly0, end_x, end_y) <= self.roi_corridor_half_width_px:
                return True
        if self._fly_last is not None:
            _, lx, ly, vx, vy = self._fly_last
            spd = math.hypot(vx, vy)
            if spd > 10.0:
                ray_len = max(self.roi_corridor_half_width_px * 2.0, spd * 0.5)
                rx = lx + (vx / spd) * ray_len
                ry = ly + (vy / spd) * ray_len
                return self._point_to_segment_dist(cx, cy, lx, ly, rx, ry) <= self.roi_corridor_half_width_px
        # Early flight before velocity or goal is established: generous radius around spot
        return math.hypot(cx - lx0, cy - ly0) <= max(self.roi_spot_radius_px * 2.0, self.roi_corridor_half_width_px * 2.0)

    @staticmethod
    def _make_det(c: _Cand, frame_index: int, t_sec: float, in_flight: bool = False) -> BallFrameDetection:
        bw = max(1.0, float(c.bbox[2] - c.bbox[0]))
        bh = max(1.0, float(c.bbox[3] - c.bbox[1]))
        # Use minor-axis radius when elongated by motion blur, otherwise area-equivalent radius
        if max(bw, bh) / min(bw, bh) > 1.35:
            apparent_r = 0.5 * min(bw, bh)
        else:
            apparent_r = math.sqrt(max(1.0, float(c.area)) / math.pi)
        return BallFrameDetection(
            frame_index=frame_index,
            timestamp_sec=float(t_sec),
            bbox_xyxy=tuple(float(v) for v in c.bbox),
            center_xy=(float(c.cx), float(c.cy)),
            confidence=float(min(1.0, c.colour)),
            in_flight=in_flight,
            apparent_radius_px=float(apparent_r),
        )

    def update(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        t_sec: float,
        exclude_points: Optional[List[Tuple[float, float]]] = None,
    ) -> Optional[BallFrameDetection]:
        cands, is_shake = self._candidates(frame_bgr, frame_index)
        self._frames += 1

        if self.state == "lost":
            return None
        if self.state == "seeking":
            return self._seek(cands, frame_index, t_sec)
        if self.state == "stationary":
            det = self._stationary(cands, frame_index, t_sec)
            if det is not None:
                return det
            if is_shake:
                # Global camera shake / lighting flash: do not trigger a false kick launch
                return None
            self.state = "flying"
            self.launch_frame = frame_index
            self.launch_time_sec = float(t_sec)
            self._misses = 0
            self._early_flight_steps = 0

        if is_shake:
            # Skip unreliable motion-gated frame without penalising miss counter
            return None
        return self._fly(cands, frame_index, t_sec, exclude_points=exclude_points)

    def _seek(self, cands: List[_Cand], idx: int, t: float) -> Optional[BallFrameDetection]:
        sx, sy = self.seed_xy
        best, best_score = None, -1.0
        for c in cands:
            d = math.hypot(c.cx - sx, c.cy - sy)
            score = c.colour / (1.0 + d / (10.0 * self.r))
            if score > best_score:
                best, best_score = c, score
        if best is None:
            self._pending, self._stable = None, 0
            return None
        if (
            self._pending is not None
            and math.hypot(best.cx - self._pending.cx, best.cy - self._pending.cy) <= 0.6 * self.r
        ):
            self._stable += 1
        else:
            self._stable = 1
        self._pending = best
        if self._stable >= 3 or self._frames >= 15:
            self.state = "stationary"
            self.lock_pos = (best.cx, best.cy)
            self._last_still_t = t
            return self._make_det(best, idx, t, in_flight=False)
        return None

    def _stationary(self, cands: List[_Cand], idx: int, t: float) -> Optional[BallFrameDetection]:
        lx, ly = self.lock_pos
        near = [c for c in cands if math.hypot(c.cx - lx, c.cy - ly) <= 1.6 * self.r]
        if not near:
            return None
        best = max(near, key=lambda c: c.colour)
        self._last_still_t = t
        return self._make_det(best, idx, t, in_flight=False)

    def _fly(
        self,
        cands: List[_Cand],
        idx: int,
        t: float,
        exclude_points: Optional[List[Tuple[float, float]]] = None,
    ) -> Optional[BallFrameDetection]:
        lx0, ly0 = self.lock_pos
        if self._fly_last is None:
            ref, gate = (lx0, ly0), 0.25 * self.diag
        else:
            lt, lx, ly, vx, vy = self._fly_last
            dt = max(t - lt, 0.0)
            ref = (lx + vx * dt, ly + vy * dt)
            gate = max(5.0 * self.r, 0.7 * math.hypot(vx, vy) * dt) + 3.0 * self.r * self._misses

        excl_radius = max(1.8 * self.r, 26.0)
        best, best_score = None, -1.0
        for c in cands:
            if c.motion < 0.25:
                continue
            # Ignore blobs overlapping kicker foot/ankle keypoints if provided
            if exclude_points and any(
                math.hypot(c.cx - ex, c.cy - ey) <= excl_radius for ex, ey in exclude_points
            ):
                continue
            # Early-flight proximity guard: ignore blobs hovering right on the resting spot
            # (shoes/socks sweeping through the penalty spot right after contact)
            if self._early_flight_steps < 3 and math.hypot(c.cx - lx0, c.cy - ly0) < 1.5 * self.r:
                continue
            d = math.hypot(c.cx - ref[0], c.cy - ref[1])
            if d > gate:
                continue
            cand_r = math.sqrt(max(1.0, c.area) / math.pi)
            size_score = math.exp(-abs(math.log(max(cand_r, 1.0) / max(1.0, self.r))))
            prox_score = 1.0 - (d / gate)
            w_col, w_mot, w_siz, w_prx = self.score_weights
            score = (
                w_col * c.colour
                + w_mot * min(1.0, c.motion)
                + w_siz * size_score
                + w_prx * prox_score
            )
            if score > best_score:
                best, best_score = c, score

        if best is None:
            self._misses += 1
            if self._misses > self.max_lost:
                self.state = "lost"
            return None

        self._misses = 0
        self._early_flight_steps += 1
        if self._fly_last is None:
            dt = t - self._last_still_t
            vx = (best.cx - lx0) / dt if dt > 1e-4 else 0.0
            vy = (best.cy - ly0) / dt if dt > 1e-4 else 0.0
        else:
            lt, lx, ly, _, _ = self._fly_last
            dt = t - lt
            vx = (best.cx - lx) / dt if dt > 1e-4 else 0.0
            vy = (best.cy - ly) / dt if dt > 1e-4 else 0.0
        self._fly_last = (t, best.cx, best.cy, vx, vy)
        self.flight_frame_indices.append(idx)
        return self._make_det(best, idx, t, in_flight=True)


def filter_foot_overlap_detections(
    raw_ball_dets: List[BallFrameDetection],
    pose_frames_by_idx: Dict[int, object],
    ball_radius_px: float,
    conf_threshold: float = 0.50,
    launch_frame: Optional[int] = None,
) -> List[BallFrameDetection]:
    """Remove in-flight ball detections whose centre overlaps kicker's ankle keypoints.

    Keeps the launch frame itself (where foot meets ball) untouched, and filters
    subsequent in-flight frames where a boot/sock may momentarily mimic the ball.
    """
    la_idx = COCO_KEYPOINTS["left_ankle"]
    ra_idx = COCO_KEYPOINTS["right_ankle"]
    overlap_thresh = max(1.5 * float(ball_radius_px), 20.0)

    filtered: List[BallFrameDetection] = []
    for det in raw_ball_dets:
        if not det.in_flight or (launch_frame is not None and det.frame_index <= launch_frame):
            filtered.append(det)
            continue
        pf = pose_frames_by_idx.get(det.frame_index)
        if pf is None:
            filtered.append(det)
            continue

        xy = pf.keypoints_xy
        conf = pf.keypoints_conf
        overlaps_foot = False
        for ankle_i in (la_idx, ra_idx):
            if conf[ankle_i] >= conf_threshold:
                ax, ay = float(xy[ankle_i][0]), float(xy[ankle_i][1])
                if math.hypot(det.center_xy[0] - ax, det.center_xy[1] - ay) <= overlap_thresh:
                    overlaps_foot = True
                    break
        if not overlaps_foot:
            filtered.append(det)
    return filtered


def check_goalpost_ball_colour_overlap(
    frame_bgr: np.ndarray,
    ball_seed: Optional[BallSeed],
    goal_posts_norm: Optional[Dict[str, List[Tuple[float, float]]]],
    colour_thresh: int = 35,
) -> Optional[str]:
    """Warn if goalpost/cone pixels near the clicked posts share the ball's colour."""
    if frame_bgr is None or ball_seed is None or not goal_posts_norm:
        return None
    fh, fw = frame_bgr.shape[:2]
    hsv = _to_hsv(frame_bgr)
    bp = _backproject(hsv, ball_seed.hist)
    pad = 16
    overlap_hits = 0
    for key in ("post1", "post2"):
        pts = goal_posts_norm.get(key) or []
        for nx, ny in pts:
            cx = int(round(nx * fw))
            cy = int(round(ny * fh))
            x0, y0 = max(0, cx - pad), max(0, cy - pad)
            x1, y1 = min(fw, cx + pad), min(fh, cy + pad)
            if x1 > x0 and y1 > y0:
                patch = bp[y0:y1, x0:x1]
                frac = float(np.mean(patch >= colour_thresh))
                if frac >= 0.15:
                    overlap_hits += 1
    if overlap_hits > 0:
        return (
            "Warning: Cone/goalpost colour is close to the selected ball colour — "
            "this increases tracking risk near the goal line. Use a contrasting ball or cone if possible."
        )
    return None
