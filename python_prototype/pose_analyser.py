"""Stage 3 & Part 6: Single-player pose estimation and biomechanics (2D image plane).

Uses the confirmed baseline model: YOLO("yolov8n-pose.pt") (17 COCO keypoints).
Key safeguards (including Operator Decision D3):
- Selects the kicker as the person whose feet/bbox are nearest the ball seed
  position (not the largest bounding box).
- Applies light temporal smoothing (3-frame median) to confident keypoints.
- Assigns a fixed "impact leg" for the entire kick window as the leg whose ankle
  is nearest the ball centre at the launch frame (no per-frame L/R swapping;
  left/right identity is NEVER displayed or used in scoring).
- Computes IMPACT FOOT ANGLE: angle of the knee->ankle vector relative to the
  horizontal ground at the launch frame (0 deg = horizontal, 90 deg = pointing
  down). Note: COCO-17 has no toe keypoint, so this is a shank-angle proxy.
- Aggregates torso lean, impact-knee min/max, and plant-knee mean ONLY inside
  the kick sub-window [launch - 0.3 s, launch + 0.1 s].
- Smooths impact-leg ankle speed using the same short-window polynomial fitter
  as ball speed.
"""

from typing import Any, Dict, List, Optional, Tuple
import math
import threading

import numpy as np

from analysis_types import (
    IMPACT_FOOT_ANGLE_NOTE,
    PoseAnalysisSummary,
    PoseFrameMetrics,
)
from ball_detector import smooth_trajectory_speeds
from config import COCO_KEYPOINTS, SKELETON_EDGES


def calculate_three_point_angle(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
) -> Optional[float]:
    """Calculate interior angle ABC (in degrees, 0-180) from three 2D points."""
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return None
    cos_val = float(np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_val)))


def calculate_impact_foot_angle_deg(
    knee_xy: Tuple[float, float],
    ankle_xy: Tuple[float, float],
) -> Optional[float]:
    """Angle of knee->ankle vector relative to horizontal ground (degrees).

    In image coordinates (y increases downward):
    - 0 deg = horizontal shank (ankle level with knee)
    - 90 deg = vertical shank pointing straight down (ankle directly below knee)
    - Invariant to kicking left-to-right or right-to-left.
    Note: COCO-17 has no toe keypoint, so this is a shank-angle proxy.
    """
    dx = float(ankle_xy[0]) - float(knee_xy[0])
    dy = float(ankle_xy[1]) - float(knee_xy[1])
    if math.hypot(dx, dy) < 1e-6:
        return None
    return float(math.degrees(math.atan2(dy, abs(dx))))


def calculate_torso_inclination_deg(
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    conf_threshold: float,
) -> Optional[float]:
    """Estimate 2D torso lean angle relative to image vertical (degrees)."""
    ls, rs = COCO_KEYPOINTS["left_shoulder"], COCO_KEYPOINTS["right_shoulder"]
    lh, rh = COCO_KEYPOINTS["left_hip"], COCO_KEYPOINTS["right_hip"]

    left_ok = keypoints_conf[ls] >= conf_threshold and keypoints_conf[lh] >= conf_threshold
    right_ok = keypoints_conf[rs] >= conf_threshold and keypoints_conf[rh] >= conf_threshold

    if left_ok and right_ok:
        shoulder = 0.5 * (keypoints_xy[ls] + keypoints_xy[rs])
        hip = 0.5 * (keypoints_xy[lh] + keypoints_xy[rh])
    elif left_ok:
        shoulder = keypoints_xy[ls]
        hip = keypoints_xy[lh]
    elif right_ok:
        shoulder = keypoints_xy[rs]
        hip = keypoints_xy[rh]
    else:
        return None

    dx = float(shoulder[0] - hip[0])
    dy = float(hip[1] - shoulder[1])  # positive when shoulder is above hip
    if math.hypot(dx, dy) < 1e-6:
        return None
    return float(abs(math.degrees(math.atan2(dx, dy))))


def _safe_knee_angle(
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    slot: str,
    conf_threshold: float,
) -> Optional[float]:
    hip_i = COCO_KEYPOINTS[f"{slot}_hip"]
    knee_i = COCO_KEYPOINTS[f"{slot}_knee"]
    ankle_i = COCO_KEYPOINTS[f"{slot}_ankle"]
    if (
        keypoints_conf[hip_i] < conf_threshold
        or keypoints_conf[knee_i] < conf_threshold
        or keypoints_conf[ankle_i] < conf_threshold
    ):
        return None
    return calculate_three_point_angle(
        tuple(keypoints_xy[hip_i]),
        tuple(keypoints_xy[knee_i]),
        tuple(keypoints_xy[ankle_i]),
    )


def _point_to_box_distance(pt: Tuple[float, float], box_xyxy: np.ndarray) -> float:
    x1, y1, x2, y2 = float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3])
    nearest_x = min(max(pt[0], x1), x2)
    nearest_y = min(max(pt[1], y1), y2)
    return float(math.hypot(pt[0] - nearest_x, pt[1] - nearest_y))


def select_kicker_index(
    xy_all: np.ndarray,
    conf_all: np.ndarray,
    boxes_xyxy: Optional[np.ndarray],
    ball_seed_xy: Optional[Tuple[float, float]],
    conf_threshold: float = 0.50,
    person_seed_xy: Optional[Tuple[float, float]] = None,
) -> int:
    """Choose the kicker closest to `person_seed_xy` (if selected), else nearest `ball_seed_xy`.

    Falls back to largest bounding box (or highest mean keypoint confidence) only
    when neither seed is supplied.
    """
    n = len(xy_all)
    if n <= 1:
        return 0

    if person_seed_xy is not None:
        px, py = float(person_seed_xy[0]), float(person_seed_xy[1])
        best_idx = 0
        best_score = (float("inf"), float("inf"))
        for i in range(n):
            box_dist = (
                _point_to_box_distance((px, py), boxes_xyxy[i])
                if (boxes_xyxy is not None and i < len(boxes_xyxy))
                else float("inf")
            )
            valid = conf_all[i] >= conf_threshold
            if np.any(valid):
                pts = xy_all[i, valid]
                kpt_dist = float(np.min(np.hypot(pts[:, 0] - px, pts[:, 1] - py)))
            else:
                kpt_dist = float("inf")
            score = (box_dist, kpt_dist)
            if score < best_score:
                best_score = score
                best_idx = i
        return best_idx

    if ball_seed_xy is not None:
        la = COCO_KEYPOINTS["left_ankle"]
        ra = COCO_KEYPOINTS["right_ankle"]
        bx, by = float(ball_seed_xy[0]), float(ball_seed_xy[1])
        best_idx = 0
        best_dist = float("inf")
        for i in range(n):
            foot_dists: List[float] = []
            for ankle_i in (la, ra):
                if conf_all[i, ankle_i] >= conf_threshold:
                    ax, ay = float(xy_all[i, ankle_i, 0]), float(xy_all[i, ankle_i, 1])
                    foot_dists.append(math.hypot(ax - bx, ay - by))
            if foot_dists:
                dist = min(foot_dists)
            elif boxes_xyxy is not None and i < len(boxes_xyxy):
                dist = _point_to_box_distance((bx, by), boxes_xyxy[i])
            else:
                valid = conf_all[i] >= conf_threshold
                if np.any(valid):
                    pts = xy_all[i, valid]
                    dist = float(np.min(np.hypot(pts[:, 0] - bx, pts[:, 1] - by)))
                else:
                    dist = float("inf")
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        return best_idx

    if boxes_xyxy is not None and len(boxes_xyxy) == n:
        areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
        return int(np.argmax(areas))
    return int(np.argmax(np.mean(conf_all, axis=1)))


def load_yolo_pose_model(model_path: str) -> Any:
    """Lazily import ultralytics and load the YOLOv8 pose model with friendly errors."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required for pose estimation but is not installed. "
            "Install it with: pip install 'ultralytics>=8.2.0,<9.0.0'"
        ) from exc
    try:
        return YOLO(model_path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load pose model '{model_path}' ({exc}). "
            "Make sure yolov8n-pose.pt is downloaded (connect once to the internet "
            "or place yolov8n-pose.pt in this folder)."
        ) from exc


class PoseAnalyser:
    """Single-player YOLOv8n-Pose detector and 2D joint measurement extractor."""

    def __init__(
        self,
        model_path: str = "yolov8n-pose.pt",
        conf_threshold: float = 0.50,
        imgsz: int = 320,
        device: str = "cpu",
        model: Optional[Any] = None,
    ) -> None:
        self.model = model if model is not None else load_yolo_pose_model(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = device
        with _SHARED_ANALYSER_LOCK:
            self._predict_lock = _MODEL_PREDICT_LOCKS.setdefault(id(self.model), threading.Lock())

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        ball_seed_xy: Optional[Tuple[float, float]] = None,
        person_seed_xy: Optional[Tuple[float, float]] = None,
    ) -> Optional[PoseFrameMetrics]:
        """Run YOLOv8n-Pose on one frame and extract the selected kicker."""
        with self._predict_lock:
            results = self.model.predict(
                source=frame_bgr,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        if not results or results[0].keypoints is None or len(results[0].keypoints) == 0:
            return None

        kpts = results[0].keypoints
        xy_all = kpts.xy.cpu().numpy()  # (N, 17, 2)
        conf_all = (
            kpts.conf.cpu().numpy()
            if kpts.conf is not None
            else np.ones((len(xy_all), 17), dtype=np.float32)
        )
        boxes_xyxy = (
            results[0].boxes.xyxy.cpu().numpy()
            if (results[0].boxes is not None and len(results[0].boxes) == len(xy_all))
            else None
        )

        best_idx = select_kicker_index(
            xy_all=xy_all,
            conf_all=conf_all,
            boxes_xyxy=boxes_xyxy,
            ball_seed_xy=ball_seed_xy,
            conf_threshold=self.conf_threshold,
            person_seed_xy=person_seed_xy,
        )
        xy = xy_all[best_idx].astype(np.float64, copy=True)
        conf = conf_all[best_idx].astype(np.float64, copy=True)

        return PoseFrameMetrics(
            frame_index=frame_index,
            timestamp_sec=float(timestamp_sec),
            keypoints_xy=xy,
            keypoints_conf=conf,
            torso_inclination_deg=calculate_torso_inclination_deg(xy, conf, self.conf_threshold),
            _left_knee_angle_deg=_safe_knee_angle(xy, conf, "left", self.conf_threshold),
            _right_knee_angle_deg=_safe_knee_angle(xy, conf, "right", self.conf_threshold),
        )


_SHARED_ANALYSER_LOCK = threading.Lock()
_SHARED_ANALYSERS: Dict[Tuple[str, int, str], PoseAnalyser] = {}
_MODEL_PREDICT_LOCKS: Dict[int, threading.Lock] = {}


def get_shared_pose_analyser(
    model_path: str = "yolov8n-pose.pt",
    conf_threshold: float = 0.50,
    imgsz: int = 320,
    device: str = "cpu",
) -> PoseAnalyser:
    """Load YOLOv8n-pose once and reuse the cached PoseAnalyser across frames and kicks."""
    key = (str(model_path), int(imgsz), str(device))
    with _SHARED_ANALYSER_LOCK:
        analyser = _SHARED_ANALYSERS.get(key)
        if analyser is None:
            analyser = PoseAnalyser(
                model_path=model_path,
                conf_threshold=conf_threshold,
                imgsz=imgsz,
                device=device,
            )
            _SHARED_ANALYSERS[key] = analyser
        else:
            analyser.conf_threshold = conf_threshold
        return analyser


def draw_pose_skeleton(
    frame_bgr: np.ndarray,
    pose_frame: Optional[PoseFrameMetrics],
    conf_threshold: float = 0.50,
) -> np.ndarray:
    """Draw the 17-keypoint COCO pose skeleton on a BGR frame (no-op if no person detected)."""
    if pose_frame is None or frame_bgr is None:
        return frame_bgr
    try:
        import cv2
    except ImportError:
        return frame_bgr

    xy = pose_frame.keypoints_xy
    conf = pose_frame.keypoints_conf
    if xy is None or conf is None or len(xy) < 17 or len(conf) < 17:
        return frame_bgr

    leg_edges = {(11, 13), (13, 15), (12, 14), (14, 16)}
    for a, b in SKELETON_EDGES:
        if conf[a] >= conf_threshold and conf[b] >= conf_threshold:
            pt_a = (int(round(float(xy[a][0]))), int(round(float(xy[a][1]))))
            pt_b = (int(round(float(xy[b][0]))), int(round(float(xy[b][1]))))
            color = (0, 195, 255) if (a, b) in leg_edges else (235, 240, 245)
            thickness = 3 if (a, b) in leg_edges else 2
            cv2.line(frame_bgr, pt_a, pt_b, color, thickness, cv2.LINE_AA)

    for idx in range(5, 17):
        if conf[idx] >= conf_threshold:
            pt = (int(round(float(xy[idx][0]))), int(round(float(xy[idx][1]))))
            dot_col = (0, 165, 255) if idx in (13, 14, 15, 16) else (255, 255, 255)
            cv2.circle(frame_bgr, pt, 4, dot_col, -1, cv2.LINE_AA)
    return frame_bgr


class AsyncPoseWorker:
    """Decoupled background YOLOv8n-pose worker for CPU-only live camera feeds.

    - Loads `yolov8n-pose.pt` ONCE at startup (lazy ultralytics import) and reuses it.
    - Single-slot "latest frame only" handoff: if CPU inference is still running,
      newer frames replace the pending slot so capture never blocks and no frame
      backlog ever builds up.
    - Runs on every Nth frame (`frame_stride`) at small `imgsz` (default 320).
    - Fails gracefully if ultralytics/weights are missing or if no person is visible.
    """

    def __init__(
        self,
        model_path: str = "yolov8n-pose.pt",
        conf_threshold: float = 0.50,
        imgsz: int = 320,
        device: str = "cpu",
        frame_stride: int = 3,
        analyser: Optional[PoseAnalyser] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.conf_threshold = float(conf_threshold)
        self.imgsz = max(160, int(imgsz))
        self.device = str(device)
        self.frame_stride = max(1, int(frame_stride))

        self._analyser: Optional[PoseAnalyser] = None
        self.is_ready: bool = False
        self.status_message: str = "Pose model not loaded."

        if analyser is not None:
            self._analyser = analyser
            self.is_ready = True
            self.status_message = (
                f"YOLOv8n-pose ready (imgsz={self.imgsz}, every {self.frame_stride} frames, CPU)."
            )
        else:
            try:
                self._analyser = get_shared_pose_analyser(
                    model_path=self.model_path,
                    conf_threshold=self.conf_threshold,
                    imgsz=self.imgsz,
                    device=self.device,
                )
                self.is_ready = True
                self.status_message = (
                    f"YOLOv8n-pose ready (imgsz={self.imgsz}, every {self.frame_stride} frames, CPU)."
                )
            except Exception as exc:
                self._analyser = None
                self.is_ready = False
                self.status_message = (
                    f"Pose unavailable (ball & goal tracking still active): {exc}"
                )

        self._lock = threading.Lock()
        self._has_work = threading.Event()
        self._stop_event = threading.Event()
        self._pending: Optional[
            Tuple[np.ndarray, int, float, Optional[Tuple[float, float]], Optional[Tuple[float, float]]]
        ] = None
        self._latest_pose: Optional[PoseFrameMetrics] = None
        self._submit_count: int = 0
        self._processed_count: int = 0
        self._thread: Optional[threading.Thread] = None

        if self.is_ready:
            self._thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._thread.start()

    def submit(
        self,
        frame_bgr: Optional[np.ndarray],
        frame_index: int,
        timestamp_sec: float,
        ball_seed_xy: Optional[Tuple[float, float]] = None,
        person_seed_xy: Optional[Tuple[float, float]] = None,
    ) -> bool:
        """Queue the latest frame non-blockingly; returns True if accepted for inference."""
        if not self.is_ready or frame_bgr is None or self._stop_event.is_set():
            return False
        self._submit_count += 1
        if (self._submit_count - 1) % self.frame_stride != 0:
            return False
        with self._lock:
            # Overwrite any unprocessed older frame so lag/backlog can never accumulate
            self._pending = (
                frame_bgr.copy(),
                int(frame_index),
                float(timestamp_sec),
                ball_seed_xy,
                person_seed_xy,
            )
            self._has_work.set()
        return True

    def get_latest_pose(self) -> Optional[PoseFrameMetrics]:
        """Return the most recent detected kicker pose (or None if no person was detected)."""
        with self._lock:
            return self._latest_pose

    def clear_latest_pose(self) -> None:
        with self._lock:
            self._latest_pose = None
            self._pending = None

    @property
    def processed_frames(self) -> int:
        with self._lock:
            return self._processed_count

    def stop(self) -> None:
        """Stop the background inference thread cleanly."""
        self._stop_event.set()
        self._has_work.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            self._has_work.wait(timeout=0.1)
            if self._stop_event.is_set():
                break
            with self._lock:
                job = self._pending
                self._pending = None
                self._has_work.clear()
            if job is None or self._analyser is None:
                continue
            frame_bgr, frame_idx, ts_sec, ball_xy, person_xy = job
            try:
                pose = self._analyser.detect_frame(
                    frame_bgr,
                    frame_index=frame_idx,
                    timestamp_sec=ts_sec,
                    ball_seed_xy=ball_xy,
                    person_seed_xy=person_xy,
                )
            except Exception:
                pose = None
            with self._lock:
                self._latest_pose = pose
                self._processed_count += 1


def apply_median_keypoint_smoothing(
    ordered_frames: List[PoseFrameMetrics],
    conf_threshold: float = 0.50,
) -> List[PoseFrameMetrics]:
    """Apply light 3-frame median temporal smoothing to confident keypoints (no L/R swapping)."""
    n = len(ordered_frames)
    if n == 0:
        return []

    raw_xy = [fm.keypoints_xy.astype(np.float64, copy=True) for fm in ordered_frames]
    raw_conf = [fm.keypoints_conf.astype(np.float64, copy=True) for fm in ordered_frames]

    smoothed_frames: List[PoseFrameMetrics] = []
    for i, fm in enumerate(ordered_frames):
        xy_out = raw_xy[i].copy()
        conf_out = raw_conf[i].copy()
        if n >= 3 and 0 < i < n - 1:
            for k in range(xy_out.shape[0]):
                if (
                    raw_conf[i - 1][k] >= conf_threshold
                    and raw_conf[i][k] >= conf_threshold
                    and raw_conf[i + 1][k] >= conf_threshold
                ):
                    triplet = np.stack([raw_xy[i - 1][k], raw_xy[i][k], raw_xy[i + 1][k]], axis=0)
                    xy_out[k] = np.median(triplet, axis=0)

        smoothed_frames.append(
            PoseFrameMetrics(
                frame_index=fm.frame_index,
                timestamp_sec=fm.timestamp_sec,
                keypoints_xy=xy_out,
                keypoints_conf=conf_out,
                torso_inclination_deg=calculate_torso_inclination_deg(xy_out, conf_out, conf_threshold),
                _left_knee_angle_deg=_safe_knee_angle(xy_out, conf_out, "left", conf_threshold),
                _right_knee_angle_deg=_safe_knee_angle(xy_out, conf_out, "right", conf_threshold),
            )
        )

    return smoothed_frames


def _smoothed_ankle_speeds(
    ordered: List[PoseFrameMetrics],
    ankle_idx: int,
    conf_threshold: float,
    smooth_window: int,
) -> Tuple[Dict[int, float], float]:
    """Compute smoothed ankle speeds (px/s) using the same polynomial fitter as ball speed."""
    valid_frames = [fm for fm in ordered if fm.keypoints_conf[ankle_idx] >= conf_threshold]
    if len(valid_frames) < 2:
        return {}, 0.0

    ts = [fm.timestamp_sec for fm in valid_frames]
    xs = [float(fm.keypoints_xy[ankle_idx][0]) for fm in valid_frames]
    ys = [float(fm.keypoints_xy[ankle_idx][1]) for fm in valid_frames]
    speeds = smooth_trajectory_speeds(ts, xs, ys, window=smooth_window)

    speed_by_frame: Dict[int, float] = {}
    total_travel = 0.0
    for i, fm in enumerate(valid_frames):
        if i > 0:
            total_travel += float(math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]))
        if speeds[i] is not None:
            speed_by_frame[fm.frame_index] = float(speeds[i])
    return speed_by_frame, total_travel


def _find_launch_pose_frame(
    ordered: List[PoseFrameMetrics],
    launch_frame: Optional[int],
    launch_time_sec: Optional[float],
) -> Optional[PoseFrameMetrics]:
    """Locate the pose frame closest to ball launch (within 0.15 s or 5 frames)."""
    if not ordered or (launch_frame is None and launch_time_sec is None):
        return None
    if launch_frame is not None:
        nearest = min(ordered, key=lambda f: abs(f.frame_index - launch_frame))
        ok = (
            abs(nearest.timestamp_sec - launch_time_sec) <= 0.15
            if launch_time_sec is not None
            else abs(nearest.frame_index - launch_frame) <= 5
        )
        return nearest if ok else None
    nearest = min(ordered, key=lambda f: abs(f.timestamp_sec - float(launch_time_sec)))
    return nearest if abs(nearest.timestamp_sec - float(launch_time_sec)) <= 0.15 else None


def summarise_pose_sequence(
    raw_frames: List[PoseFrameMetrics],
    total_processed_frames: int,
    conf_threshold: float = 0.50,
    launch_frame: Optional[int] = None,
    launch_time_sec: Optional[float] = None,
    ball_pos_at_launch: Optional[Tuple[float, float]] = None,
    metrics_before_sec: float = 0.3,
    metrics_after_sec: float = 0.1,
    smooth_window: int = 5,
) -> PoseAnalysisSummary:
    """Apply 3-frame median smoothing, fix impact leg at launch, and compute kick-window metrics."""
    ordered_raw = sorted(raw_frames, key=lambda f: f.frame_index)
    ordered = apply_median_keypoint_smoothing(ordered_raw, conf_threshold=conf_threshold)

    la_idx = COCO_KEYPOINTS["left_ankle"]
    ra_idx = COCO_KEYPOINTS["right_ankle"]

    left_speed_map, left_travel_px = _smoothed_ankle_speeds(ordered, la_idx, conf_threshold, smooth_window)
    right_speed_map, right_travel_px = _smoothed_ankle_speeds(ordered, ra_idx, conf_threshold, smooth_window)

    frames_by_idx: Dict[int, PoseFrameMetrics] = {}
    for fm in ordered:
        fm._left_ankle_speed_px_s = left_speed_map.get(fm.frame_index)
        fm._right_ankle_speed_px_s = right_speed_map.get(fm.frame_index)
        frames_by_idx[fm.frame_index] = fm

    # Restrict torso/knee biomechanics aggregation to [launch - 0.3 s, launch + 0.1 s] when available
    if launch_time_sec is not None and ordered:
        t_lo = float(launch_time_sec) - max(0.0, float(metrics_before_sec))
        t_hi = float(launch_time_sec) + max(0.0, float(metrics_after_sec))
        metric_frames = [fm for fm in ordered if t_lo <= fm.timestamp_sec <= t_hi]
        if not metric_frames:
            metric_frames = ordered
    else:
        metric_frames = ordered

    torso_vals = [fm.torso_inclination_deg for fm in metric_frames if fm.torso_inclination_deg is not None]
    left_knees = [fm._left_knee_angle_deg for fm in metric_frames if fm._left_knee_angle_deg is not None]
    right_knees = [fm._right_knee_angle_deg for fm in metric_frames if fm._right_knee_angle_deg is not None]

    win_left_speeds = [fm._left_ankle_speed_px_s for fm in metric_frames if fm._left_ankle_speed_px_s is not None]
    win_right_speeds = [fm._right_ankle_speed_px_s for fm in metric_frames if fm._right_ankle_speed_px_s is not None]
    left_speeds = win_left_speeds if win_left_speeds else list(left_speed_map.values())
    right_speeds = win_right_speeds if win_right_speeds else list(right_speed_map.values())

    left_peak = max(left_speeds) if left_speeds else None
    right_peak = max(right_speeds) if right_speeds else None

    # Fixed impact-leg slot for the whole kick window (internal COCO slot only; never shown as L/R):
    # Primary: ankle nearest ball centre at the launch frame.
    # Fallback: higher smoothed peak ankle speed if launch frame or ball position unavailable.
    impact_slot: Optional[str] = None
    impact_leg_method = "peak_ankle_speed_fallback"
    launch_fm = _find_launch_pose_frame(ordered, launch_frame, launch_time_sec)

    if ball_pos_at_launch is not None and launch_fm is not None:
        l_ok = launch_fm.keypoints_conf[la_idx] >= conf_threshold
        r_ok = launch_fm.keypoints_conf[ra_idx] >= conf_threshold
        bx, by = float(ball_pos_at_launch[0]), float(ball_pos_at_launch[1])
        if l_ok and r_ok:
            dl = math.hypot(float(launch_fm.keypoints_xy[la_idx][0]) - bx, float(launch_fm.keypoints_xy[la_idx][1]) - by)
            dr = math.hypot(float(launch_fm.keypoints_xy[ra_idx][0]) - bx, float(launch_fm.keypoints_xy[ra_idx][1]) - by)
            if abs(dl - dr) > 1e-3:
                impact_slot = "left" if dl < dr else "right"
                impact_leg_method = "nearest_ankle_at_launch"
        elif l_ok:
            impact_slot = "left"
            impact_leg_method = "nearest_ankle_at_launch"
        elif r_ok:
            impact_slot = "right"
            impact_leg_method = "nearest_ankle_at_launch"

    if impact_slot is None:
        if left_peak is not None and right_peak is not None:
            if abs(left_peak - right_peak) > 1e-3:
                impact_slot = "left" if left_peak > right_peak else "right"
            elif left_travel_px != right_travel_px:
                impact_slot = "left" if left_travel_px > right_travel_px else "right"
        elif left_peak is not None:
            impact_slot = "left"
        elif right_peak is not None:
            impact_slot = "right"

    plant_slot = "right" if impact_slot == "left" else "left" if impact_slot == "right" else None

    impact_knees = left_knees if impact_slot == "left" else right_knees if impact_slot == "right" else []
    plant_knees = left_knees if plant_slot == "left" else right_knees if plant_slot == "right" else []
    impact_foot_peak = left_peak if impact_slot == "left" else right_peak if impact_slot == "right" else None
    impact_travel = left_travel_px if impact_slot == "left" else right_travel_px if impact_slot == "right" else None
    plant_shift = left_travel_px if plant_slot == "left" else right_travel_px if plant_slot == "right" else None

    # Compute IMPACT FOOT ANGLE (knee->ankle vector vs horizontal ground) at the launch frame
    impact_foot_angle: Optional[float] = None
    impact_foot_angle_frame: Optional[int] = None
    if impact_slot is not None and launch_fm is not None:
        k_idx = COCO_KEYPOINTS[f"{impact_slot}_knee"]
        a_idx = COCO_KEYPOINTS[f"{impact_slot}_ankle"]
        if (
            launch_fm.keypoints_conf[k_idx] >= conf_threshold
            and launch_fm.keypoints_conf[a_idx] >= conf_threshold
        ):
            impact_foot_angle = calculate_impact_foot_angle_deg(
                tuple(launch_fm.keypoints_xy[k_idx]),
                tuple(launch_fm.keypoints_xy[a_idx]),
            )
            impact_foot_angle_frame = launch_fm.frame_index

    return PoseAnalysisSummary(
        frames=frames_by_idx,
        detected_frames=len(ordered),
        total_processed_frames=total_processed_frames,
        mean_torso_inclination_deg=float(np.mean(torso_vals)) if torso_vals else None,
        max_torso_inclination_deg=float(np.max(torso_vals)) if torso_vals else None,
        impact_knee_min_deg=float(np.min(impact_knees)) if impact_knees else None,
        impact_knee_max_deg=float(np.max(impact_knees)) if impact_knees else None,
        plant_knee_mean_deg=float(np.mean(plant_knees)) if plant_knees else None,
        impact_foot_peak_speed_px_s=impact_foot_peak,
        impact_foot_angle_deg=impact_foot_angle,
        impact_foot_angle_frame=impact_foot_angle_frame,
        plant_foot_total_shift_px=plant_shift,
        impact_foot_total_travel_px=impact_travel,
        metrics_window_frames=len(metric_frames),
        impact_leg_method=impact_leg_method,
        _impact_leg_slot=impact_slot,
    )
