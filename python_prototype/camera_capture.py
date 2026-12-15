"""Stage 1: Live stationary single-camera input, background reader, and housekeeping.

Design principles:
- Live camera only (no file uploads): USB webcam, DroidCam/Iriun virtual camera,
  or IP Webcam HTTP/RTSP stream.
- Retries opening up to 3 times with explicit release between attempts, and fails
  with the exact message "Camera failed to open" if the device cannot be opened.
- Background reader thread continuously drains frames and keeps the latest frame
  so USB/IP buffers never build up lag.
- Best-effort camera control locks (auto-exposure, exposure, auto-WB, autofocus)
  wrapped in try/except so unsupported webcams never crash.
- Per-frame timestamps prefer valid, strictly monotonic CAP_PROP_POS_MSEC and
  fall back to time.perf_counter(), counting dropped and duplicated frames.
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple, Union
import json
import shutil
import threading
import time

import cv2
import numpy as np


@dataclass
class RecordingResult:
    video_path: Path
    timestamps_path: Path
    frame_count: int
    duration_sec: float
    measured_fps: float
    reported_fps: float
    width: int
    height: int
    timestamp_source: str = "perf_counter"  # "camera_pos_msec" or "perf_counter"
    dropped_frames: int = 0
    duplicated_frames: int = 0
    low_fps_warning: bool = False
    camera_settings: Dict[str, dict] = field(default_factory=dict)


def parse_camera_source(raw_source: str) -> Union[int, str]:
    """Convert numeric string ('0', '1') to int index; keep stream URLs as str."""
    cleaned = str(raw_source).strip()
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned


def _open_once(source: Union[int, str]) -> cv2.VideoCapture:
    if isinstance(source, int):
        # On Windows, CAP_DSHOW avoids slow MSMF startup on USB/DroidCam webcams
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
        return cap
    return cv2.VideoCapture(source)


def open_capture(
    source: Union[int, str],
    retries: int = 3,
    retry_delay_sec: float = 0.35,
) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture with up to `retries` attempts and explicit release."""
    attempts = max(1, int(retries))
    last_cap: Optional[cv2.VideoCapture] = None
    for attempt in range(attempts):
        if last_cap is not None:
            last_cap.release()
            last_cap = None
        cap = _open_once(source)
        if cap.isOpened():
            return cap
        last_cap = cap
        if attempt + 1 < attempts:
            cap.release()
            last_cap = None
            time.sleep(max(0.05, float(retry_delay_sec)))
    return last_cap if last_cap is not None else cv2.VideoCapture()


def list_working_cameras(max_index: int = 4) -> List[dict]:
    """Probe camera indices 0..max_index and return working camera descriptors."""
    working: List[dict] = []
    for idx in range(0, max_index + 1):
        cap = None
        try:
            cap = _open_once(idx)
            if not cap.isOpened():
                continue
            ok, frame = False, None
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    break
                time.sleep(0.03)
            if ok and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                working.append({"index": idx, "width": w, "height": h, "reported_fps": round(fps, 1)})
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()
    return working


def _try_set_prop(
    cap: cv2.VideoCapture,
    prop_name: str,
    requested_val: float,
) -> dict:
    """Best-effort cv2 property setter wrapped in try/except (never fatal)."""
    prop_id = getattr(cv2, prop_name, None)
    if prop_id is None:
        return {"supported": False, "accepted": False, "requested": requested_val, "actual": None}
    try:
        accepted = bool(cap.set(prop_id, requested_val))
        actual = cap.get(prop_id)
        return {
            "supported": True,
            "accepted": accepted,
            "requested": requested_val,
            "actual": round(float(actual), 3) if actual is not None else None,
        }
    except Exception:
        return {"supported": False, "accepted": False, "requested": requested_val, "actual": None}


def configure_camera(
    cap: cv2.VideoCapture,
    width: int = 1280,
    height: int = 720,
    target_fps: float = 60.0,
    target_exposure: float = -6.0,
    lock_controls: bool = True,
) -> Dict[str, dict]:
    """Request 1280x720 @ 60 fps and best-effort lock AE/AWB/AF + short exposure."""
    settings: Dict[str, dict] = {}
    settings["buffer_size"] = _try_set_prop(cap, "CAP_PROP_BUFFERSIZE", 1.0)
    if width > 0 and height > 0:
        settings["width"] = _try_set_prop(cap, "CAP_PROP_FRAME_WIDTH", float(width))
        settings["height"] = _try_set_prop(cap, "CAP_PROP_FRAME_HEIGHT", float(height))
    if target_fps > 0:
        settings["fps"] = _try_set_prop(cap, "CAP_PROP_FPS", float(target_fps))

    if lock_controls:
        # Best-effort locks to minimise motion blur and colour drift; never fatal
        settings["autofocus_off"] = _try_set_prop(cap, "CAP_PROP_AUTOFOCUS", 0.0)
        settings["auto_wb_off"] = _try_set_prop(cap, "CAP_PROP_AUTO_WB", 0.0)
        # DirectShow/V4L2 manual exposure mode is typically 0.25 or 1.0 depending on driver
        ae_res = _try_set_prop(cap, "CAP_PROP_AUTO_EXPOSURE", 0.25)
        if not ae_res["accepted"]:
            ae_res = _try_set_prop(cap, "CAP_PROP_AUTO_EXPOSURE", 1.0)
        settings["auto_exposure_manual"] = ae_res
        settings["short_exposure"] = _try_set_prop(cap, "CAP_PROP_EXPOSURE", float(target_exposure))

    return settings


def format_camera_settings_summary(settings: Dict[str, dict]) -> str:
    """Short human-readable report of which camera locks were accepted."""
    if not settings:
        return "No camera lock settings reported."
    labels = [
        ("autofocus_off", "AF lock"),
        ("auto_wb_off", "AWB lock"),
        ("auto_exposure_manual", "AE manual"),
        ("short_exposure", "Short exposure"),
    ]
    parts: List[str] = []
    for key, label in labels:
        info = settings.get(key)
        if not info:
            continue
        if info.get("accepted"):
            parts.append(f"{label}: accepted ({info.get('actual')})")
        else:
            parts.append(f"{label}: not supported")
    return " | ".join(parts) if parts else "Default camera settings active."


def test_camera_source(
    source: Union[int, str],
    width: int = 1280,
    height: int = 720,
    target_fps: float = 60.0,
    target_exposure: float = -6.0,
    retries: int = 3,
    retry_delay_sec: float = 0.35,
    min_recommended_fps: float = 25.0,
) -> dict:
    """Connectivity check returning actual resolution, FPS, lock report, and preview frame."""
    cap = open_capture(source, retries=retries, retry_delay_sec=retry_delay_sec)
    if not cap.isOpened():
        cap.release()
        return {"ok": False, "error": f"Camera failed to open (source: {source})"}

    settings = configure_camera(
        cap,
        width=width,
        height=height,
        target_fps=target_fps,
        target_exposure=target_exposure,
        lock_controls=True,
    )
    frame = None
    for _ in range(20):  # Some webcams need a few warm-up reads
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            break
        time.sleep(0.05)

    reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()

    if frame is None:
        return {
            "ok": False,
            "error": "Camera failed to open (connected, but no image came through)",
        }

    h, w = frame.shape[:2]
    low_fps_warning = reported_fps > 0.0 and reported_fps < min_recommended_fps
    return {
        "ok": True,
        "width": w,
        "height": h,
        "reported_fps": reported_fps,
        "low_fps_warning": low_fps_warning,
        "camera_settings": settings,
        "camera_settings_summary": format_camera_settings_summary(settings),
        "preview_frame_rgb": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
    }


def _frames_look_identical(a: np.ndarray, b: np.ndarray) -> bool:
    """Fast subsampled equality check to detect duplicated frames from virtual/IP streams."""
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(a[::32, ::32], b[::32, ::32]))


class _LatestFrameReader:
    """Background camera reader that drains cap.read() and retains only the latest frame."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._new_frame_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_perf_ts: float = 0.0
        self._latest_pos_msec: float = 0.0
        self._seq_id: int = 0
        self._read_errors: int = 0

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._new_frame_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def get_latest(
        self, last_seq_id: int, timeout_sec: float = 0.05
    ) -> Optional[Tuple[int, np.ndarray, float, float]]:
        """Wait briefly for a newer frame than `last_seq_id` and return it."""
        self._new_frame_event.wait(timeout=timeout_sec)
        with self._lock:
            if self._latest_frame is None or self._seq_id <= last_seq_id:
                self._new_frame_event.clear()
                return None
            frame = self._latest_frame
            perf_ts = self._latest_perf_ts
            pos_msec = self._latest_pos_msec
            seq = self._seq_id
            self._new_frame_event.clear()
            return seq, frame, perf_ts, pos_msec

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                self._read_errors += 1
                time.sleep(0.005)
                continue
            perf_ts = time.perf_counter()
            try:
                pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            except Exception:
                pos_msec = 0.0

            with self._lock:
                self._latest_frame = frame
                self._latest_perf_ts = perf_ts
                self._latest_pos_msec = pos_msec
                self._seq_id += 1
                self._new_frame_event.set()


class OperatorVideoRecorder:
    """Thread-safe operator-controlled single-kick recorder with latest-frame reader."""

    def __init__(
        self,
        output_dir: Path,
        target_fps: float = 60.0,
        width: int = 1280,
        height: int = 720,
        target_exposure: float = -6.0,
        retries: int = 3,
        retry_delay_sec: float = 0.35,
        min_recommended_fps: float = 25.0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.target_fps = float(target_fps)
        self.width = int(width)
        self.height = int(height)
        self.target_exposure = float(target_exposure)
        self.retries = int(retries)
        self.retry_delay_sec = float(retry_delay_sec)
        self.min_recommended_fps = float(min_recommended_fps)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_frame_rgb = None
        self._result: Optional[RecordingResult] = None
        self._error: Optional[str] = None
        self._is_recording = False
        self._last_settings: Dict[str, dict] = {}
        self._last_reported_fps: float = 0.0

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    @property
    def last_camera_settings(self) -> Dict[str, dict]:
        return dict(self._last_settings)

    @property
    def last_reported_fps(self) -> float:
        return self._last_reported_fps

    def get_latest_preview_rgb(self):
        with self._lock:
            return None if self._latest_frame_rgb is None else self._latest_frame_rgb.copy()

    def start(
        self,
        source: Union[int, str],
        session_prefix: str = "penalty",
        preroll_frames: Optional[List[Tuple[np.ndarray, float, float]]] = None,
    ) -> Dict[str, object]:
        if self._is_recording:
            raise RuntimeError("Recording is already active.")

        # Open synchronously with retries so failures immediately show "Camera failed to open".
        cap = open_capture(source, retries=self.retries, retry_delay_sec=self.retry_delay_sec)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("Camera failed to open")

        settings = configure_camera(
            cap,
            width=self.width,
            height=self.height,
            target_fps=self.target_fps,
            target_exposure=self.target_exposure,
            lock_controls=True,
        )
        self._last_settings = settings

        got_frame = False
        first_w, first_h = 0, 0
        for _ in range(20):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                got_frame = True
                first_h, first_w = frame.shape[:2]
                break
            time.sleep(0.05)
        if not got_frame:
            cap.release()
            raise RuntimeError("Camera failed to open (connected, but no image came through)")

        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._last_reported_fps = reported_fps

        self._stop_event.clear()
        self._result = None
        self._error = None
        timestamp_tag = time.strftime("%Y%m%d_%H%M%S")
        video_path = self.output_dir / f"{session_prefix}_{timestamp_tag}.mp4"
        timestamps_path = self.output_dir / f"{session_prefix}_{timestamp_tag}_timestamps.json"

        self._is_recording = True
        self._thread = threading.Thread(
            target=self._record_loop,
            args=(cap, video_path, timestamps_path, reported_fps, settings, preroll_frames),
            daemon=True,
        )
        self._thread.start()

        return {
            "width": first_w,
            "height": first_h,
            "reported_fps": reported_fps,
            "low_fps_warning": reported_fps > 0.0 and reported_fps < self.min_recommended_fps,
            "camera_settings": settings,
            "camera_settings_summary": format_camera_settings_summary(settings),
        }

    def stop(self) -> RecordingResult:
        if not self._is_recording and self._result is not None:
            return self._result
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self._is_recording = False
        if self._error:
            raise RuntimeError(self._error)
        if self._result is None:
            raise RuntimeError("Recording stopped without capturing any frames.")
        return self._result

    def _record_loop(
        self,
        cap: cv2.VideoCapture,
        video_path: Path,
        timestamps_path: Path,
        reported_fps: float,
        settings: Dict[str, dict],
        preroll_frames: Optional[List[Tuple[np.ndarray, float, float]]] = None,
    ) -> None:
        reader = _LatestFrameReader(cap)
        reader.start()

        writer = None
        perf_timestamps: List[float] = []
        pos_msec_raw: List[float] = []
        last_seq_id = 0
        dropped_frames = 0
        duplicated_frames = 0
        prev_written_frame: Optional[np.ndarray] = None
        width, height = 0, 0

        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer_fps = reported_fps if 5.0 <= reported_fps <= 120.0 else min(self.target_fps, 60.0)

            # Write any pre-roll frames first so late Start / auto-start still captures the kick
            if preroll_frames:
                for p_frame, p_ts, p_pos in preroll_frames:
                    if p_frame is None or p_frame.size == 0:
                        continue
                    if writer is None:
                        height, width = p_frame.shape[:2]
                        writer = cv2.VideoWriter(str(video_path), fourcc, writer_fps, (width, height))
                        if not writer.isOpened():
                            self._error = f"Failed to initialise VideoWriter at {video_path}"
                            break
                    if p_frame.shape[1] == width and p_frame.shape[0] == height:
                        writer.write(p_frame)
                        perf_timestamps.append(float(p_ts))
                        pos_msec_raw.append(float(p_pos))
                        prev_written_frame = p_frame

            while not self._stop_event.is_set():
                item = reader.get_latest(last_seq_id, timeout_sec=0.05)
                if item is None:
                    continue
                seq_id, frame, perf_ts, pos_msec = item

                if last_seq_id > 0 and seq_id > last_seq_id + 1:
                    dropped_frames += seq_id - last_seq_id - 1
                last_seq_id = seq_id

                if prev_written_frame is not None and _frames_look_identical(frame, prev_written_frame):
                    duplicated_frames += 1

                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(video_path), fourcc, writer_fps, (width, height))
                    if not writer.isOpened():
                        self._error = f"Failed to initialise VideoWriter at {video_path}"
                        break

                writer.write(frame)
                perf_timestamps.append(perf_ts)
                pos_msec_raw.append(pos_msec)
                prev_written_frame = frame

                with self._lock:
                    self._latest_frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if perf_timestamps and writer is not None:
                timestamps_sec, ts_source = _select_best_timestamps(pos_msec_raw, perf_timestamps)
                duration = max(timestamps_sec[-1], 1e-6)
                measured_fps = (
                    (len(timestamps_sec) - 1) / duration
                    if len(timestamps_sec) > 1
                    else writer_fps
                )
                low_fps = measured_fps < self.min_recommended_fps or (
                    reported_fps > 0.0 and reported_fps < self.min_recommended_fps
                )

                with open(timestamps_path, "w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "frame_timestamps_sec": timestamps_sec,
                            "timestamp_source": ts_source,
                            "measured_fps": round(measured_fps, 3),
                            "reported_fps": round(reported_fps, 3),
                            "dropped_frames": dropped_frames,
                            "duplicated_frames": duplicated_frames,
                            "width": width,
                            "height": height,
                            "camera_settings": settings,
                        },
                        fh,
                        indent=2,
                    )
                self._result = RecordingResult(
                    video_path=video_path,
                    timestamps_path=timestamps_path,
                    frame_count=len(timestamps_sec),
                    duration_sec=duration,
                    measured_fps=measured_fps,
                    reported_fps=reported_fps,
                    width=width,
                    height=height,
                    timestamp_source=ts_source,
                    dropped_frames=dropped_frames,
                    duplicated_frames=duplicated_frames,
                    low_fps_warning=low_fps,
                    camera_settings=settings,
                )
            elif not self._error:
                self._error = "No frames were captured before stop was requested."
        finally:
            reader.stop()
            if writer is not None:
                writer.release()
            cap.release()
            self._is_recording = False


def _select_best_timestamps(
    pos_msec_raw: List[float],
    perf_timestamps: List[float],
) -> Tuple[List[float], str]:
    """Use CAP_PROP_POS_MSEC if valid and strictly monotonic, else perf_counter."""
    if len(pos_msec_raw) >= 2:
        all_positive = all(v > 0.0 for v in pos_msec_raw)
        strictly_monotonic = all(
            pos_msec_raw[i] > pos_msec_raw[i - 1] for i in range(1, len(pos_msec_raw))
        )
        if all_positive and strictly_monotonic:
            t0_ms = pos_msec_raw[0]
            return [round((v - t0_ms) / 1000.0, 6) for v in pos_msec_raw], "camera_pos_msec"

    t0 = perf_timestamps[0]
    return [round(v - t0, 6) for v in perf_timestamps], "perf_counter"


def load_frame_timestamps(timestamps_path: Optional[Path]) -> Optional[List[float]]:
    """Load real per-frame timestamps if a sidecar JSON exists."""
    if timestamps_path is None or not Path(timestamps_path).exists():
        return None
    with open(timestamps_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    ts = payload.get("frame_timestamps_sec")
    return [float(x) for x in ts] if isinstance(ts, list) else None


def get_free_disk_space_gb(path: Path) -> float:
    """Return free disk space in gigabytes for the drive containing `path`."""
    target = Path(path)
    if not target.exists():
        target = target.parent if target.parent.exists() else Path(".")
    usage = shutil.disk_usage(str(target))
    return float(usage.free) / (1024.0 ** 3)


def _session_key_for_file(file_path: Path) -> str:
    stem = file_path.stem
    if "_snap_" in stem:
        stem = stem.split("_snap_", 1)[0]
    for suffix in ("_timestamps", "_annotated", "_tmp_mp4v"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def cleanup_old_sessions(output_dir: Path, keep_last: int = 20) -> int:
    """Keep only the newest `keep_last` recording sessions in `output_dir`; delete older clips & snapshots."""
    out = Path(output_dir)
    if not out.exists() or keep_last < 1:
        return 0

    groups: Dict[str, List[Path]] = {}
    for entry in out.iterdir():
        if not entry.is_file():
            continue
        if entry.name == "session_calibration.json":
            continue
        if entry.suffix.lower() not in (".mp4", ".json", ".jpg", ".jpeg"):
            continue
        key = _session_key_for_file(entry)
        groups.setdefault(key, []).append(entry)

    if len(groups) <= keep_last:
        return 0

    ordered_keys = sorted(
        groups.keys(),
        key=lambda k: max(p.stat().st_mtime for p in groups[k]),
        reverse=True,
    )
    deleted_files = 0
    for old_key in ordered_keys[keep_last:]:
        for fp in groups[old_key]:
            try:
                fp.unlink(missing_ok=True)
                deleted_files += 1
            except OSError:
                pass
    return deleted_files


class LiveCameraBuffer:
    """Continuous background camera stream with pre-roll ring buffer and auto-reconnect.

    Used during WAITING / ARMED states to feed live preview, camera-shift checks,
    auto-start detection, and a 1-2 s pre-roll buffer without holding the GIL.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        target_fps: float = 60.0,
        target_exposure: float = -6.0,
        preroll_seconds: float = 1.5,
        stall_timeout_sec: float = 2.0,
        reconnect_interval_sec: float = 2.0,
        max_preroll_frames: int = 120,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.target_fps = float(target_fps)
        self.target_exposure = float(target_exposure)
        self.preroll_seconds = float(preroll_seconds)
        self.stall_timeout_sec = float(stall_timeout_sec)
        self.reconnect_interval_sec = float(reconnect_interval_sec)
        self.max_preroll_frames = int(max_preroll_frames)

        maxlen = max(15, min(self.max_preroll_frames, int(round(self.preroll_seconds * min(self.target_fps, 60.0)))))
        self._preroll: Deque[Tuple[np.ndarray, float, float]] = deque(maxlen=maxlen)
        self._ts_window: Deque[float] = deque(maxlen=60)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._source: Optional[Union[int, str]] = None
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._alive: bool = False
        self._reconnecting: bool = False
        self._reconnected_flag: bool = False
        self._last_error: Optional[str] = None

    def start(self, source: Union[int, str]) -> None:
        self.stop()
        self._source = source
        self._stop_event.clear()
        self._reconnected_flag = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self._alive = False

    def pause_for_recording(self) -> List[Tuple[np.ndarray, float, float]]:
        """Return a copy of recent pre-roll frames and stop grabbing so recorder can own the device."""
        frames = self.get_preroll_frames()
        self.stop()
        return frames

    def get_preroll_frames(self) -> List[Tuple[np.ndarray, float, float]]:
        with self._lock:
            now = time.perf_counter()
            cutoff = now - self.preroll_seconds
            return [(f.copy(), ts, pos) for (f, ts, pos) in self._preroll if ts >= cutoff]

    def get_latest_bgr(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest_bgr is None else self._latest_bgr.copy()

    def consume_reconnected_flag(self) -> bool:
        with self._lock:
            flag = self._reconnected_flag
            self._reconnected_flag = False
            return flag

    @property
    def is_alive(self) -> bool:
        if not self._alive:
            return False
        return (time.perf_counter() - self._latest_ts) <= self.stall_timeout_sec

    @property
    def is_reconnecting(self) -> bool:
        return self._reconnecting

    @property
    def live_fps(self) -> float:
        with self._lock:
            if len(self._ts_window) < 2:
                return 0.0
            span = self._ts_window[-1] - self._ts_window[0]
            return (len(self._ts_window) - 1) / span if span > 1e-4 else 0.0

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def _run(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        consecutive_fails = 0
        had_connection = False
        while not self._stop_event.is_set():
            if cap is None or not cap.isOpened():
                self._alive = False
                self._reconnecting = True
                try:
                    cap = open_capture(self._source, retries=1, retry_delay_sec=0.1)
                    if cap.isOpened():
                        configure_camera(
                            cap,
                            width=self.width,
                            height=self.height,
                            target_fps=self.target_fps,
                            target_exposure=self.target_exposure,
                            lock_controls=True,
                        )
                        self._reconnecting = False
                        self._last_error = None
                        consecutive_fails = 0
                        if had_connection:
                            with self._lock:
                                self._reconnected_flag = True
                        had_connection = True
                    else:
                        cap.release()
                        cap = None
                        self._last_error = "Camera failed to open"
                        time.sleep(self.reconnect_interval_sec)
                        continue
                except Exception as exc:
                    self._last_error = str(exc)
                    time.sleep(self.reconnect_interval_sec)
                    continue

            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                consecutive_fails += 1
                if consecutive_fails >= 15:
                    cap.release()
                    cap = None
                    self._alive = False
                    self._last_error = "Camera stream stalled"
                else:
                    time.sleep(0.01)
                continue

            consecutive_fails = 0
            now = time.perf_counter()
            try:
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            except Exception:
                pos_msec = 0.0

            with self._lock:
                self._latest_bgr = frame
                self._latest_ts = now
                self._alive = True
                self._reconnecting = False
                self._preroll.append((frame, now, pos_msec))
                self._ts_window.append(now)

        if cap is not None:
            cap.release()
