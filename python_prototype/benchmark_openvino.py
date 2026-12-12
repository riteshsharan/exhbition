"""Stage 8: Empirical CPU & OpenVINO benchmark script for Intel Core i3-1215U.

Benchmarks the two components actually used in Beta v2:
1. Click-to-select OpenCV ball tracker (ball_tracker.py) — pure CPU, no neural net.
2. YOLOv8n-Pose (PyTorch CPU vs optional OpenVINO IR export) across 640 / 480 / 320.

Usage:
    python benchmark_openvino.py --video session_outputs/penalty_clip.mp4 --frames 60
    python benchmark_openvino.py --video session_outputs/penalty_clip.mp4 --frames 60 --export-openvino
"""

import argparse
import gc
import os
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import psutil
from ultralytics import YOLO

from ball_tracker import ClickedBallTracker, create_ball_seed


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _load_sample_frames(video_path: Path, max_frames: int) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    if video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
        cap.release()
    if not frames:
        print("[Info] No sample clip found — using synthetic 1280x720 frames for timing only.")
        rng = np.random.default_rng(42)
        frames = [rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8) for _ in range(max_frames)]
        cv2.circle(frames[0], (640, 360), 18, (245, 245, 245), -1)
    return frames


def benchmark_ball_tracker(frames: List[np.ndarray]) -> dict:
    gc.collect()
    mem_before = _rss_mb()
    h, w = frames[0].shape[:2]
    seed, _ = create_ball_seed(frames[0], (w / 2.0, h / 2.0), radius_override=18.0)
    tracker = ClickedBallTracker(seed, w, h)

    t0 = time.perf_counter()
    for i, frame in enumerate(frames):
        tracker.update(frame, i, i / 30.0)
    elapsed = time.perf_counter() - t0
    mem_after = _rss_mb()

    fps = len(frames) / max(elapsed, 1e-6)
    return {
        "label": "OpenCV:ball_tracker.py",
        "imgsz": w,
        "frames": len(frames),
        "mean_ms": round((elapsed / len(frames)) * 1000.0, 1),
        "fps": round(fps, 2),
        "rss_mb": round(mem_after, 1),
        "rss_delta_mb": round(mem_after - mem_before, 1),
    }


def benchmark_model(model_source: str, label: str, frames: List[np.ndarray], imgsz: int) -> dict:
    gc.collect()
    mem_before = _rss_mb()
    model = YOLO(model_source)

    for _ in range(min(3, len(frames))):
        model.predict(frames[0], imgsz=imgsz, device="cpu", verbose=False)

    t0 = time.perf_counter()
    for frame in frames:
        model.predict(frame, imgsz=imgsz, device="cpu", verbose=False)
    elapsed = time.perf_counter() - t0
    mem_after = _rss_mb()

    del model
    gc.collect()

    fps = len(frames) / max(elapsed, 1e-6)
    return {
        "label": label,
        "imgsz": imgsz,
        "frames": len(frames),
        "mean_ms": round((elapsed / len(frames)) * 1000.0, 1),
        "fps": round(fps, 2),
        "rss_mb": round(mem_after, 1),
        "rss_delta_mb": round(mem_after - mem_before, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Click Ball Tracker & YOLOv8n-Pose CPU vs OpenVINO")
    parser.add_argument("--video", type=str, default="session_outputs/sample_penalty.mp4", help="Recorded clip")
    parser.add_argument("--frames", type=int, default=45, help="Number of frames to time")
    parser.add_argument("--export-openvino", action="store_true", help="Export and benchmark OpenVINO IR")
    args = parser.parse_args()

    frames = _load_sample_frames(Path(args.video), args.frames)
    results = [benchmark_ball_tracker(frames)]

    model_pt = "yolov8n-pose.pt"
    for imgsz in [640, 480, 320]:
        print(f"Benchmarking PyTorch CPU | {model_pt} | imgsz={imgsz}...")
        results.append(benchmark_model(model_pt, f"PyTorch:{model_pt}", frames, imgsz))

    if args.export_openvino:
        for imgsz in [640, 480, 320]:
            print(f"Exporting & benchmarking OpenVINO | {model_pt} | imgsz={imgsz}...")
            exported = YOLO(model_pt).export(format="openvino", imgsz=imgsz)
            results.append(benchmark_model(str(exported), f"OpenVINO:{model_pt}", frames, imgsz))

    print("\n=== Measured Intel CPU Benchmark Results ===")
    print(f"{'Module & Runtime':<28} {'size':>6} {'ms/frame':>10} {'FPS':>8} {'RSS (MB)':>10}")
    print("-" * 68)
    for row in results:
        print(
            f"{row['label']:<28} {row['imgsz']:>6} {row['mean_ms']:>10.1f} "
            f"{row['fps']:>8.2f} {row['rss_mb']:>10.1f}"
        )


if __name__ == "__main__":
    main()
