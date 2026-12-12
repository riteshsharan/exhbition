"""Startup preflight self-check for offline exhibition readiness.

Verifies before visitors arrive:
1. Local YOLOv8n-Pose weight file exists on disk (no runtime downloads).
2. Sufficient free disk space (>= 2 GB by default) for session_outputs.
3. Stationary live camera opens and delivers frames ("Camera failed to open" if not).

(No ffmpeg check — no video replay or H.264 encoding is used.)

Usage:
    python preflight.py
    python preflight.py --camera 1
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union
import argparse

from camera_capture import get_free_disk_space_gb, parse_camera_source, test_camera_source
from config import AnalyserConfig


@dataclass
class PreflightItem:
    name: str
    passed: bool
    detail: str


@dataclass
class PreflightReport:
    items: List[PreflightItem] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(item.passed for item in self.items)


def run_preflight_checks(
    config: AnalyserConfig,
    camera_source: Optional[Union[int, str]] = None,
    check_camera: bool = True,
) -> PreflightReport:
    """Run startup checks without downloading any models or crashing on missing devices."""
    items: List[PreflightItem] = []

    # 1. Local YOLOv8n-Pose weights exist (offline requirement)
    model_path = Path(config.pose_model_path)
    if model_path.is_file() and model_path.stat().st_size > 0:
        size_mb = model_path.stat().st_size / (1024 * 1024)
        items.append(
            PreflightItem(
                name="Pose model (local)",
                passed=True,
                detail=f"Found {model_path} ({size_mb:.1f} MB)",
            )
        )
    else:
        items.append(
            PreflightItem(
                name="Pose model (local)",
                passed=False,
                detail=(
                    f"Missing {model_path}. Pre-download while online with: "
                    "python -c \"from ultralytics import YOLO; YOLO('yolov8n-pose.pt')\""
                ),
            )
        )

    # 2. Free disk space check
    out_dir = config.ensure_output_dir()
    free_gb = get_free_disk_space_gb(out_dir)
    disk_ok = free_gb >= config.min_free_disk_gb
    items.append(
        PreflightItem(
            name="Free disk space",
            passed=disk_ok,
            detail=(
                f"{free_gb:.2f} GB free (threshold >= {config.min_free_disk_gb:.1f} GB)"
                if disk_ok
                else f"LOW DISK SPACE: {free_gb:.2f} GB free (under {config.min_free_disk_gb:.1f} GB)"
            ),
        )
    )

    # 3. Live camera connectivity check
    if check_camera:
        src = config.camera_source if camera_source is None else camera_source
        cam_res = test_camera_source(
            src,
            width=config.record_width,
            height=config.record_height,
            target_fps=config.record_target_fps,
            target_exposure=config.camera_target_exposure,
            retries=config.camera_open_retries,
            retry_delay_sec=config.camera_retry_delay_sec,
            min_recommended_fps=config.min_recommended_fps,
        )
        if cam_res["ok"]:
            fps_note = f"{cam_res['reported_fps']:.1f} FPS"
            if cam_res.get("low_fps_warning"):
                fps_note += f" (WARNING: below {config.min_recommended_fps:.0f} FPS)"
            items.append(
                PreflightItem(
                    name=f"Camera ({src})",
                    passed=True,
                    detail=f"Opened {cam_res['width']}x{cam_res['height']} @ {fps_note}",
                )
            )
        else:
            items.append(
                PreflightItem(
                    name=f"Camera ({src})",
                    passed=False,
                    detail=str(cam_res["error"]),
                )
            )

    return PreflightReport(items=items)


def print_preflight_report(report: PreflightReport) -> None:
    """Print a clean PASS/FAIL startup checklist to stdout."""
    print("\n=== Penalty Kick Analyser — Startup Preflight Check ===")
    for item in report.items:
        tag = "PASS" if item.passed else "FAIL"
        print(f"  [{tag}] {item.name:<20} : {item.detail}")
    overall = "ALL CHECKS PASSED" if report.all_passed else "ONE OR MORE CHECKS FAILED"
    print(f"=== Result: {overall} ===\n")


def format_preflight_markdown(report: PreflightReport) -> str:
    """Format the preflight check list for display inside the Gradio UI."""
    lines = ["**Startup Preflight Checks:**"]
    for item in report.items:
        tag = "PASS" if item.passed else "FAIL"
        lines.append(f"- `{tag}` **{item.name}**: {item.detail}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline exhibition startup preflight checks.")
    parser.add_argument("--camera", type=str, default=None, help="Camera index (e.g. 0) or IP stream URL")
    parser.add_argument("--skip-camera", action="store_true", help="Skip camera open check")
    args = parser.parse_args()

    cfg = AnalyserConfig()
    src = parse_camera_source(args.camera) if args.camera is not None else cfg.camera_source
    report = run_preflight_checks(cfg, camera_source=src, check_camera=not args.skip_camera)
    print_preflight_report(report)
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
