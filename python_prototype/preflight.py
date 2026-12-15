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
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import argparse
import re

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


def _requirements_pins_numpy_under_2(requirements_path: Path) -> bool:
    """Return True if requirements.txt pins numpy to <2.0."""
    if not requirements_path.is_file():
        return False
    for raw_line in requirements_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if re.match(r"^numpy\b", line, re.IGNORECASE) and re.search(r"<\s*2(\.0(\.0)?)?\b", line):
            return True
    return False


def _get_installed_version(dist_name: str, module_name: str) -> Optional[str]:
    """Read an installed package version via importlib.metadata without importing heavy modules."""
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        try:
            mod = __import__(module_name)
            return getattr(mod, "__version__", None)
        except Exception:
            return None


def _parse_major_version(ver: Optional[str]) -> Optional[int]:
    if not ver:
        return None
    m = re.match(r"^(\d+)", ver.strip())
    return int(m.group(1)) if m else None


def check_dependency_versions(
    requirements_path: Optional[Path] = None,
) -> Tuple[Dict[str, Optional[str]], List[PreflightItem]]:
    """Print numpy, opencv-python, and ultralytics versions and warn on NumPy >= 2.0 mismatch."""
    req_path = requirements_path or (Path(__file__).resolve().parent / "requirements.txt")
    pins_np_lt2 = _requirements_pins_numpy_under_2(req_path)

    packages = [
        ("numpy", "numpy"),
        ("opencv-python", "cv2"),
        ("ultralytics", "ultralytics"),
    ]
    versions: Dict[str, Optional[str]] = {}
    for dist_name, mod_name in packages:
        versions[dist_name] = _get_installed_version(dist_name, mod_name)

    ver_summary = ", ".join(
        f"{name}={ver or 'not installed'}" for name, ver in versions.items()
    )
    print(f"[Startup Versions] {ver_summary}")

    items: List[PreflightItem] = []
    np_ver = versions["numpy"]
    np_major = _parse_major_version(np_ver)
    numpy_conflict = np_major is not None and np_major >= 2 and pins_np_lt2
    if numpy_conflict:
        warn_msg = (
            f"WARNING: Installed numpy=={np_ver} (>= 2.0) conflicts with "
            f"{req_path.name} pin (<2.0). Downgrade with: "
            'pip install "numpy>=1.26.0,<2.0.0"'
        )
        print(warn_msg)
        items.append(
            PreflightItem(
                name="Dependency versions",
                passed=False,
                detail=f"{ver_summary} | {warn_msg}",
            )
        )
    else:
        missing = [name for name, ver in versions.items() if ver is None]
        if missing:
            items.append(
                PreflightItem(
                    name="Dependency versions",
                    passed=False,
                    detail=f"{ver_summary} (missing: {', '.join(missing)})",
                )
            )
        else:
            items.append(
                PreflightItem(
                    name="Dependency versions",
                    passed=True,
                    detail=ver_summary,
                )
            )
    return versions, items


def run_preflight_checks(
    config: AnalyserConfig,
    camera_source: Optional[Union[int, str]] = None,
    check_camera: bool = True,
) -> PreflightReport:
    """Run startup checks without downloading any models or crashing on missing devices."""
    items: List[PreflightItem] = []

    # 0. Dependency version check (numpy, opencv-python, ultralytics)
    _, dep_items = check_dependency_versions()
    items.extend(dep_items)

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
    from camera_capture import get_free_disk_space_gb, test_camera_source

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

    from camera_capture import parse_camera_source

    cfg = AnalyserConfig()
    src = parse_camera_source(args.camera) if args.camera is not None else cfg.camera_source
    report = run_preflight_checks(cfg, camera_source=src, check_camera=not args.skip_camera)
    print_preflight_report(report)
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
