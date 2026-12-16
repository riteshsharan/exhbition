"""Standalone Step 2 environment & hardware verification script.

Does NOT import or modify the main app. Verifies:
1. Python, ultralytics, torch, gradio, opencv (cv2), and numpy versions.
2. Loading yolov8n-pose.pt (auto-downloading if missing) and running one CPU
   inference on a blank 640x480 frame.
3. Probing OpenCV camera indexes 0-3, grabbing one frame, and reporting
   resolution and working indexes.
4. Printing PASS or FAIL per check with a one-line fix for every FAIL.

Run from python_prototype/:
    python check_setup.py
"""

from __future__ import annotations

from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


MODEL_FILENAME = "yolov8n-pose.pt"


def _ver_tuple(ver_str: str) -> Tuple[int, ...]:
    parts: List[int] = []
    for token in ver_str.split("."):
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            parts.append(int(digits))
        else:
            break
    return tuple(parts)


def check_versions() -> Tuple[bool, str, Dict[str, str]]:
    """Print and verify python, ultralytics, torch, gradio, opencv, and numpy versions."""
    py_ver = platform.python_version()
    versions: Dict[str, str] = {"python": py_ver}
    missing: List[str] = []

    modules = [
        ("ultralytics", "ultralytics"),
        ("torch", "torch"),
        ("gradio", "gradio"),
        ("opencv", "cv2"),
        ("numpy", "numpy"),
    ]
    for label, mod_name in modules:
        try:
            mod = __import__(mod_name)
            versions[label] = str(getattr(mod, "__version__", "unknown"))
        except Exception as exc:
            versions[label] = f"MISSING ({exc})"
            missing.append(label)

    print("=== 1. Package Versions ===")
    for key in ("python", "ultralytics", "torch", "gradio", "opencv", "numpy"):
        print(f"  {key:<12}: {versions[key]}")

    if missing:
        fix = (
            "Activate .venv and run: pip install torch torchvision --index-url "
            "https://download.pytorch.org/whl/cpu; pip install -r requirements.txt"
        )
        return False, fix, versions

    np_ver = versions["numpy"]
    if _ver_tuple(np_ver)[:1] >= (2,):
        fix = 'Downgrade NumPy to satisfy requirements.txt pin (<2.0): pip install "numpy>=1.26.0,<2.0.0"'
        return False, fix, versions

    return True, "", versions


def check_pose_inference(model_path: Path) -> Tuple[bool, str]:
    """Load yolov8n-pose.pt (auto-download if missing) and run one CPU inference on 640x480."""
    print("\n=== 2. YOLOv8n-Pose CPU Inference (640x480) ===")
    try:
        import numpy as np
        from ultralytics import YOLO
    except Exception as exc:
        return (
            False,
            f"Install ultralytics and numpy inside .venv: pip install ultralytics \"numpy>=1.26.0,<2.0.0\" ({exc})",
        )

    try:
        t0 = time.perf_counter()
        target_arg = str(model_path) if model_path.is_file() else MODEL_FILENAME
        model = YOLO(target_arg)

        # If YOLO downloaded yolov8n-pose.pt into cwd and script lives elsewhere, copy/keep locally too
        cwd_model = Path.cwd() / MODEL_FILENAME
        if not model_path.is_file() and cwd_model.is_file() and cwd_model.resolve() != model_path.resolve():
            try:
                model_path.write_bytes(cwd_model.read_bytes())
            except Exception:
                pass

        blank_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        results = model.predict(source=blank_bgr, imgsz=320, device="cpu", verbose=False)
        elapsed = time.perf_counter() - t0
        n_res = len(results) if results is not None else 0
        print(f"  Model path  : {model_path if model_path.is_file() else target_arg}")
        print(f"  Frame size  : 640x480 (blank BGR, CPU inference imgsz=320)")
        print(f"  Results len : {n_res} ({elapsed:.2f} s)")
        return True, ""
    except Exception as exc:
        return (
            False,
            f"Ensure internet access once to download {MODEL_FILENAME} and verify CPU torch: "
            f"python -c \"from ultralytics import YOLO; YOLO('{MODEL_FILENAME}')\" ({exc})",
        )


def _open_camera_index(index: int) -> Any:
    import cv2

    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def check_cameras(max_index: int = 3) -> Tuple[bool, str, List[Dict[str, Any]]]:
    """Try OpenCV camera indexes 0-3, grab one frame, print resolution and working indexes."""
    print(f"\n=== 3. OpenCV Camera Probe (indexes 0-{max_index}) ===")
    try:
        import cv2  # noqa: F401
    except Exception as exc:
        return False, f"Install opencv-python inside .venv: pip install \"opencv-python>=4.9.0,<5.0.0\" ({exc})", []

    working: List[Dict[str, Any]] = []
    for idx in range(0, max_index + 1):
        cap = None
        try:
            cap = _open_camera_index(idx)
            if not cap.isOpened():
                print(f"  Index {idx}: not available")
                continue
            ok, frame = False, None
            for _ in range(8):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    break
                time.sleep(0.05)
            if ok and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                working.append({"index": idx, "width": w, "height": h})
                print(f"  Index {idx}: OK ({w}x{h})")
            else:
                print(f"  Index {idx}: opened, but failed to deliver a frame")
        except Exception as exc:
            print(f"  Index {idx}: error ({exc})")
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    working_indexes = [c["index"] for c in working]
    print(f"  Working indexes: {working_indexes}")
    if working:
        return True, "", working
    return (
        False,
        "Attach webcam or start DroidCam/Iriun, close apps blocking camera access, and grant Windows Camera permission.",
        working,
    )


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    model_path = script_dir / MODEL_FILENAME

    ver_ok, ver_fix, _ = check_versions()
    pose_ok, pose_fix = check_pose_inference(model_path) if ver_ok else (
        False,
        "Fix missing/incompatible packages in Check 1 first, then rerun check_setup.py.",
    )
    cam_ok, cam_fix, _ = check_cameras(max_index=3)

    checks: List[Tuple[str, bool, str]] = [
        ("1. Package versions", ver_ok, ver_fix),
        ("2. YOLOv8n-Pose CPU inference (640x480)", pose_ok, pose_fix),
        ("3. Camera probe (indexes 0-3)", cam_ok, cam_fix),
    ]

    print("\n=== Setup Check Summary ===")
    for name, passed, fix in checks:
        tag = "PASS" if passed else "FAIL"
        print(f"  [{tag}] {name}")
        if not passed and fix:
            print(f"         Fix: {fix}")

    software_ok = ver_ok and pose_ok
    if software_ok and cam_ok:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
