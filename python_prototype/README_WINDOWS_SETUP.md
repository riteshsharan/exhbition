# Football Penalty Kick Booth (`penalty_booth.py`) — Windows 11 Setup Guide

Target Hardware: **Intel Core i3-1215U (6C/8T) · 8 GB RAM · Intel UHD Graphics · Windows 11 (CPU-only)**  
Active Program: **`penalty_booth.py`** (single-file OpenCV + NumPy, stationary side camera, live feed only, no uploads)

## Quick Start (`penalty_booth.py`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install opencv-contrib-python numpy
python penalty_booth.py --selftest
python penalty_booth.py --camera 0 --goal-width 2.0
```

- **Two-post goal setup**: Click **left post, then right post (at the same height)** on the live camera frame.
- **`--goal-width`**: Real distance in metres between the two posts (default `2.0`).
- **Outcomes & placement**: Visitor-facing outcomes are strictly **GOAL**, **WIDE**, and **MISS**. GOAL placement labels are **Left corner**, **Centre**, or **Right corner** (thresholds live in `CONFIG`).
- **Result screen**: Displays score (`0–100`) with **Result / Power / Placement** sub-scores underneath, speed + speed-band word (`Gentle` / `Solid` / `Powerful` / `Rocket`), outcome-based rank title (`SO CLOSE` on WIDE, `TRY AGAIN` on MISS), one coaching tip line, and optional daily rank (`#N of M today` on GOAL only when `CONFIG["SHOW_RANK_TODAY"] = True`).
- **Keys**: `SPACE` arm kick, `N` next visitor, `B` redo ball, `G` redo goal, `D` toggle debug overlay, `Q` quit.

---

## Legacy Multi-Module Gradio Pipeline (`app.py`) — Reference Notes

Scope: **Football (soccer) penalties only · Single stationary camera · Live recording only (no file uploads) · Click-to-select ball tracking**

---

## 1. Python Environment Setup (Windows 11 PowerShell)

1. Install **Python 3.10 or 3.11 (64-bit)** from `python.org` (check *"Add python.exe to PATH"*).
2. Open PowerShell inside this folder and create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

3. Install **CPU-only PyTorch first** (saves ~1.5–2.5 GB RAM/disk over CUDA builds on an 8 GB laptop):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

4. Install the minimal project dependencies:

```powershell
pip install -r requirements.txt
```

---

## 2. Pre-downloading the Pose Model (Required for Offline Exhibition)

Ball tracking runs in pure OpenCV (`ball_tracker.py`), so you only need **one** local weight file (`yolov8n-pose.pt`, ~6.5 MB). Download it while online before going to the exhibition hall:

```powershell
python -c "from ultralytics import YOLO; YOLO('yolov8n-pose.pt'); print('Pose model ready!')"
```

Confirm `yolov8n-pose.pt`, free disk space, and camera connectivity by running the startup preflight check:

```powershell
python preflight.py --camera 0
```

---

## 3. Exhibition Booth Hardware & Environment Checklist

### Laptop Power Plan (Critical for ~15 s CPU Analysis)
- Keep the laptop **plugged into AC power** throughout the exhibition.
- In Windows 11 go to **Settings → System → Power & battery → Power mode** and select **Best performance** (battery-saver or balanced mode throttles the i3-1215U and doubles YOLO analysis time).
- Close heavy background apps (extra browser tabs, Windows Update, OneDrive sync) to keep 8 GB RAM clear.

### Stationary Camera & Phone Setup
Mount your smartphone or USB webcam on a rigid tripod so it never moves during a kick (MOG2 motion tracking requires a stationary background):

| Connection Method | Camera Source Value in `app.py` | Notes |
| :--- | :--- | :--- |
| **DroidCam / Iriun Webcam (USB)** *(Recommended)* | `1` (or `0`, use **Scan Cameras (0-4)**) | Zero Wi-Fi congestion; steady FPS; opens via DirectShow. |
| **IP Webcam (Android) / RTSP** | `http://<phone-ip>:8080/video` | Use a dedicated phone hotspot rather than hall Wi-Fi. |

- **Lock the smartphone screen awake**: Plug the phone into USB power, enable **Developer Options → Stay awake** (or set screen timeout to *Never*), and reduce screen brightness slightly to prevent thermal throttling.
- The app requests **1280×720 @ 60 FPS** and attempts to lock autofocus, auto-white-balance, and short exposure. If the camera delivers below **25 FPS**, a visible warning appears in the UI.
- If the camera cannot be reached, the app retries 3 times and reports **`Camera failed to open`**.

### Lighting & Ball Setup
- Use a **brightly coloured orange or yellow football** as planned so the click-to-select colour tracker separates the ball cleanly from the background.
- Keep lighting **bright and steady** (avoid flickering fluorescents, moving shadows, or aiming the camera straight into a bright window) so short exposure minimises motion blur without triggering global lighting-shift flags (>40% foreground).

---

## 4. Running Automated Unit Tests (No Camera or GPU Needed)

```powershell
python -m unittest test_pipeline.py test_ball_tracker.py -v
```

---

## 5. Exhibition Operator Workflow (`python app.py`)

```powershell
python app.py
```

1. **Startup Preflight**: Check the terminal and top UI banner for `PASS` on local `yolov8n-pose.pt`, `Free disk space` (>= 2 GB), and `Camera`.
2. **Connect & Grab Frame**: Click **Scan Cameras (0-4)** if unsure of the index, enter the camera source, and click **Test Camera & Grab Frame**. Check actual FPS (>= 25 FPS) and accepted camera hardware locks.
3. **Click the Ball**: In **Click mode: Select ball**, click directly on the orange/yellow football inside the gridded camera frame and confirm the green circle hugs the ball.
4. **Calibrate Scale *(Optional but Recommended)***: Switch to **Calibrate length**, click two endpoints of a known physical distance in the kick plane (e.g. a 1 m floor strip or goalpost height), enter metres, and click **Apply Calibration**. If skipped, the app automatically falls back to the clicked ball's pixel diameter (`0.22 m`, size 5 football) and labels speeds as *approximate, ball-size scale*.
5. **Record One Kick**: Click **Start Recording** (~1 second before the kick so MOG2 settles), let the visitor take **one** penalty kick, then click **Stop Recording**.
6. **Analyse (~10–15 s on i3)**: Click **Analyse Penalty Kick**. The progress bar shows each stage and elapsed time:
   - Ball tracking on every frame (detects kick launch automatically).
   - YOLOv8n-Pose (`imgsz=480`) **only inside the kick window** (`-0.7 s` to `+0.5 s` around launch).
   - Smoothed ball & impact-leg ankle speeds, kick sub-window posture (`-0.3 s` to `+0.1 s`), **Impact Foot Angle** (shank-angle proxy at launch), and provisional scorecard (`Low confidence` if < 5 in-flight ball frames).
   - Saves up to **3 annotated JPEG snapshots** (launch, peak speed, window end) for instant display in the UI. Older raw clips and snapshots beyond the last 20 sessions are cleaned up automatically.
7. **Next Visitor**: Click **Reset for Next Visitor** (keeps ball selection and calibration intact).

---

## 6. Stage 8 CPU & OpenVINO Benchmark

```powershell
pip install openvino
python benchmark_openvino.py --video session_outputs/your_recorded_clip.mp4 --frames 45 --export-openvino
```
