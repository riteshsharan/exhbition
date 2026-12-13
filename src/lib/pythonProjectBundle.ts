import JSZip from 'jszip';
import type { PythonFileItem } from '../types/analysis';

import penaltyBoothPy from '../../python_prototype/penalty_booth.py?raw';
import requirementsTxt from '../../python_prototype/requirements.txt?raw';
import configPy from '../../python_prototype/config.py?raw';
import cameraCapturePy from '../../python_prototype/camera_capture.py?raw';
import ballTrackerPy from '../../python_prototype/ball_tracker.py?raw';
import ballDetectorPy from '../../python_prototype/ball_detector.py?raw';
import poseAnalyserPy from '../../python_prototype/pose_analyser.py?raw';
import calibrationPy from '../../python_prototype/calibration.py?raw';
import goalDetectorPy from '../../python_prototype/goal_detector.py?raw';
import scoringPy from '../../python_prototype/scoring.py?raw';
import videoProcessorPy from '../../python_prototype/video_processor.py?raw';
import preflightPy from '../../python_prototype/preflight.py?raw';
import sessionStatePy from '../../python_prototype/session_state.py?raw';
import appPy from '../../python_prototype/app.py?raw';
import benchmarkOpenvinoPy from '../../python_prototype/benchmark_openvino.py?raw';
import testBallTrackerPy from '../../python_prototype/test_ball_tracker.py?raw';
import testGoalDetectionPy from '../../python_prototype/test_goal_detection.py?raw';
import testPipelinePy from '../../python_prototype/test_pipeline.py?raw';
import testSessionStatePy from '../../python_prototype/test_session_state.py?raw';
import readmeSetupMd from '../../python_prototype/README_WINDOWS_SETUP.md?raw';

export const PYTHON_PROJECT_FILES: PythonFileItem[] = [
  {
    filename: 'penalty_booth.py',
    stage: 'Single-File · Side Camera',
    summary: 'Standalone OpenCV + NumPy side-camera penalty booth: 2-click goal segment (A-B), click/box ball tracker (CSRT/CamShift), cross-product crossing, 0-100 scoring, 6s hype overlay, CSV + snapshots, debug toggle (d), and --selftest.',
    language: 'python',
    content: penaltyBoothPy,
  },
  {
    filename: 'app.py',
    stage: 'Stage 7 · UI',
    summary: 'Live-only Gradio operator interface with startup preflight, camera scanner, click-to-select ball, 2-goalpost calibration (Goalpost 1 & Goalpost 2, optional goal height), Impact Foot Angle, and 3 key snapshots.',
    language: 'python',
    content: appPy,
  },
  {
    filename: 'goal_detector.py',
    stage: 'Stage 5B · Goal Detection',
    summary: 'Perspective-aware 2-goalpost calibration (3x3 homography), directed ground-line crossing, interior depth & net-capture checks, apparent ball-radius depth validation, and GOAL / NO_GOAL / UNCERTAIN verdicts.',
    language: 'python',
    content: goalDetectorPy,
  },
  {
    filename: 'preflight.py',
    stage: 'Startup Preflight',
    summary: 'Offline exhibition self-check verifying local yolov8n-pose.pt, camera connectivity, and free disk space.',
    language: 'python',
    content: preflightPy,
  },
  {
    filename: 'ball_tracker.py',
    stage: 'Stage 2 · Ball',
    summary: 'Click-to-select HSV colour + MOG2 tracker with camera shake guard, foot-overlap filter, blur-resistant apparent_radius_px estimation, and flight quality stats.',
    language: 'python',
    content: ballTrackerPy,
  },
  {
    filename: 'camera_capture.py',
    stage: 'Stage 1 · Live Camera',
    summary: 'Background latest-frame reader, 3-retry open ("Camera failed to open"), 60 FPS + AE/AWB/AF locks, POS_MSEC/perf_counter timestamps, and session/snapshot cleanup.',
    language: 'python',
    content: cameraCapturePy,
  },
  {
    filename: 'video_processor.py',
    stage: 'Stage 4 & 7',
    summary: 'Kick-window CPU pipeline: Pass 1 ball tracker -> Pass 2 YOLOv8n-Pose (imgsz=480, launch window only) -> perspective goal crossing evaluation -> up to 3 annotated JPEG snapshots with goalpost quad & crossing overlay.',
    language: 'python',
    content: videoProcessorPy,
  },
  {
    filename: 'pose_analyser.py',
    stage: 'Stage 3 · Pose',
    summary: 'YOLOv8n-Pose with ball-nearest kicker selection, 3-frame median smoothing, fixed impact leg at launch, Impact Foot Angle (shank proxy), and [-0.3s, +0.1s] biomechanics.',
    language: 'python',
    content: poseAnalyserPy,
  },
  {
    filename: 'ball_detector.py',
    stage: 'Kinematics',
    summary: 'BallFrameDetection with apparent_radius_px, short-window polynomial trajectory smoother, automatic kick-window detection, and low-confidence (<5 flight frames) peak speed reporting.',
    language: 'python',
    content: ballDetectorPy,
  },
  {
    filename: 'calibration.py',
    stage: 'Stage 5 · Scale',
    summary: 'Operator known-length calibration with automatic 0.22 m ball-diameter fallback scale (clearly labelled approximate).',
    language: 'python',
    content: calibrationPy,
  },
  {
    filename: 'goal_detector.py',
    stage: 'Goal Detection',
    summary: 'Perspective-aware 4-point goalpost calibration, planar homography, and multi-cue goal crossing detection.',
    language: 'python',
    content: goalDetectorPy,
  },
  {
    filename: 'scoring.py',
    stage: 'Stage 6 · Score',
    summary: 'Provisional Prototype Performance Index with metric-only Power scoring, optional Impact Foot Angle hook, and low-confidence flagging.',
    language: 'python',
    content: scoringPy,
  },
  {
    filename: 'config.py',
    stage: 'Shared Config',
    summary: 'Centralised live camera settings, kick-window bounds, imgsz=480 default, snapshot flag, and provisional targets.',
    language: 'python',
    content: configPy,
  },
  {
    filename: 'test_goal_detection.py',
    stage: 'Verification',
    summary: 'Unit test suite for perspective goalpost calibration, homography, ground/airborne goals, crossbar/wide/in-front rejections, and ambiguous monocular verdicts.',
    language: 'python',
    content: testGoalDetectionPy,
  },
  {
    filename: 'test_ball_tracker.py',
    stage: 'Verification',
    summary: 'Synthetic unit tests for ball tracking, camera shake guard, quality summary, and foot-overlap filtering.',
    language: 'python',
    content: testBallTrackerPy,
  },
  {
    filename: 'test_goal_detection.py',
    stage: 'Verification',
    summary: 'Validation tests for manual goalpost calibration, perspective homography, 2D overlap rejection, and goal crossing.',
    language: 'python',
    content: testGoalDetectionPy,
  },
  {
    filename: 'session_state.py',
    stage: 'Session Management',
    summary: 'Session-level vs individual-level calibration state helpers (retains reference object, known length, and Post 1/2 lengths; resets only Person and Ball centre).',
    language: 'python',
    content: sessionStatePy,
  },
  {
    filename: 'test_pipeline.py',
    stage: 'Verification',
    summary: 'Unit tests for kick window, polynomial smoothing, kicker selection, 3-frame median smoothing, fixed impact leg, Impact Foot Angle, ball-size fallback, and snapshot cleanup.',
    language: 'python',
    content: testPipelinePy,
  },
  {
    filename: 'test_session_state.py',
    stage: 'Verification',
    summary: 'Unit tests verifying session-level calibration retention and individual-level reset (Person and Ball centre).',
    language: 'python',
    content: testSessionStatePy,
  },
  {
    filename: 'benchmark_openvino.py',
    stage: 'Stage 8 · Benchmark',
    summary: 'Empirical benchmark comparing ball_tracker.py + YOLOv8n-Pose PyTorch CPU vs OpenVINO.',
    language: 'python',
    content: benchmarkOpenvinoPy,
  },
  {
    filename: 'requirements.txt',
    stage: 'Dependencies',
    summary: 'Minimal CPU-first Python dependencies for Windows 11 (8 GB RAM, no ffmpeg).',
    language: 'text',
    content: requirementsTxt,
  },
  {
    filename: 'README_WINDOWS_SETUP.md',
    stage: 'Setup & Testing',
    summary: 'Windows 11 setup, Best performance power plan, phone stay-awake & lighting tips, preflight checks, and tests.',
    language: 'markdown',
    content: readmeSetupMd,
  },
];

export async function downloadPythonProjectZip(): Promise<void> {
  const zip = new JSZip();
  const root = zip.folder('penalty_kick_analyser_v2');
  if (!root) return;

  for (const file of PYTHON_PROJECT_FILES) {
    root.file(file.filename, file.content);
  }

  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = 'penalty_kick_analyser_v2.zip';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
