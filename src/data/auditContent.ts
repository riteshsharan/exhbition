export interface AuditFinding {
  id: string;
  title: string;
  area: string;
  severity: 'Implemented' | 'Limitation' | 'Next Step';
  finding: string;
  remediation: string;
}

export interface CvRecommendation {
  component: string;
  option: string;
  fit: 'Best CPU Fit' | 'Strong Alternative' | 'Future Upgrade';
  whyItFits: string;
  tradeOff: string;
}

export interface UnresolvedDecision {
  topic: string;
  currentBetaDefault: string;
  alternatives: string[];
  developerAction: string;
}

export interface StageMilestone {
  stage: string;
  title: string;
  moduleFile: string;
  verificationGate: string;
}

export const V2_SCOPE_SUMMARY =
  'The active exhibition booth is penalty_booth.py (single-file OpenCV + NumPy on a stationary side camera, CPU-only Windows 11, Intel i3-1215U, 8 GB RAM). Operators click two points for the goal — left post, then right post (at the same height) — with --goal-width as the real distance in metres between posts. Visitor outcomes are strictly GOAL, WIDE, and MISS (no OVER), showing Result / Power / Placement sub-scores, speed-band words (Gentle / Solid / Powerful / Rocket), Left corner / Centre / Right corner placement, outcome-based rank titles, coaching tips, and optional daily rank.';

export const CV_RECOMMENDATIONS: CvRecommendation[] = [
  {
    component: 'Ball Tracking (Stationary Camera)',
    option: 'OpenCV Click-to-Select HSV + MOG2 + State Machine (Current v2)',
    fit: 'Best CPU Fit',
    whyItFits:
      'Runs in ~3–6 ms/frame on an Intel i3 CPU with near-zero extra RAM. Because the operator clicks the exact ball on a stationary camera, socks, pitch lines, and spectators are ignored without training a custom detector.',
    tradeOff:
      'Sensitive if lighting shifts suddenly (e.g. cloud cover outdoors) or if the ball blends into an identical-colour background.',
  },
  {
    component: 'Ball Tracking (Fast Blur Upgrade)',
    option: 'OpenCV Kalman Filter + 3-Frame Temporal Differencing (cv2.absdiff)',
    fit: 'Strong Alternative',
    whyItFits:
      'Even faster than MOG2 on fast kicks (80+ km/h) where motion blur stretches the ball into a streak; a 2D constant-acceleration Kalman filter predicts the ball through 2–3 occluded frames cleanly.',
    tradeOff:
      'Requires tuning a pixel-difference threshold and keeping the ball colour check from ball_tracker.py to reject moving boots.',
  },
  {
    component: 'Body Pose Estimation (CPU)',
    option: 'MediaPipe Pose Landmarker Lite (Python `mediapipe` / TFLite)',
    fit: 'Best CPU Fit',
    whyItFits:
      'Often 2–3× faster than PyTorch YOLOv8n-Pose on Intel i3 CPUs (~18–30 ms/frame vs ~60–110 ms/frame) with much lower RAM (~150 MB vs ~600 MB) and built-in temporal landmark smoothing for 33 body landmarks.',
    tradeOff:
      'Designed for 1 primary person in frame; can occasionally lock onto a bystander standing closer to the camera than the kicker.',
  },
  {
    component: 'Body Pose Estimation (Keep YOLO)',
    option: 'YOLOv8n-Pose Exported to Intel OpenVINO IR (FP16 / INT8)',
    fit: 'Strong Alternative',
    whyItFits:
      'Keeps your existing pose_analyser.py code and multi-person largest-box filter intact while typically doubling Intel 12th-gen i3 CPU throughput over raw PyTorch.',
    tradeOff:
      'Adds the `openvino` package; benchmark first with benchmark_openvino.py at imgsz=480 vs 320.',
  },
  {
    component: 'Body Pose Estimation (Ultra-Light ONNX)',
    option: 'MoveNet Lightning or RTMPose-Tiny via ONNX Runtime',
    fit: 'Future Upgrade',
    whyItFits:
      'Sub-15 ms CPU latency on Windows 11 with a tiny ONNX Runtime footprint (~80 MB RAM) and no PyTorch dependency at all.',
    tradeOff:
      'Requires an explicit person-crop step (or single-person framing) and manual ONNX pre/post-processing.',
  },
];

export const AUDIT_FINDINGS: AuditFinding[] = [
  {
    id: 'PB-01',
    title: 'Two-Post Goal Model & Visitor Result Breakdown (Active Booth)',
    area: 'penalty_booth.py · boothAnalysis.ts · AnalyserWorkspace.tsx',
    severity: 'Implemented',
    finding:
      'Operators set the goal inside a tent by clicking left post then right post (at the same height), needing strictly GOAL / WIDE / MISS outcomes, sub-scores, speed words, outcome titles, and coaching tips.',
    remediation:
      'Added FORCE_TWO_POST_MODE = True, Left corner / Centre / Right corner placement thresholds in CONFIG, Result/Power/Placement score breakdown, speed bands (Gentle/Solid/Powerful/Rocket), WIDE->SO CLOSE & MISS->TRY AGAIN titles, 5-case coaching tip line, and optional SHOW_RANK_TODAY (#N of M today on GOAL only).',
  },
  {
    id: 'V2-01',
    title: 'Click-to-Select Ball Replaces Heavy YOLOv8n Ball Pass',
    area: 'ball_tracker.py · video_processor.py',
    severity: 'Implemented',
    finding:
      'Running generic COCO "sports ball" detection can mis-fire on circular background objects and loads a second PyTorch model on an 8 GB RAM laptop.',
    remediation:
      'Operator clicks the ball once on a grabbed camera frame; ClickedBallTracker learns its 3-D HSV histogram + radius and tracks ONLY moving blobs matching that ball across every frame.',
  },
  {
    id: 'V2-02',
    title: 'Immediate "Camera failed to open" Validation',
    area: 'camera_capture.py · app.py',
    severity: 'Implemented',
    finding:
      'Opening the camera inside a background thread allowed the UI to claim recording had started even when the camera failed to open.',
    remediation:
      'OperatorVideoRecorder.start() now opens the camera and grabs a warm-up frame synchronously before spawning the thread, raising "Camera failed to open" immediately on failure.',
  },
  {
    id: 'V2-03',
    title: 'Live-Only Stationary Booth (No File Uploads, No Code B)',
    area: 'app.py · config.py · README',
    severity: 'Implemented',
    finding:
      'Upload widgets and unused ball_model/ball_imgsz config options cluttered the exhibition operator flow.',
    remediation:
      'Removed all file-upload controls and unused YOLO ball fields; kept the workflow focused strictly on live football penalties.',
  },
  {
    id: 'V2-04',
    title: 'Single-Plane Perspective Error & 2D-Only Pose Limits',
    area: 'calibration.py · pose_analyser.py',
    severity: 'Limitation',
    finding:
      'One pixel-to-metre ratio degrades if the ball moves strongly toward/away from the camera, and single-camera joint angles are 2D image projections.',
    remediation:
      'Uncalibrated runs report px/s only (never fabricated km/h), and both limitations are displayed alongside calibrated results.',
  },
  {
    id: 'V2-05',
    title: 'Session-Level vs Individual-Level Calibration Split',
    area: 'session_state.py · app.py · pose_analyser.py',
    severity: 'Implemented',
    finding:
      'Operators needed booth-fixed geometry (Reference Object, Known Length, Post 1 & Post 2 lengths) to stay locked across visitors while quickly selecting each new kicker and ball spot.',
    remediation:
      'Start Session validates and locks all session-level parameters; Next Person resets only PersonSeed (used by YOLOv8n-Pose to lock onto the kicker) and BallSeed without touching session scale or goalpost lengths.',
  },
  {
    id: 'V2-06',
    title: '2-Goalpost Perspective Homography & Goal Crossing',
    area: 'goal_detector.py · test_goal_detection.py',
    severity: 'Implemented',
    finding:
      'A single tilted side camera introduces perspective skew between near and far goalposts, causing naive 2D box overlap to misclassify shots over the bar or wide in front.',
    remediation:
      'A 3x3 planar homography maps Post 1 & Post 2 to canonical (u, v) coordinates, combining directed ground-line crossing, interior depth, net deceleration, and apparent ball-size cues (returning GOAL, NO_GOAL, or UNCERTAIN).',
  },
];

export const UNRESOLVED_DECISIONS: UnresolvedDecision[] = [
  {
    topic: 'Pose Backend on Intel Core i3-1215U',
    currentBetaDefault: 'YOLOv8n-Pose (PyTorch CPU, imgsz=640)',
    alternatives: [
      'Export YOLOv8n-Pose to OpenVINO IR (imgsz=480 or 320)',
      'Switch pose_analyser.py to MediaPipe Pose Landmarker Lite for faster CPU speed & lower RAM',
    ],
    developerAction: 'Run benchmark_openvino.py on a recorded 4-second kick clip and compare actual turnaround time.',
  },
  {
    topic: 'Stationary Camera Connection & Placement',
    currentBetaDefault: 'Configurable index/URL (default 0)',
    alternatives: [
      'DroidCam / Iriun over USB cable (recommended for crowded booth)',
      'IP Webcam over private phone hotspot (wireless)',
    ],
    developerAction: 'Lock tripod position near-perpendicular to the ball path so single-plane calibration stays accurate.',
  },
  {
    topic: 'Contact-Window Scoring & Live Recording Preview',
    currentBetaDefault: 'Full-clip pose aggregation · status text while recording',
    alternatives: [
      'Score only ±0.5 s around ball contact (first frame leaving stationary state)',
      'Stream live preview frames in Gradio while recording is active',
    ],
    developerAction: 'Test 5 real kicks first, then request one focused change at a time.',
  },
];

export const STAGE_ROADMAP: StageMilestone[] = [
  {
    stage: 'Active Booth',
    title: 'Two-Post Penalty Booth & Result Breakdown',
    moduleFile: 'penalty_booth.py',
    verificationGate: 'python penalty_booth.py --selftest passes 19/19 checks (two-post crossing, unchanged 47/73/87/40/19 scores, sub-scores, speed words, outcome titles, 5 tips, daily rank).',
  },
  {
    stage: 'Stage 1',
    title: 'Stationary Live Camera & Recording',
    moduleFile: 'camera_capture.py',
    verificationGate: 'Unplugged camera prints "Camera failed to open"; live recording writes MP4 + timestamps JSON.',
  },
  {
    stage: 'Stage 2',
    title: 'Click-to-Select Ball Tracking (No YOLO)',
    moduleFile: 'ball_tracker.py',
    verificationGate: 'test_ball_tracker.py passes on white & orange balls despite moving legs and white socks.',
  },
  {
    stage: 'Stage 3',
    title: 'YOLOv8n-Pose 2D Biomechanics',
    moduleFile: 'pose_analyser.py',
    verificationGate: 'Confidence-gated torso lean, L/R knee angles, and left/right kicking-leg auto-detection.',
  },
  {
    stage: 'Stage 4',
    title: 'Two-Pass CPU Video Pipeline',
    moduleFile: 'video_processor.py',
    verificationGate: 'Pass 1 tracks clicked ball on every frame; Pass 2 runs YOLOv8n-Pose and renders annotated MP4.',
  },
  {
    stage: 'Stage 5',
    title: 'Session Scale & 2-Goalpost Calibration',
    moduleFile: 'session_state.py',
    verificationGate: 'Start Session locks Reference Object, Known Length, Post 1 & Post 2 lengths; Next Person resets only Person & Ball.',
  },
  {
    stage: 'Stage 5B',
    title: 'Perspective Goal Crossing Detection',
    moduleFile: 'goal_detector.py',
    verificationGate: 'test_goal_detection.py validates homography, ground/airborne goals, crossbar/wide rejections, and UNCERTAIN verdicts.',
  },
  {
    stage: 'Stage 6',
    title: 'Provisional Exhibition Scorecard',
    moduleFile: 'scoring.py',
    verificationGate: 'Form, Technique, Power (unit-safe sub-indices), and Overall index out of 100.',
  },
  {
    stage: 'Stage 7',
    title: 'Live-Only Gradio Booth Interface',
    moduleFile: 'app.py',
    verificationGate: 'Start Session -> Select Person & Ball -> Start/Stop Record -> Analyse -> Next Person (retains session calibration).',
  },
  {
    stage: 'Stage 8',
    title: 'Intel i3-1215U OpenVINO Benchmark',
    moduleFile: 'benchmark_openvino.py',
    verificationGate: 'Measure actual ms/frame, FPS, and RSS MB for ball_tracker.py and YOLOv8n-Pose.',
  },
];
