import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Info,
  Lock,
  Pause,
  Play,
  RotateCcw,
  Snowflake,
  Square,
  Unlock,
  Video,
  XCircle,
} from 'lucide-react';
import type {
  AnalysisReport,
  BallSeed,
  CalibrationData,
  FrameRecord,
  GoalCalibrationData,
  GoalDetectionResult,
  PersonSeed,
  Point2D,
  TwoGoalpostsNorm,
} from '../types/analysis';
import { createBallSeedFromImageData } from '../lib/ballTracker';
import {
  detectGoalCrossing,
  evaluateGoalpostsNorm,
  getCanonicalQuadPx,
  getGoalGeometrySummary,
} from '../lib/goalDetector';
import {
  PERSPECTIVE_LIMITATION_NOTE,
  buildCalibration,
  computePerformanceScorecard,
  pxPerSecToKmPerH,
  pxPerSecToMPerSec,
} from '../lib/kinematics';
import {
  resetIndividualCalibration,
  validateAndBuildSessionCalibration,
} from '../lib/sessionState';
import { runBrowserPenaltyAnalysis } from '../lib/visionEngine';
import { KinematicsChart } from './KinematicsChart';

type ClickMode = 'person' | 'ball' | 'post1' | 'post2' | 'calibrate';

const GRID_COLS = 12;
const GRID_ROWS = 8;

function drawGoalOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  goalPostsNorm: TwoGoalpostsNorm,
  goalCal: GoalCalibrationData | null,
  goalDetection?: GoalDetectionResult | null
): void {
  const { post1, post2 } = goalPostsNorm;
  if (!goalCal && post1.length === 0 && post2.length === 0) return;

  ctx.save();

  if (goalCal) {
    const [lb, lt, rt, rb] = getCanonicalQuadPx(goalCal, width, height);

    // Translucent cyan perspective goal-mouth quad
    ctx.fillStyle = 'rgba(14, 165, 233, 0.16)';
    ctx.beginPath();
    ctx.moveTo(lb.x, lb.y);
    ctx.lineTo(lt.x, lt.y);
    ctx.lineTo(rt.x, rt.y);
    ctx.lineTo(rb.x, rb.y);
    ctx.closePath();
    ctx.fill();

    // Left post, crossbar, right post in cyan (#0EA5E9)
    ctx.strokeStyle = '#0EA5E9';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(lb.x, lb.y);
    ctx.lineTo(lt.x, lt.y);
    ctx.lineTo(rt.x, rt.y);
    ctx.lineTo(rb.x, rb.y);
    ctx.stroke();

    // Ground goal-line in amber (#F59E0B)
    ctx.strokeStyle = '#F59E0B';
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(lb.x, lb.y);
    ctx.lineTo(rb.x, rb.y);
    ctx.stroke();
  } else {
    // Draw whichever goalpost segments are already placed
    ctx.strokeStyle = '#0EA5E9';
    ctx.lineWidth = 3;
    if (post1.length === 2) {
      ctx.beginPath();
      ctx.moveTo(post1[0].x * width, post1[0].y * height);
      ctx.lineTo(post1[1].x * width, post1[1].y * height);
      ctx.stroke();
    }
    if (post2.length === 2) {
      ctx.beginPath();
      ctx.moveTo(post2[0].x * width, post2[0].y * height);
      ctx.lineTo(post2[1].x * width, post2[1].y * height);
      ctx.stroke();
    }
  }

  // Draw clean endpoint dots and "Post 1" / "Post 2" labels (no corner-handle tags)
  const postEntries: Array<{ label: string; pts: Point2D[] }> = [
    { label: 'Post 1', pts: post1 },
    { label: 'Post 2', pts: post2 },
  ];
  for (const { label, pts } of postEntries) {
    if (pts.length === 0) continue;
    const pxPts = pts.map((p) => ({ x: p.x * width, y: p.y * height }));
    for (const p of pxPts) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = '#0EA5E9';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#FFFFFF';
      ctx.stroke();
    }
    const topPt = pxPts.reduce((a, b) => (b.y < a.y ? b : a), pxPts[0]);
    ctx.font = '600 12px "IBM Plex Mono", monospace';
    const tw = ctx.measureText(label).width;
    const lx = Math.min(width - tw - 12, topPt.x + 10);
    const ly = Math.max(20, topPt.y - 8);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
    ctx.fillRect(lx - 5, ly - 13, tw + 10, 18);
    ctx.fillStyle = '#E0F2FE';
    ctx.fillText(label, lx, ly);
  }

  // Crossing marker on analysed replay
  if (goalDetection && goalDetection.crossingXY) {
    const cx = goalDetection.crossingXY.x;
    const cy = goalDetection.crossingXY.y;
    const color =
      goalDetection.status === 'GOAL'
        ? '#10B981'
        : goalDetection.status === 'UNCERTAIN'
          ? '#F59E0B'
          : '#E11D48';

    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(cx - 10, cy - 10);
    ctx.lineTo(cx + 10, cy + 10);
    ctx.moveTo(cx + 10, cy - 10);
    ctx.lineTo(cx - 10, cy + 10);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, 13, 0, Math.PI * 2);
    ctx.stroke();

    const tag =
      goalDetection.status === 'GOAL'
        ? goalDetection.spotLabel
          ? `GOAL · ${goalDetection.spotLabel}`
          : 'GOAL'
        : goalDetection.status === 'UNCERTAIN'
          ? 'UNCERTAIN'
          : 'NO GOAL';
    ctx.font = '600 13px "IBM Plex Mono", monospace';
    const tw = ctx.measureText(tag).width;
    const tx = Math.max(8, Math.min(width - tw - 16, cx + 16));
    const ty = Math.max(24, cy - 10);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
    ctx.fillRect(tx - 6, ty - 14, tw + 12, 20);
    ctx.fillStyle = color;
    ctx.fillText(tag, tx, ty);
  }

  ctx.restore();
}

const SKELETON_PAIRS: Array<
  [
    keyof NonNullable<FrameRecord['pose']>['joints'],
    keyof NonNullable<FrameRecord['pose']>['joints'],
    'torso' | 'leftLeg' | 'rightLeg' | 'arm',
  ]
> = [
  ['leftShoulder', 'rightShoulder', 'torso'],
  ['leftShoulder', 'leftHip', 'torso'],
  ['rightShoulder', 'rightHip', 'torso'],
  ['leftHip', 'rightHip', 'torso'],
  ['leftShoulder', 'leftElbow', 'arm'],
  ['leftElbow', 'leftWrist', 'arm'],
  ['rightShoulder', 'rightElbow', 'arm'],
  ['rightElbow', 'rightWrist', 'arm'],
  ['leftHip', 'leftKnee', 'leftLeg'],
  ['leftKnee', 'leftAnkle', 'leftLeg'],
  ['rightHip', 'rightKnee', 'rightLeg'],
  ['rightKnee', 'rightAnkle', 'rightLeg'],
];

function getGridCellLabel(pt: Point2D, width: number, height: number): string {
  const col = Math.max(0, Math.min(GRID_COLS - 1, Math.floor((pt.x / width) * GRID_COLS)));
  const row = Math.max(0, Math.min(GRID_ROWS - 1, Math.floor((pt.y / height) * GRID_ROWS)));
  return `${String.fromCharCode(65 + col)}${row + 1}`;
}

export const AnalyserWorkspace: React.FC = () => {
  // Stationary live camera state (live recording only — no file uploads)
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraSize, setCameraSize] = useState<{ width: number; height: number }>({
    width: 1280,
    height: 720,
  });
  const [frameFrozen, setFrameFrozen] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordElapsedSec, setRecordElapsedSec] = useState(0);

  // Recorded single-kick clip state
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoMeta, setVideoMeta] = useState<{
    width: number;
    height: number;
    duration: number;
  } | null>(null);

  // Playback state
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTimeSec, setCurrentTimeSec] = useState(0);

  // Session state (fixed session-level calibration vs individual-level calibration)
  const [sessionActive, setSessionActive] = useState(false);
  const [sessionError, setSessionError] = useState<string | null>(null);

  // Individual-level parameters (recalibrated for every new person)
  const [clickMode, setClickMode] = useState<ClickMode>('calibrate');
  const [personSeed, setPersonSeed] = useState<PersonSeed | null>(null);
  const [personCellLabel, setPersonCellLabel] = useState<string | null>(null);
  const [personStatus, setPersonStatus] = useState<string>(
    'Click directly on the person (kicker) inside the gridded camera frame.'
  );
  const [ballSeed, setBallSeed] = useState<BallSeed | null>(null);
  const [ballCellLabel, setBallCellLabel] = useState<string | null>(null);
  const [ballStatus, setBallStatus] = useState<string>(
    'Click directly on the ball centre inside the gridded camera frame.'
  );

  // Session-level parameters (fixed throughout a session)
  const [calPoints, setCalPoints] = useState<Point2D[]>([]);
  const [knownLengthInput, setKnownLengthInput] = useState('');
  const [referenceLabelInput, setReferenceLabelInput] = useState('');
  const [calibration, setCalibration] = useState<CalibrationData | null>(null);
  const [calError, setCalError] = useState<string | null>(null);
  const [hoverPoint, setHoverPoint] = useState<Point2D | null>(null);

  // 2-goalpost calibration state (Post 1 & Post 2, normalized to frame dimensions + lengths)
  const [goalPostsNorm, setGoalPostsNorm] = useState<TwoGoalpostsNorm>({
    post1: [],
    post2: [],
  });
  const [post1LengthInput, setPost1LengthInput] = useState('');
  const [post2LengthInput, setPost2LengthInput] = useState('');
  const [goalCalibration, setGoalCalibration] =
    useState<GoalCalibrationData | null>(null);
  const [goalStatus, setGoalStatus] = useState<{
    message: string;
    isError: boolean;
  }>({
    message:
      'Goalposts not set. Click bottom & top of Post 1, then bottom & top of Post 2.',
    isError: false,
  });

  // Analysis state
  const [sampleFps, setSampleFps] = useState(15);
  const [keypointConf, setKeypointConf] = useState(0.5);
  const [isAnalysing, setIsAnalysing] = useState(false);
  const [analysisProgress, setAnalysisProgress] = useState<{
    current: number;
    total: number;
    message: string;
  } | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [report, setReport] = useState<AnalysisReport | null>(null);

  // Overlay toggles
  const [showGrid, setShowGrid] = useState(true);
  const [showPose, setShowPose] = useState(true);
  const [showBall, setShowBall] = useState(true);
  const [showGoalposts, setShowGoalposts] = useState(true);
  const [showCalLine, setShowCalLine] = useState(true);

  const liveVideoRef = useRef<HTMLVideoElement | null>(null);
  const playbackVideoRef = useRef<HTMLVideoElement | null>(null);
  const gridCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rawFrameCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const recordTimerRef = useRef<number | null>(null);

  // Keep latest state in refs for smooth 60fps canvas rendering without resetting the RAF loop
  const drawStateRef = useRef({
    showGrid,
    personSeed,
    personCellLabel,
    ballSeed,
    ballCellLabel,
    calPoints,
    calibration,
    goalPostsNorm,
    goalCalibration,
    hoverPoint,
    clickMode,
    frameFrozen,
    isRecording,
    recordElapsedSec,
  });
  drawStateRef.current = {
    showGrid,
    personSeed,
    personCellLabel,
    ballSeed,
    ballCellLabel,
    calPoints,
    calibration,
    goalPostsNorm,
    goalCalibration,
    hoverPoint,
    clickMode,
    frameFrozen,
    isRecording,
    recordElapsedSec,
  };

  const stopCameraStream = useCallback(() => {
    if (recordTimerRef.current) {
      window.clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.stop();
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (liveVideoRef.current) {
      liveVideoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setFrameFrozen(false);
    setIsRecording(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCameraStream();
    };
  }, [stopCameraStream]);

  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  // Recompute 2-goalpost calibration whenever Post 1, Post 2, post lengths, or frame size change
  useEffect(() => {
    const res = evaluateGoalpostsNorm(
      goalPostsNorm,
      cameraSize.width,
      cameraSize.height,
      post1LengthInput,
      post2LengthInput
    );
    setGoalCalibration(res.calibration);
    setGoalStatus({ message: res.statusMessage, isError: res.isError });
  }, [goalPostsNorm, post1LengthInput, post2LengthInput, cameraSize.width, cameraSize.height]);

  // Recompute scorecard and goal detection immediately if calibration changes after analysis
  useEffect(() => {
    setReport((prev) => {
      if (!prev) return prev;
      const ballDets = prev.frames.flatMap((f) => (f.ball ? [f.ball] : []));
      return {
        ...prev,
        scorecard: computePerformanceScorecard(
          prev.poseSummary,
          prev.ballSummary,
          calibration
        ),
        goalDetection: detectGoalCrossing({
          detections: ballDets,
          goalCal: goalCalibration,
          frameWidth: prev.width,
          frameHeight: prev.height,
          ballSeedXY: ballSeed?.point ?? null,
          ballSeedRadiusPx: ballSeed?.radiusPx ?? null,
          ballSeedFrameSize: ballSeed
            ? [ballSeed.frameWidth, ballSeed.frameHeight]
            : null,
        }),
      };
    });
  }, [calibration, goalCalibration, ballSeed]);

  // Continuous live gridded camera frame renderer
  useEffect(() => {
    if (videoUrl) return; // Replay view takes over when a recorded clip is loaded
    let rafId = 0;

    const render = () => {
      const canvas = gridCanvasRef.current;
      const rawCanvas = rawFrameCanvasRef.current;
      const video = liveVideoRef.current;

      if (canvas && rawCanvas) {
        const {
          showGrid: gridOn,
          personSeed: pSeed,
          personCellLabel: pCellTag,
          ballSeed: seed,
          ballCellLabel: cellTag,
          calPoints: pts,
          calibration: cal,
          goalPostsNorm: gPosts,
          goalCalibration: gCal,
          hoverPoint: hover,
          clickMode: mode,
          frameFrozen: frozen,
          isRecording: rec,
        } = drawStateRef.current;

        const hasLiveFrame =
          cameraActive && video && video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0;

        const targetW = hasLiveFrame ? video.videoWidth : rawCanvas.width || 1280;
        const targetH = hasLiveFrame ? video.videoHeight : rawCanvas.height || 720;

        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
          setCameraSize({ width: targetW, height: targetH });
        }

        // Capture unmodified live pixels into rawFrameCanvas whenever not frozen
        if (hasLiveFrame && !frozen) {
          if (rawCanvas.width !== targetW || rawCanvas.height !== targetH) {
            rawCanvas.width = targetW;
            rawCanvas.height = targetH;
          }
          const rawCtx = rawCanvas.getContext('2d', { willReadFrequently: true });
          if (rawCtx) {
            rawCtx.drawImage(video, 0, 0, targetW, targetH);
          }
        }

        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.clearRect(0, 0, targetW, targetH);

          // 1. Background image (live or frozen camera frame, or clean dark slate when idle)
          if (cameraActive && rawCanvas.width > 0 && rawCanvas.height > 0) {
            ctx.drawImage(rawCanvas, 0, 0, targetW, targetH);
          } else {
            ctx.fillStyle = '#0F172A';
            ctx.fillRect(0, 0, targetW, targetH);
          }

          // 2. Crisp coordinate grid directly inside the camera frame
          if (gridOn) {
            const cellW = targetW / GRID_COLS;
            const cellH = targetH / GRID_ROWS;

            // Subtle hovered cell highlight so targeting feels tactile
            if (hover && cameraActive && !rec) {
              const hc = Math.max(0, Math.min(GRID_COLS - 1, Math.floor(hover.x / cellW)));
              const hr = Math.max(0, Math.min(GRID_ROWS - 1, Math.floor(hover.y / cellH)));
              ctx.fillStyle =
                mode === 'ball'
                  ? 'rgba(16, 185, 129, 0.16)'
                  : mode === 'person'
                    ? 'rgba(245, 158, 11, 0.16)'
                    : mode === 'post1' || mode === 'post2'
                      ? 'rgba(14, 165, 233, 0.16)'
                      : 'rgba(37, 99, 235, 0.16)';
              ctx.fillRect(hc * cellW, hr * cellH, cellW, cellH);
              ctx.strokeStyle =
                mode === 'ball'
                  ? 'rgba(52, 211, 153, 0.85)'
                  : mode === 'person'
                    ? 'rgba(251, 191, 36, 0.9)'
                    : mode === 'post1' || mode === 'post2'
                      ? 'rgba(56, 189, 248, 0.9)'
                      : 'rgba(96, 165, 250, 0.85)';
              ctx.lineWidth = 2;
              ctx.strokeRect(hc * cellW + 1, hr * cellH + 1, cellW - 2, cellH - 2);
            }

            ctx.save();
            ctx.strokeStyle = cameraActive
              ? 'rgba(248, 250, 252, 0.32)'
              : 'rgba(148, 163, 184, 0.22)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            for (let c = 1; c < GRID_COLS; c++) {
              const x = Math.round(c * cellW) + 0.5;
              ctx.moveTo(x, 0);
              ctx.lineTo(x, targetH);
            }
            for (let r = 1; r < GRID_ROWS; r++) {
              const y = Math.round(r * cellH) + 0.5;
              ctx.moveTo(0, y);
              ctx.lineTo(targetW, y);
            }
            ctx.stroke();

            // Grid axis labels (A-L across top, 1-8 along left)
            ctx.font = '600 13px "IBM Plex Mono", monospace';
            ctx.fillStyle = cameraActive
              ? 'rgba(248, 250, 252, 0.72)'
              : 'rgba(148, 163, 184, 0.55)';
            for (let c = 0; c < GRID_COLS; c++) {
              ctx.fillText(String.fromCharCode(65 + c), c * cellW + 8, 18);
            }
            for (let r = 0; r < GRID_ROWS; r++) {
              ctx.fillText(String(r + 1), 8, r * cellH + 34);
            }
            ctx.restore();
          }

          // 3. Selected Person overlay on the gridded camera frame
          if (pSeed) {
            ctx.save();
            const px = pSeed.point.x;
            const py = pSeed.point.y;
            ctx.strokeStyle = '#F59E0B';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.arc(px, py, 18, 0, Math.PI * 2);
            ctx.stroke();

            ctx.beginPath();
            ctx.moveTo(px - 10, py);
            ctx.lineTo(px + 10, py);
            ctx.moveTo(px, py - 10);
            ctx.lineTo(px, py + 10);
            ctx.stroke();

            const tag = pCellTag ? `PERSON · ${pCellTag}` : 'PERSON LOCKED';
            ctx.font = '600 14px "IBM Plex Mono", monospace';
            const tw = ctx.measureText(tag).width;
            const tx = Math.min(targetW - tw - 16, px + 24);
            const ty = Math.max(26, py - 8);
            ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
            ctx.fillRect(tx - 6, ty - 15, tw + 12, 22);
            ctx.fillStyle = '#FBBF24';
            ctx.fillText(tag, tx, ty + 1);
            ctx.restore();
          }

          // 4. Locked Ball overlay on the gridded camera frame
          if (seed) {
            ctx.save();
            const bx = seed.point.x;
            const by = seed.point.y;
            const br = Math.max(8, seed.radiusPx);

            ctx.strokeStyle = '#22C55E';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.arc(bx, by, br, 0, Math.PI * 2);
            ctx.stroke();

            ctx.beginPath();
            ctx.moveTo(bx - 10, by);
            ctx.lineTo(bx + 10, by);
            ctx.moveTo(bx, by - 10);
            ctx.lineTo(bx, by + 10);
            ctx.stroke();

            const tag = cellTag ? `BALL · ${cellTag}` : 'BALL LOCKED';
            ctx.font = '600 14px "IBM Plex Mono", monospace';
            const tw = ctx.measureText(tag).width;
            const tx = Math.min(targetW - tw - 16, bx + br + 10);
            const ty = Math.max(26, by - 8);
            ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
            ctx.fillRect(tx - 6, ty - 15, tw + 12, 22);
            ctx.fillStyle = '#4ADE80';
            ctx.fillText(tag, tx, ty + 1);
            ctx.restore();
          }

          // 4. 2-Goalpost perspective overlay
          drawGoalOverlay(ctx, targetW, targetH, gPosts, gCal, null);

          // 5. Optional calibration reference points & line
          const activePts = cal ? [cal.pointA, cal.pointB] : pts;
          if (activePts.length > 0) {
            ctx.save();
            ctx.strokeStyle = '#38BDF8';
            ctx.lineWidth = 2.5;
            if (activePts.length === 2) {
              ctx.beginPath();
              ctx.moveTo(activePts[0].x, activePts[0].y);
              ctx.lineTo(activePts[1].x, activePts[1].y);
              ctx.stroke();
            }
            activePts.forEach((p, idx) => {
              ctx.beginPath();
              ctx.arc(p.x, p.y, 7, 0, Math.PI * 2);
              ctx.fillStyle = '#0284C7';
              ctx.fill();
              ctx.lineWidth = 2;
              ctx.strokeStyle = '#FFFFFF';
              ctx.stroke();
              ctx.font = '600 13px "IBM Plex Mono", monospace';
              ctx.fillStyle = '#FFFFFF';
              ctx.fillText(idx === 0 ? 'P1' : 'P2', p.x + 10, p.y - 8);
            });
            ctx.restore();
          }
        }
      }

      rafId = window.requestAnimationFrame(render);
    };

    rafId = window.requestAnimationFrame(render);
    return () => window.cancelAnimationFrame(rafId);
  }, [cameraActive, videoUrl]);

  const handleActivateCamera = async () => {
    setCameraError(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError('Camera failed to open (browser camera API unavailable).');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      });
      streamRef.current = stream;
      setCameraActive(true);
      setFrameFrozen(false);
      setVideoUrl(null);
      setReport(null);
      setSessionError(null);
      setPersonStatus(
        'Camera live. Start a session, then click the person (kicker) on the gridded frame.'
      );
      setBallStatus(
        'Camera live. Click directly on the ball centre inside the gridded camera frame.'
      );

      requestAnimationFrame(() => {
        if (liveVideoRef.current) {
          liveVideoRef.current.srcObject = stream;
          liveVideoRef.current.play().catch(() => {});
        }
      });
    } catch (err) {
      const detail = err instanceof Error ? err.message : 'permission or device error';
      setCameraError(
        `Camera failed to open (${detail}). Check camera permissions, cable, or phone webcam app.`
      );
      setCameraActive(false);
    }
  };

  const handleGriddedFrameClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!cameraActive || isRecording) return;
    const canvas = gridCanvasRef.current;
    const rawCanvas = rawFrameCanvasRef.current;
    if (!canvas || !rawCanvas || rawCanvas.width === 0 || rawCanvas.height === 0) {
      setCameraError('Camera failed to open (waiting for first camera frame).');
      return;
    }

    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;

    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;

    if (clickMode === 'person') {
      const cell = getGridCellLabel({ x, y }, rawCanvas.width, rawCanvas.height);
      setPersonSeed({
        point: { x, y },
        frameWidth: rawCanvas.width,
        frameHeight: rawCanvas.height,
      });
      setPersonCellLabel(cell);
      setPersonStatus(
        `Person identified in grid cell ${cell} at (${Math.round(x)}, ${Math.round(y)}) px.`
      );
      setCameraError(null);
      if (!ballSeed) {
        setClickMode('ball');
      }
      return;
    }

    if (clickMode === 'ball') {
      const rawCtx = rawCanvas.getContext('2d', { willReadFrequently: true });
      if (!rawCtx) return;
      const imgData = rawCtx.getImageData(0, 0, rawCanvas.width, rawCanvas.height);
      const { seed, message } = createBallSeedFromImageData(imgData, { x, y });
      const cell = getGridCellLabel({ x, y }, rawCanvas.width, rawCanvas.height);
      if (seed) {
        setBallSeed(seed);
        setBallCellLabel(cell);
        setBallStatus(`Ball centre locked in grid cell ${cell} at (${Math.round(x)}, ${Math.round(y)}) px. Ready to record.`);
        setCameraError(null);
      } else {
        setBallStatus(message);
      }
      return;
    }

    if (sessionActive) {
      setSessionError(
        'Session-level calibration (Reference Object, Known Length, Post 1, Post 2) is locked during an active session.'
      );
      return;
    }

    if (clickMode === 'post1' || clickMode === 'post2') {
      const nx = Math.max(0, Math.min(1, x / canvas.width));
      const ny = Math.max(0, Math.min(1, y / canvas.height));
      const pt: Point2D = { x: nx, y: ny };
      const curList = goalPostsNorm[clickMode];
      const nextList = curList.length >= 2 ? [pt] : [...curList, pt];

      setGoalPostsNorm({
        ...goalPostsNorm,
        [clickMode]: nextList,
      });
      if (clickMode === 'post1' && nextList.length === 2 && goalPostsNorm.post2.length === 0) {
        setClickMode('post2');
      }
      return;
    }

    setCalError(null);
    setCalPoints((prev) => (prev.length >= 2 ? [{ x, y }] : [...prev, { x, y }]));
  };

  const handleClearPost = (postKey: 'post1' | 'post2') => {
    if (sessionActive) return;
    setGoalPostsNorm((prev) => ({ ...prev, [postKey]: [] }));
  };

  const handleClearGoal = () => {
    if (sessionActive) return;
    setGoalPostsNorm({ post1: [], post2: [] });
  };

  const handleStartSession = () => {
    setSessionError(null);
    const res = validateAndBuildSessionCalibration(
      {
        sessionActive,
        referenceLabelInput,
        calPoints,
        knownLengthInput,
        calibration,
        post1LengthInput,
        post2LengthInput,
        goalPostsNorm,
        goalCalibration,
      },
      cameraSize.width,
      cameraSize.height
    );
    if (!res.ok) {
      setSessionError(res.error);
      return;
    }
    setCalibration(res.calibration);
    setGoalCalibration(res.goalCalibration);
    setSessionActive(true);
    setSessionError(null);
    setClickMode('person');
  };

  const handleEndSession = () => {
    const resetInd = resetIndividualCalibration();
    setSessionActive(false);
    setSessionError(null);
    setPersonSeed(resetInd.personSeed);
    setPersonCellLabel(resetInd.personCellLabel);
    setPersonStatus('Click directly on the person (kicker) inside the gridded camera frame.');
    setBallSeed(resetInd.ballSeed);
    setBallCellLabel(resetInd.ballCellLabel);
    setBallStatus('Click directly on the ball centre inside the gridded camera frame.');
    if (playbackVideoRef.current) {
      playbackVideoRef.current.pause();
    }
    setVideoUrl(null);
    setVideoMeta(null);
    setReport(null);
    setAnalysisError(null);
    setCurrentTimeSec(0);
    setIsPlaying(false);
    setClickMode('calibrate');
  };

  const handleGriddedFrameMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = gridCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    setHoverPoint({ x, y });
  };

  const handleStartRecording = () => {
    if (!cameraActive || !streamRef.current) {
      setCameraError('Camera failed to open. Activate the stationary camera first.');
      return;
    }
    if (!sessionActive) {
      setCameraError(
        'Start a session first: select the Reference Object, enter its Known Length, and enter Post 1 and Post 2 lengths.'
      );
      return;
    }
    if (!personSeed) {
      setCameraError(
        'Select the person on the gridded camera frame first before recording.'
      );
      return;
    }
    if (!ballSeed) {
      setCameraError(
        'Select the ball centre on the gridded camera frame first so tracking locks onto the ball.'
      );
      return;
    }
    setCameraError(null);
    setAnalysisError(null);
    setFrameFrozen(false);
    recordedChunksRef.current = [];

    const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
      ? 'video/webm;codecs=vp9'
      : MediaRecorder.isTypeSupported('video/webm')
        ? 'video/webm'
        : '';

    try {
      const recorder = mimeType
        ? new MediaRecorder(streamRef.current, { mimeType })
        : new MediaRecorder(streamRef.current);

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          recordedChunksRef.current.push(ev.data);
        }
      };

      recorder.onstop = () => {
        const blob = new Blob(recordedChunksRef.current, {
          type: mimeType || 'video/webm',
        });
        if (blob.size > 0) {
          const url = URL.createObjectURL(blob);
          setVideoUrl(url);
          setReport(null);
          setCurrentTimeSec(0);
          setIsPlaying(false);
        }
      };

      recorderRef.current = recorder;
      recorder.start(100);
      setIsRecording(true);
      setRecordElapsedSec(0);
      const startedAt = performance.now();
      recordTimerRef.current = window.setInterval(() => {
        setRecordElapsedSec((performance.now() - startedAt) / 1000);
      }, 100);
    } catch (err) {
      const detail = err instanceof Error ? err.message : 'MediaRecorder error';
      setCameraError(`Camera failed to open for recording (${detail}).`);
    }
  };

  const handleStopRecording = () => {
    if (recordTimerRef.current) {
      window.clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.stop();
    }
    setIsRecording(false);
  };

  const handleApplyCalibration = () => {
    if (sessionActive) return;
    setCalError(null);
    if (calPoints.length !== 2) {
      setCalError('Click two endpoints on the gridded camera frame first.');
      return;
    }
    const parsedM = Number.parseFloat(knownLengthInput);
    const built = buildCalibration(
      calPoints[0],
      calPoints[1],
      parsedM,
      referenceLabelInput
    );
    if (!built) {
      setCalError('Enter a positive physical length in metres (> 0) and two distinct points.');
      return;
    }
    setCalibration(built);
  };

  const handleClearCalibration = () => {
    if (sessionActive) return;
    setCalibration(null);
    setCalPoints([]);
    setCalError(null);
  };

  const handleRunAnalysis = async () => {
    if (!videoUrl) return;
    if (!personSeed) {
      setAnalysisError('Select the person on the gridded camera frame before analysing.');
      return;
    }
    if (!ballSeed) {
      setAnalysisError('Select the ball centre on the gridded camera frame before analysing.');
      return;
    }
    setIsAnalysing(true);
    setAnalysisError(null);
    setAnalysisProgress({
      current: 0,
      total: 1,
      message: 'Initialising click-to-track ball & pose analysis...',
    });

    try {
      const result = await runBrowserPenaltyAnalysis({
        videoUrl,
        ballSeed,
        personSeed,
        calibration,
        goalCalibration,
        sampleFps,
        keypointConfThreshold: keypointConf,
        onProgress: (p) => setAnalysisProgress(p),
      });
      setReport(result);
      setIsPlaying(false);
      if (playbackVideoRef.current) {
        playbackVideoRef.current.pause();
        playbackVideoRef.current.currentTime = 0;
        setCurrentTimeSec(0);
      }
    } catch (err) {
      setAnalysisError(
        err instanceof Error
          ? err.message
          : 'Computer-vision analysis failed. Check network access for pose weights or run the local Python prototype.'
      );
    } finally {
      setIsAnalysing(false);
      setAnalysisProgress(null);
    }
  };

  const handleNextPerson = () => {
    if (playbackVideoRef.current) {
      playbackVideoRef.current.pause();
    }
    // Retain ALL session-level calibration (reference object, known length, Post 1 length, Post 2 length)
    // and reset ONLY individual-level parameters (Person and Ball centre) plus the previous attempt's clip/report.
    const resetInd = resetIndividualCalibration();
    setPersonSeed(resetInd.personSeed);
    setPersonCellLabel(resetInd.personCellLabel);
    setPersonStatus('New person: click the person (kicker) on the gridded camera frame.');
    setBallSeed(resetInd.ballSeed);
    setBallCellLabel(resetInd.ballCellLabel);
    setBallStatus('New person: click the ball centre on the gridded camera frame.');
    setVideoUrl(null);
    setVideoMeta(null);
    setReport(null);
    setAnalysisError(null);
    setCurrentTimeSec(0);
    setIsPlaying(false);
    setClickMode('person');
  };

  // Nearest analysed frame for playback canvas overlay
  const activeFrame: FrameRecord | null = React.useMemo(() => {
    if (!report || !report.frames.length) return null;
    let closest = report.frames[0];
    let minDiff = Math.abs(closest.timestampSec - currentTimeSec);
    for (const f of report.frames) {
      const diff = Math.abs(f.timestampSec - currentTimeSec);
      if (diff < minDiff) {
        minDiff = diff;
        closest = f;
      }
    }
    return closest;
  }, [report, currentTimeSec]);

  // Draw real CV overlays onto recorded replay canvas
  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas || !videoMeta) return;
    canvas.width = videoMeta.width;
    canvas.height = videoMeta.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (
      showGoalposts &&
      (goalCalibration ||
        goalPostsNorm.post1.length > 0 ||
        goalPostsNorm.post2.length > 0)
    ) {
      drawGoalOverlay(
        ctx,
        canvas.width,
        canvas.height,
        goalPostsNorm,
        goalCalibration,
        report?.goalDetection ?? null
      );
    }

    if (showCalLine && calibration) {
      ctx.save();
      ctx.strokeStyle = '#059669';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(calibration.pointA.x, calibration.pointA.y);
      ctx.lineTo(calibration.pointB.x, calibration.pointB.y);
      ctx.stroke();
      ctx.restore();
    }

    if (!report || !activeFrame) return;

    if (showBall) {
      const trailFrames = report.frames.filter(
        (f) =>
          f.frameIndex <= activeFrame.frameIndex &&
          f.ball &&
          !f.ball.rejectedOutlier
      );
      if (trailFrames.length > 1) {
        ctx.save();
        ctx.strokeStyle = '#059669';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        trailFrames.forEach((f, idx) => {
          const c = f.ball!.center;
          if (idx === 0) ctx.moveTo(c.x, c.y);
          else ctx.lineTo(c.x, c.y);
        });
        ctx.stroke();
        ctx.restore();
      }

      if (activeFrame.ball && !activeFrame.ball.rejectedOutlier) {
        const { x1, y1, x2, y2 } = activeFrame.ball.bbox;
        const { x: cx, y: cy } = activeFrame.ball.center;
        ctx.save();
        ctx.strokeStyle = '#059669';
        ctx.lineWidth = 2.5;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.fillStyle = '#059669';
        ctx.beginPath();
        ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
        ctx.fill();

        const spd = activeFrame.ball.speedPxS;
        let label = 'Tracked Ball';
        if (spd !== null) {
          const kmh = pxPerSecToKmPerH(spd, calibration);
          label =
            kmh !== null
              ? `${kmh.toFixed(1)} km/h (${spd.toFixed(0)} px/s)`
              : `${spd.toFixed(0)} px/s`;
        }
        ctx.font = '600 13px "IBM Plex Mono", monospace';
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
        ctx.fillRect(x1, Math.max(4, y1 - 24), tw + 12, 20);
        ctx.fillStyle = '#FFFFFF';
        ctx.fillText(label, x1 + 6, Math.max(18, y1 - 10));
        ctx.restore();
      }
    }

    if (showPose && activeFrame.pose) {
      const { joints } = activeFrame.pose;
      const kickingLeg = report.poseSummary.kickingLeg;

      ctx.save();
      for (const [kA, kB, group] of SKELETON_PAIRS) {
        const ptA = joints[kA];
        const ptB = joints[kB];
        if (
          !ptA ||
          !ptB ||
          ptA.visibility < keypointConf ||
          ptB.visibility < keypointConf
        ) {
          continue;
        }
        let color = 'rgba(248, 250, 252, 0.9)';
        let widthPx = 2.5;
        if (
          (group === 'leftLeg' && kickingLeg === 'left') ||
          (group === 'rightLeg' && kickingLeg === 'right')
        ) {
          color = '#F59E0B';
          widthPx = 3.5;
        } else if (
          (group === 'leftLeg' && kickingLeg === 'right') ||
          (group === 'rightLeg' && kickingLeg === 'left')
        ) {
          color = '#3B82F6';
          widthPx = 3.5;
        }
        ctx.strokeStyle = color;
        ctx.lineWidth = widthPx;
        ctx.beginPath();
        ctx.moveTo(ptA.x, ptA.y);
        ctx.lineTo(ptB.x, ptB.y);
        ctx.stroke();
      }

      Object.values(joints).forEach((pt) => {
        if (!pt || pt.visibility < keypointConf) return;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
        ctx.fillStyle = '#FFFFFF';
        ctx.fill();
        ctx.strokeStyle = '#0F172A';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      });

      const drawAngleTag = (pt: Point2D | undefined, text: string) => {
        if (!pt) return;
        ctx.font = '600 12px "IBM Plex Mono", monospace';
        const tw = ctx.measureText(text).width;
        ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
        ctx.fillRect(pt.x + 8, pt.y - 10, tw + 10, 18);
        ctx.fillStyle = '#FFFFFF';
        ctx.fillText(text, pt.x + 13, pt.y + 3);
      };

      if (activeFrame.pose.leftKneeAngleDeg !== null) {
        drawAngleTag(
          joints.leftKnee,
          `LK ${activeFrame.pose.leftKneeAngleDeg.toFixed(0)}°`
        );
      }
      if (activeFrame.pose.rightKneeAngleDeg !== null) {
        drawAngleTag(
          joints.rightKnee,
          `RK ${activeFrame.pose.rightKneeAngleDeg.toFixed(0)}°`
        );
      }
      ctx.restore();
    }
  }, [
    videoMeta,
    report,
    activeFrame,
    showPose,
    showBall,
    showGoalposts,
    showCalLine,
    calibration,
    goalPostsNorm,
    goalCalibration,
    keypointConf,
  ]);

  const togglePlay = () => {
    const v = playbackVideoRef.current;
    if (!v) return;
    if (v.paused) {
      v.play().catch(() => {});
      setIsPlaying(true);
    } else {
      v.pause();
      setIsPlaying(false);
    }
  };

  const seekTo = (t: number) => {
    const v = playbackVideoRef.current;
    if (!v || !videoMeta) return;
    const clamped = Math.max(0, Math.min(t, videoMeta.duration));
    v.currentTime = clamped;
    setCurrentTimeSec(clamped);
  };

  const stepFrame = (dir: -1 | 1) => {
    const step = 1 / Math.max(10, sampleFps);
    seekTo(currentTimeSec + dir * step);
  };

  const peakBallPxS = report?.ballSummary.peakSpeedPxS ?? null;
  const peakBallMs = pxPerSecToMPerSec(peakBallPxS, calibration);
  const peakBallKmh = pxPerSecToKmPerH(peakBallPxS, calibration);

  const knownLenNum = Number.parseFloat(knownLengthInput);
  const post1LenNum = Number.parseFloat(post1LengthInput);
  const post2LenNum = Number.parseFloat(post2LengthInput);
  const hasRefReady =
    referenceLabelInput.trim().length > 0 &&
    calPoints.length === 2 &&
    Number.isFinite(knownLenNum) &&
    knownLenNum > 0;
  const hasPostLengthsReady =
    Number.isFinite(post1LenNum) &&
    post1LenNum > 0 &&
    Number.isFinite(post2LenNum) &&
    post2LenNum > 0;
  const postsPointsConsistent =
    (goalPostsNorm.post1.length === 0 && goalPostsNorm.post2.length === 0) ||
    (goalPostsNorm.post1.length === 2 && goalPostsNorm.post2.length === 2);
  const readyToRecord =
    cameraActive && sessionActive && Boolean(personSeed) && Boolean(ballSeed);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[364px_minmax(0,1fr)] gap-6 items-start">
      {/* Hidden offscreen elements for clean pixel extraction */}
      <video ref={liveVideoRef} muted playsInline className="hidden" />
      <canvas ref={rawFrameCanvasRef} className="hidden" />

      {/* LEFT OPERATOR CONTROL COLUMN */}
      <aside className="bg-white border border-slate-200 rounded-lg divide-y divide-slate-200">
        {/* Step 1: Stationary Live Camera */}
        <section className="p-5">
          <div className="flex items-center justify-between gap-2 mb-2.5">
            <h2 className="text-sm font-semibold text-slate-900">
              1. Stationary Live Camera
            </h2>
            <span className="text-xs text-slate-500 whitespace-nowrap">
              Live recording only
            </span>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed mb-3">
            Mount the camera on a fixed tripod (USB webcam or smartphone via DroidCam / Iriun). Lock session parameters once, then select the person and ball centre before recording each kick (~1 s pre-kick).
          </p>

          {!cameraActive ? (
            <button
              type="button"
              onClick={handleActivateCamera}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors"
            >
              <Camera className="w-3.5 h-3.5" />
              Activate Camera
            </button>
          ) : (
            <div className="space-y-2">
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={isRecording || Boolean(videoUrl)}
                  onClick={() => setFrameFrozen((v) => !v)}
                  className={`inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border transition-colors disabled:opacity-45 ${
                    frameFrozen
                      ? 'bg-emerald-50 border-emerald-600 text-emerald-800'
                      : 'bg-slate-100 border-transparent text-slate-800 hover:bg-slate-200'
                  }`}
                >
                  <Snowflake className="w-3.5 h-3.5" />
                  {frameFrozen ? 'Resume Live' : 'Freeze Frame'}
                </button>
                <button
                  type="button"
                  onClick={stopCameraStream}
                  className="px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors"
                >
                  Close Camera
                </button>
              </div>

              {!isRecording ? (
                <>
                  <button
                    type="button"
                    onClick={handleStartRecording}
                    className={`w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold text-white rounded-md transition-colors whitespace-nowrap ${
                      readyToRecord
                        ? 'bg-emerald-600 hover:bg-emerald-700'
                        : 'bg-slate-700 hover:bg-slate-800'
                    }`}
                  >
                    <Video className="w-3.5 h-3.5" />
                    Start Recording Kick
                  </button>
                  <div className="flex items-center justify-between text-[11px] font-mono tabular-nums pt-0.5 text-slate-500">
                    <span className={sessionActive ? 'text-emerald-700 font-medium' : 'text-slate-500'}>
                      {sessionActive ? '✓ Session' : '○ Session'}
                    </span>
                    <span aria-hidden="true">·</span>
                    <span className={personSeed ? 'text-amber-700 font-medium' : 'text-slate-500'}>
                      {personSeed ? `✓ Person ${personCellLabel ?? ''}` : '○ Person'}
                    </span>
                    <span aria-hidden="true">·</span>
                    <span className={ballSeed ? 'text-emerald-700 font-medium' : 'text-slate-500'}>
                      {ballSeed ? `✓ Ball ${ballCellLabel ?? ''}` : '○ Ball'}
                    </span>
                  </div>
                </>
              ) : (
                <button
                  type="button"
                  onClick={handleStopRecording}
                  className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold text-white bg-rose-600 rounded-md hover:bg-rose-700 transition-colors font-mono tabular-nums whitespace-nowrap"
                >
                  <Square className="w-3.5 h-3.5" />
                  Stop Recording ({recordElapsedSec.toFixed(1)}s)
                </button>
              )}
            </div>
          )}

          {cameraError && (
            <p className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded p-2.5 mt-3 leading-relaxed">
              {cameraError}
            </p>
          )}
        </section>

        {/* Step 2: Session-Level Calibration (Fixed Throughout Session) */}
        <section className="p-5">
          <div className="flex items-center justify-between gap-2 mb-2.5">
            <h2 className="text-sm font-semibold text-slate-900">
              2. Session Calibration
            </h2>
            <span
              className={`text-xs font-mono tabular-nums whitespace-nowrap ${
                sessionActive ? 'text-emerald-700 font-semibold' : 'text-slate-500'
              }`}
            >
              {sessionActive ? '● Locked' : '○ Setup'}
            </span>
          </div>

          {sessionActive ? (
            <div className="space-y-3">
              <p className="text-xs text-slate-600 leading-relaxed">
                Fixed across all visitors in this session. Click <span className="font-medium text-slate-800">Next Person</span> after each kick to recalibrate only Person &amp; Ball.
              </p>
              <dl className="divide-y divide-slate-100 border-y border-slate-100 text-xs">
                <div className="py-1.5 flex items-baseline justify-between gap-3">
                  <dt className="text-slate-500">Reference</dt>
                  <dd className="font-mono tabular-nums text-slate-900 text-right truncate">
                    {referenceLabelInput} ({knownLengthInput} m)
                  </dd>
                </div>
                {calibration && (
                  <div className="py-1.5 flex items-baseline justify-between gap-3">
                    <dt className="text-slate-500">Scale ratio</dt>
                    <dd className="font-mono tabular-nums text-slate-900 text-right">
                      {calibration.pixelToMetreRatio.toFixed(5)} m/px
                    </dd>
                  </div>
                )}
                <div className="py-1.5 flex items-baseline justify-between gap-3">
                  <dt className="text-slate-500">Post 1 / Post 2</dt>
                  <dd className="font-mono tabular-nums text-slate-900 text-right">
                    {post1LengthInput} m · {post2LengthInput} m
                  </dd>
                </div>
                <div className="py-1.5 flex items-baseline justify-between gap-3">
                  <dt className="text-slate-500">Goal mouth</dt>
                  <dd className="font-mono tabular-nums text-right text-slate-700">
                    {goalCalibration ? '2 posts calibrated' : 'Lengths only'}
                  </dd>
                </div>
              </dl>

              <button
                type="button"
                onClick={handleEndSession}
                className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap"
              >
                <Unlock className="w-3.5 h-3.5" />
                End Session &amp; Unlock
              </button>
            </div>
          ) : (
            <div className="space-y-3">
              <p className="text-xs text-slate-600 leading-relaxed">
                Set once for the whole session: click the Reference Object (2 pts), optionally mark Goalpost 1 &amp; 2, enter physical lengths, then start.
              </p>

              {/* Session Click Mode Selector */}
              <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
                <button
                  type="button"
                  onClick={() => setClickMode('calibrate')}
                  className={`px-2 py-1.5 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                    clickMode === 'calibrate'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Ref ({calPoints.length}/2)
                </button>
                <button
                  type="button"
                  onClick={() => setClickMode('post1')}
                  className={`px-2 py-1.5 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                    clickMode === 'post1'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Post 1 ({goalPostsNorm.post1.length}/2)
                </button>
                <button
                  type="button"
                  onClick={() => setClickMode('post2')}
                  className={`px-2 py-1.5 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                    clickMode === 'post2'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Post 2 ({goalPostsNorm.post2.length}/2)
                </button>
              </div>

              {/* Single Unified Session Length & Label Inputs */}
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Reference Object
                  </label>
                  <input
                    type="text"
                    value={referenceLabelInput}
                    onChange={(e) => setReferenceLabelInput(e.target.value)}
                    placeholder="e.g. 1m tape"
                    className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded-md focus:outline-none focus:border-emerald-600"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Known Length (m)
                  </label>
                  <input
                    type="number"
                    step="0.01"
                    min="0.01"
                    value={knownLengthInput}
                    onChange={(e) => setKnownLengthInput(e.target.value)}
                    placeholder="e.g. 1.00"
                    className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:border-emerald-600"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Post 1 Length (m)
                  </label>
                  <input
                    type="number"
                    step="0.01"
                    min="0.01"
                    value={post1LengthInput}
                    onChange={(e) => setPost1LengthInput(e.target.value)}
                    placeholder="e.g. 2.44"
                    className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:border-sky-600"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Post 2 Length (m)
                  </label>
                  <input
                    type="number"
                    step="0.01"
                    min="0.01"
                    value={post2LengthInput}
                    onChange={(e) => setPost2LengthInput(e.target.value)}
                    placeholder="e.g. 2.44"
                    className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:border-sky-600"
                  />
                </div>
              </div>

              {/* Active Session Mode Controls */}
              {clickMode === 'calibrate' && (
                <div className="space-y-2">
                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={calPoints.length !== 2}
                      onClick={handleApplyCalibration}
                      className="flex-1 px-3 py-1.5 text-xs font-medium text-slate-800 bg-slate-100 rounded-md hover:bg-slate-200 transition-colors disabled:opacity-40 whitespace-nowrap"
                    >
                      Preview Scale
                    </button>
                    <button
                      type="button"
                      disabled={calPoints.length === 0 && !calibration}
                      onClick={handleClearCalibration}
                      className="px-3 py-1.5 text-xs font-medium text-slate-600 bg-slate-100 rounded-md hover:bg-slate-200 transition-colors disabled:opacity-40 whitespace-nowrap"
                    >
                      Clear Ref
                    </button>
                  </div>
                  {calError && <p className="text-xs text-rose-700">{calError}</p>}
                  {calibration && (
                    <div className="text-[11px] text-slate-600 space-y-1">
                      <div className="flex justify-between font-mono tabular-nums text-slate-800">
                        <span className="text-slate-500 font-sans">Scale ratio</span>
                        <span>{calibration.pixelToMetreRatio.toFixed(5)} m/px</span>
                      </div>
                      <p className="text-amber-800 bg-amber-50 border border-amber-200 rounded p-2 leading-relaxed">
                        {PERSPECTIVE_LIMITATION_NOTE}
                      </p>
                    </div>
                  )}
                </div>
              )}

              {(clickMode === 'post1' || clickMode === 'post2') && (
                <div className="space-y-2">
                  <div className="grid grid-cols-3 gap-1.5">
                    <button
                      type="button"
                      disabled={goalPostsNorm.post1.length === 0}
                      onClick={() => handleClearPost('post1')}
                      className="px-2 py-1.5 text-[11px] font-medium text-slate-700 bg-slate-100 rounded hover:bg-slate-200 disabled:opacity-40 whitespace-nowrap"
                    >
                      Clear Post 1
                    </button>
                    <button
                      type="button"
                      disabled={goalPostsNorm.post2.length === 0}
                      onClick={() => handleClearPost('post2')}
                      className="px-2 py-1.5 text-[11px] font-medium text-slate-700 bg-slate-100 rounded hover:bg-slate-200 disabled:opacity-40 whitespace-nowrap"
                    >
                      Clear Post 2
                    </button>
                    <button
                      type="button"
                      disabled={
                        goalPostsNorm.post1.length === 0 &&
                        goalPostsNorm.post2.length === 0
                      }
                      onClick={handleClearGoal}
                      className="px-2 py-1.5 text-[11px] font-medium text-slate-600 bg-slate-100 rounded hover:bg-slate-200 disabled:opacity-40 whitespace-nowrap"
                    >
                      Clear Both
                    </button>
                  </div>
                  <p
                    className={`text-[11px] rounded p-2 leading-relaxed font-mono tabular-nums border ${
                      goalStatus.isError
                        ? 'text-rose-700 bg-rose-50 border-rose-200'
                        : goalCalibration
                          ? 'text-sky-900 bg-sky-50 border-sky-200'
                          : 'text-slate-600 bg-slate-50 border-slate-200 font-sans'
                    }`}
                  >
                    {goalStatus.message}
                  </p>
                </div>
              )}

              {/* Readiness Checklist + Start Session Button */}
              <div className="pt-2 border-t border-slate-100 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1 text-[11px] font-mono tabular-nums text-slate-500">
                  <span className={hasRefReady ? 'text-emerald-700 font-medium' : ''}>
                    {hasRefReady ? '✓ Ref & Length' : '○ Ref & Length'}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className={hasPostLengthsReady ? 'text-emerald-700 font-medium' : ''}>
                    {hasPostLengthsReady ? '✓ Post 1 & 2 m' : '○ Post 1 & 2 m'}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span
                    className={
                      !postsPointsConsistent || goalStatus.isError
                        ? 'text-rose-700 font-medium'
                        : goalCalibration
                          ? 'text-sky-700 font-medium'
                          : ''
                    }
                  >
                    {goalCalibration
                      ? '✓ 2 Posts'
                      : postsPointsConsistent
                        ? '○ Posts opt.'
                        : '▲ Finish posts'}
                  </span>
                </div>

                <button
                  type="button"
                  onClick={handleStartSession}
                  className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap"
                >
                  <Lock className="w-3.5 h-3.5" />
                  Start Session &amp; Lock Calibration
                </button>
              </div>
            </div>
          )}

          {sessionError && (
            <p className="mt-3 text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded p-2.5 leading-relaxed">
              {sessionError}
            </p>
          )}
        </section>

        {/* Step 3: Individual-Level Calibration (Recalibrated Per Person) */}
        <section className="p-5">
          <div className="flex items-center justify-between gap-2 mb-2.5">
            <h2 className="text-sm font-semibold text-slate-900">
              3. Individual Calibration
            </h2>
            <span className="text-xs text-slate-500 whitespace-nowrap">
              Per person
            </span>
          </div>

          <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md mb-3">
            <button
              type="button"
              onClick={() => setClickMode('person')}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                clickMode === 'person'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Select Person
            </button>
            <button
              type="button"
              onClick={() => setClickMode('ball')}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                clickMode === 'ball'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Select Ball
            </button>
          </div>

          {/* At-a-glance status for both Person and Ball */}
          <dl className="divide-y divide-slate-100 border-y border-slate-100 text-xs mb-3">
            <div className="py-2 flex items-center justify-between gap-2">
              <dt className="text-slate-600">Person (kicker)</dt>
              <dd className="flex items-center gap-2 font-mono tabular-nums">
                <span className={personSeed ? 'text-amber-700 font-medium' : 'text-slate-400'}>
                  {personSeed ? `✓ Cell ${personCellLabel}` : '○ Not set'}
                </span>
                {personSeed && (
                  <button
                    type="button"
                    onClick={() => {
                      setPersonSeed(null);
                      setPersonCellLabel(null);
                      setPersonStatus(
                        'Person cleared. Click the person (kicker) on the gridded camera frame.'
                      );
                    }}
                    className="font-sans text-[11px] text-slate-500 hover:text-slate-900 underline"
                  >
                    Clear
                  </button>
                )}
              </dd>
            </div>
            <div className="py-2 flex items-center justify-between gap-2">
              <dt className="text-slate-600">Ball centre</dt>
              <dd className="flex items-center gap-2 font-mono tabular-nums">
                <span className={ballSeed ? 'text-emerald-700 font-medium' : 'text-slate-400'}>
                  {ballSeed ? `✓ Cell ${ballCellLabel}` : '○ Not set'}
                </span>
                {ballSeed && (
                  <button
                    type="button"
                    onClick={() => {
                      setBallSeed(null);
                      setBallCellLabel(null);
                      setBallStatus(
                        'Ball centre cleared. Click the ball centre on the gridded camera frame.'
                      );
                    }}
                    className="font-sans text-[11px] text-slate-500 hover:text-slate-900 underline"
                  >
                    Clear
                  </button>
                )}
              </dd>
            </div>
          </dl>

          <p className="text-xs text-slate-600 bg-slate-50 border border-slate-200 rounded p-2.5 leading-relaxed">
            {clickMode === 'person'
              ? personStatus
              : clickMode === 'ball'
                ? ballStatus
                : 'Switch to Select Person or Select Ball to mark this visitor on the gridded camera frame.'}
          </p>
        </section>

        {/* Step 4: Analyse Single Kick & Next Person */}
        <section className="p-5">
          <h2 className="text-sm font-semibold text-slate-900 mb-3">
            4. Analyse &amp; Next Person
          </h2>

          <div className="grid grid-cols-2 gap-3 mb-4">
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">
                Sample Rate
              </label>
              <select
                value={sampleFps}
                onChange={(e) => setSampleFps(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 rounded-md bg-white focus:outline-none focus:border-emerald-600"
              >
                <option value={12}>12 fps (fast)</option>
                <option value={15}>15 fps (balanced)</option>
                <option value={20}>20 fps (detailed)</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">
                Joint Confidence
              </label>
              <select
                value={keypointConf}
                onChange={(e) => setKeypointConf(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 rounded-md bg-white focus:outline-none focus:border-emerald-600"
              >
                <option value={0.4}>≥ 0.40</option>
                <option value={0.5}>≥ 0.50 (default)</option>
                <option value={0.6}>≥ 0.60 (strict)</option>
              </select>
            </div>
          </div>

          <div className="space-y-2">
            <button
              type="button"
              disabled={!videoUrl || !personSeed || !ballSeed || isAnalysing}
              onClick={handleRunAnalysis}
              className="w-full px-4 py-2.5 text-xs font-semibold text-white bg-emerald-600 rounded-md hover:bg-emerald-700 transition-colors disabled:opacity-45 disabled:cursor-not-allowed whitespace-nowrap"
            >
              {isAnalysing ? 'Analysing Recorded Kick...' : 'Analyse Penalty Kick'}
            </button>

            <button
              type="button"
              onClick={handleNextPerson}
              className="w-full inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-slate-700 bg-slate-100 rounded-md hover:bg-slate-200 transition-colors whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Next Person (Recalibrate Person &amp; Ball)
            </button>
            <p className="text-[11px] text-slate-500 leading-relaxed">
              Retains locked Reference Object, Known Length, and Post 1 &amp; 2 lengths; clears only Person and Ball centre.
            </p>
          </div>

          {analysisProgress && (
            <div className="mt-3 space-y-1.5">
              <div className="flex justify-between text-[11px] text-slate-600 font-mono tabular-nums">
                <span className="truncate pr-2 font-sans">
                  {analysisProgress.message}
                </span>
                <span>
                  {Math.round(
                    (analysisProgress.current / Math.max(1, analysisProgress.total)) *
                      100
                  )}
                  %
                </span>
              </div>
              <div className="w-full h-1.5 bg-slate-100 rounded overflow-hidden">
                <div
                  className="h-full bg-emerald-600 transition-all duration-150"
                  style={{
                    width: `${
                      (analysisProgress.current /
                        Math.max(1, analysisProgress.total)) *
                      100
                    }%`,
                  }}
                />
              </div>
            </div>
          )}

          {analysisError && (
            <p className="mt-3 text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded p-2.5 leading-relaxed">
              {analysisError}
            </p>
          )}
        </section>
      </aside>

      {/* MAIN GRIDDED CAMERA FRAME PANE & TELEMETRY STAGE */}
      <div className="space-y-6 min-w-0">
        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 border-b border-slate-200 bg-slate-50/70">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
              <span className="font-semibold text-slate-900">
                {videoUrl ? 'Recorded Kick Replay' : 'Gridded Camera Frame'}
              </span>
              <span aria-hidden="true">·</span>
              <span
                className={`font-mono tabular-nums ${
                  sessionActive ? 'text-emerald-700 font-medium' : 'text-slate-500'
                }`}
              >
                {sessionActive ? 'Session Active' : 'Session Setup'}
              </span>
              <span aria-hidden="true">·</span>
              <span className="font-mono tabular-nums">
                {videoMeta
                  ? `${videoMeta.width}×${videoMeta.height} · ${videoMeta.duration.toFixed(2)}s`
                  : cameraActive
                    ? `${cameraSize.width}×${cameraSize.height} · ${frameFrozen ? 'Frozen' : 'Live'}`
                    : '12×8 grid ready'}
              </span>
              {hoverPoint && cameraActive && !videoUrl && (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums text-emerald-700">
                    Cell {getGridCellLabel(hoverPoint, cameraSize.width, cameraSize.height)} (
                    {Math.round(hoverPoint.x)}, {Math.round(hoverPoint.y)})
                  </span>
                </>
              )}
            </div>

            {!videoUrl ? (
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showGrid}
                  onChange={(e) => setShowGrid(e.target.checked)}
                  className="accent-emerald-600"
                />
                Show 12×8 Grid
              </label>
            ) : (
              <div className="flex items-center gap-4 text-xs text-slate-600">
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showPose}
                    onChange={(e) => setShowPose(e.target.checked)}
                    className="accent-emerald-600"
                  />
                  Skeleton
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showBall}
                    onChange={(e) => setShowBall(e.target.checked)}
                    className="accent-emerald-600"
                  />
                  Tracked Ball
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showGoalposts}
                    onChange={(e) => setShowGoalposts(e.target.checked)}
                    className="accent-sky-600"
                  />
                  Goalposts
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showCalLine}
                    onChange={(e) => setShowCalLine(e.target.checked)}
                    className="accent-emerald-600"
                  />
                  Calibration
                </label>
              </div>
            )}
          </div>

          {/* Clickable Gridded Camera Frame Pane OR Recorded Clip Replay */}
          {!videoUrl ? (
            <div className="relative bg-slate-950 w-full flex items-center justify-center overflow-hidden">
              <canvas
                ref={gridCanvasRef}
                width={1280}
                height={720}
                onClick={handleGriddedFrameClick}
                onMouseMove={handleGriddedFrameMove}
                onMouseLeave={() => setHoverPoint(null)}
                className={`w-full h-auto block select-none ${
                  cameraActive && !isRecording ? 'cursor-crosshair' : 'cursor-default'
                }`}
              />

              {!cameraActive && (
                <div className="absolute inset-0 flex flex-col items-center justify-center text-center px-6 bg-slate-950/55">
                  <p className="text-sm font-semibold text-white">
                    Gridded Camera Frame Pane
                  </p>
                  <p className="text-xs text-slate-300 mt-1.5 max-w-md leading-relaxed">
                    Activate your stationary camera to display the live feed inside this 12×8 grid. Lock session parameters once, then click the person and ball centre for each kick.
                  </p>
                  <button
                    type="button"
                    onClick={handleActivateCamera}
                    className="mt-4 inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-emerald-600 rounded-md hover:bg-emerald-700 transition-colors"
                  >
                    <Camera className="w-3.5 h-3.5" />
                    Activate Camera
                  </button>
                </div>
              )}

              {cameraActive && isRecording && (
                <div className="absolute top-3 right-3 px-2.5 py-1 rounded bg-rose-600/95 text-white text-xs font-mono tabular-nums pointer-events-none">
                  REC {recordElapsedSec.toFixed(1)}s · Keep camera stationary
                </div>
              )}

              {cameraActive && !isRecording && (
                <div className="absolute bottom-3 left-3 bg-slate-950/85 text-white text-xs px-3 py-1.5 rounded font-mono pointer-events-none">
                  {clickMode === 'person'
                    ? personSeed
                      ? `Person locked (${personCellLabel}) — click on the grid to re-select`
                      : 'Click directly on the person (kicker) inside the grid'
                    : clickMode === 'ball'
                      ? ballSeed
                        ? `Ball centre locked (${ballCellLabel}) — click anywhere on the grid to re-select`
                        : 'Click directly on the ball centre inside the grid'
                      : clickMode === 'post1'
                        ? `Goalpost 1 — click point ${goalPostsNorm.post1.length < 2 ? goalPostsNorm.post1.length + 1 : 1} of 2 (bottom & top)`
                        : clickMode === 'post2'
                          ? `Goalpost 2 — click point ${goalPostsNorm.post2.length < 2 ? goalPostsNorm.post2.length + 1 : 1} of 2 (bottom & top)`
                          : `Reference Object — click point ${calPoints.length < 2 ? calPoints.length + 1 : 1} of 2`}
                </div>
              )}
            </div>
          ) : (
            <div className="relative bg-slate-950 aspect-video w-full flex items-center justify-center overflow-hidden">
              <video
                ref={playbackVideoRef}
                src={videoUrl}
                playsInline
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  setVideoMeta({
                    width: v.videoWidth,
                    height: v.videoHeight,
                    duration: Number.isFinite(v.duration) ? v.duration : 0,
                  });
                }}
                onTimeUpdate={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
                onEnded={() => setIsPlaying(false)}
                className="max-w-full max-h-full w-auto h-full object-contain"
              />
              {videoMeta && (
                <canvas
                  ref={overlayCanvasRef}
                  className="absolute inset-0 m-auto max-w-full max-h-full object-contain pointer-events-none"
                  style={{
                    aspectRatio: `${videoMeta.width} / ${videoMeta.height}`,
                  }}
                />
              )}
            </div>
          )}

          {/* Playback scrubber bar when a live kick has been recorded */}
          {videoUrl && videoMeta && (
            <div className="flex items-center gap-3 px-5 py-3 border-t border-slate-200 bg-white">
              <button
                type="button"
                onClick={togglePlay}
                aria-label={isPlaying ? 'Pause' : 'Play'}
                className="p-1.5 rounded border border-slate-200 text-slate-700 hover:bg-slate-50"
              >
                {isPlaying ? (
                  <Pause className="w-3.5 h-3.5" />
                ) : (
                  <Play className="w-3.5 h-3.5" />
                )}
              </button>
              <button
                type="button"
                onClick={() => stepFrame(-1)}
                aria-label="Previous frame"
                className="p-1.5 rounded border border-slate-200 text-slate-700 hover:bg-slate-50"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => stepFrame(1)}
                aria-label="Next frame"
                className="p-1.5 rounded border border-slate-200 text-slate-700 hover:bg-slate-50"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>

              <input
                type="range"
                min={0}
                max={Math.max(0.01, videoMeta.duration)}
                step={0.01}
                value={Math.min(currentTimeSec, videoMeta.duration)}
                onChange={(e) => seekTo(Number(e.target.value))}
                className="flex-1 accent-emerald-600"
              />

              <span className="text-xs font-mono tabular-nums text-slate-600 whitespace-nowrap">
                {currentTimeSec.toFixed(2)}s / {videoMeta.duration.toFixed(2)}s
              </span>
            </div>
          )}
        </section>

        {/* Exhibition Scorecard & Extracted Measurements */}
        {report ? (
          <>
            {/* Perspective Goal Detection Verdict Panel */}
            <section className="bg-white border border-slate-200 rounded-lg p-5">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div className="space-y-1.5 min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2.5">
                    {report.goalDetection.status === 'GOAL' && (
                      <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0" />
                    )}
                    {report.goalDetection.status === 'NO_GOAL' && (
                      <XCircle className="w-5 h-5 text-rose-600 shrink-0" />
                    )}
                    {report.goalDetection.status === 'UNCERTAIN' && (
                      <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0" />
                    )}
                    {report.goalDetection.status === 'NOT_CALIBRATED' && (
                      <Info className="w-5 h-5 text-slate-400 shrink-0" />
                    )}
                    <h3
                      className={`text-base font-semibold tracking-tight ${
                        report.goalDetection.status === 'GOAL'
                          ? 'text-emerald-700'
                          : report.goalDetection.status === 'NO_GOAL'
                            ? 'text-rose-700'
                            : report.goalDetection.status === 'UNCERTAIN'
                              ? 'text-amber-700'
                              : 'text-slate-800'
                      }`}
                    >
                      {report.goalDetection.status === 'GOAL'
                        ? 'GOAL'
                        : report.goalDetection.status === 'NO_GOAL'
                          ? 'NO GOAL'
                          : report.goalDetection.status === 'UNCERTAIN'
                            ? 'UNCERTAIN'
                            : 'Goalposts Not Calibrated'}
                    </h3>
                    {report.goalDetection.spotLabel && (
                      <span className="text-xs font-medium text-slate-700">
                        · {report.goalDetection.spotLabel}
                      </span>
                    )}
                    <span className="text-xs font-mono tabular-nums text-slate-500">
                      · Confidence {report.goalDetection.confidence}
                    </span>
                    {report.goalDetection.crossingFrame !== null && (
                      <span className="text-xs font-mono tabular-nums text-slate-500">
                        · Frame {report.goalDetection.crossingFrame}
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-600 leading-relaxed">
                    {report.goalDetection.reason}
                  </p>
                </div>

                {report.goalDetection.crossingUV && (
                  <div className="text-right font-mono tabular-nums text-xs text-slate-500 shrink-0">
                    <div>
                      u={report.goalDetection.crossingUV.x.toFixed(2)} · v=
                      {report.goalDetection.crossingUV.y.toFixed(2)}
                    </div>
                    {report.goalDetection.entryMode && (
                      <div className="text-[11px] text-slate-400 mt-0.5">
                        {report.goalDetection.entryMode}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {report.goalDetection.limitations.length > 0 && (
                <details className="mt-3 pt-3 border-t border-slate-100 text-[11px] text-slate-500">
                  <summary className="cursor-pointer font-medium text-slate-600 hover:text-slate-900 select-none">
                    Single-camera depth caveats ({report.goalDetection.limitations.length})
                  </summary>
                  <ul className="mt-2 space-y-1 list-disc pl-4 leading-relaxed">
                    {report.goalDetection.limitations.map((lim, idx) => (
                      <li key={idx}>{lim}</li>
                    ))}
                  </ul>
                </details>
              )}
            </section>

            <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <p className="text-xs text-slate-500">
                  Prototype Performance Index
                </p>
                <div className="mt-1.5 flex items-baseline gap-1.5">
                  <span className="text-3xl font-mono font-semibold tabular-nums text-slate-900">
                    {report.scorecard.overallScore !== null
                      ? report.scorecard.overallScore
                      : '—'}
                  </span>
                  <span className="text-xs font-mono text-slate-400">/ 100</span>
                </div>
                <p className="text-xs text-slate-500 mt-2 font-mono tabular-nums">
                  Form {report.scorecard.formScore ?? '—'} · Tech{' '}
                  {report.scorecard.techniqueScore ?? '—'} · Power{' '}
                  {report.scorecard.powerScore ?? '—'}
                </p>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <p className="text-xs text-slate-500">Peak Ball Speed</p>
                <div className="mt-1.5 flex items-baseline gap-1.5">
                  <span className="text-3xl font-mono font-semibold tabular-nums text-emerald-700">
                    {peakBallKmh !== null
                      ? peakBallKmh.toFixed(1)
                      : peakBallPxS !== null
                        ? peakBallPxS.toFixed(0)
                        : '—'}
                  </span>
                  <span className="text-xs font-mono text-slate-400">
                    {peakBallKmh !== null ? 'km/h' : 'px/s'}
                  </span>
                </div>
                <p className="text-xs text-slate-500 mt-2 font-mono tabular-nums">
                  {peakBallKmh !== null && peakBallMs !== null && peakBallPxS !== null
                    ? `${peakBallMs.toFixed(2)} m/s · ${peakBallPxS.toFixed(0)} px/s`
                    : peakBallPxS !== null
                      ? 'Uncalibrated · km/h omitted'
                      : 'Ball track not locked'}
                </p>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <p className="text-xs text-slate-500">Kicking &amp; Support Leg</p>
                <div className="mt-1.5 flex items-baseline gap-1.5">
                  <span className="text-2xl font-semibold text-slate-900 capitalize">
                    {report.poseSummary.kickingLeg ?? 'Undetermined'}
                  </span>
                  <span className="text-xs text-slate-500">kicking</span>
                </div>
                <p className="text-xs text-slate-500 mt-2">
                  Supporting:{' '}
                  <span className="capitalize text-slate-700 font-medium">
                    {report.poseSummary.supportingLeg ?? '—'}
                  </span>
                  {' · '}Detected empirically
                </p>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <p className="text-xs text-slate-500">Kicking Foot Peak Speed</p>
                <div className="mt-1.5 flex items-baseline gap-1.5">
                  <span className="text-3xl font-mono font-semibold tabular-nums text-slate-900">
                    {report.poseSummary.kickingFootPeakSpeedPxS !== null
                      ? report.poseSummary.kickingFootPeakSpeedPxS.toFixed(0)
                      : '—'}
                  </span>
                  <span className="text-xs font-mono text-slate-400">px/s</span>
                </div>
                <p className="text-xs text-slate-500 mt-2">
                  Measured separately from ball speed
                </p>
              </div>
            </section>

            <KinematicsChart
              frames={report.frames}
              calibration={calibration}
              kickingLeg={report.poseSummary.kickingLeg}
              activeTimeSec={currentTimeSec}
              onSelectTime={seekTo}
            />

            <section className="grid grid-cols-1 xl:grid-cols-2 gap-6">
              <div className="bg-white border border-slate-200 rounded-lg p-5">
                <h3 className="text-sm font-semibold text-slate-900 mb-3">
                  Extracted 2D Measurements
                </h3>
                <table className="w-full text-xs">
                  <tbody className="divide-y divide-slate-100">
                    <tr>
                      <td className="py-2 text-slate-500">Tracked ball frames</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                        {report.ballSummary.detectedFrames} /{' '}
                        {report.ballSummary.totalProcessedFrames} frames
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 text-slate-500">Mean ball speed</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                        {report.ballSummary.meanSpeedPxS !== null
                          ? `${report.ballSummary.meanSpeedPxS.toFixed(1)} px/s`
                          : '—'}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 text-slate-500">Ball path length</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                        {report.ballSummary.totalPathLengthPx.toFixed(1)} px
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 text-slate-500">Torso inclination (2D mean / max)</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                        {report.poseSummary.meanTorsoInclinationDeg !== null
                          ? `${report.poseSummary.meanTorsoInclinationDeg.toFixed(1)}° / ${report.poseSummary.maxTorsoInclinationDeg?.toFixed(1)}°`
                          : '—'}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 text-slate-500">Left knee angle (min – max)</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                        {report.poseSummary.leftKneeMinDeg !== null
                          ? `${report.poseSummary.leftKneeMinDeg.toFixed(0)}° – ${report.poseSummary.leftKneeMaxDeg?.toFixed(0)}°`
                          : '—'}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 text-slate-500">Right knee angle (min – max)</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                        {report.poseSummary.rightKneeMinDeg !== null
                          ? `${report.poseSummary.rightKneeMinDeg.toFixed(0)}° – ${report.poseSummary.rightKneeMaxDeg?.toFixed(0)}°`
                          : '—'}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 text-slate-500">Supporting knee (mean)</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                        {report.poseSummary.supportingKneeMeanDeg !== null
                          ? `${report.poseSummary.supportingKneeMeanDeg.toFixed(1)}°`
                          : '—'}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2 text-slate-500">Perspective goal check</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                        {report.goalDetection.status}
                        {report.goalDetection.spotLabel
                          ? ` (${report.goalDetection.spotLabel})`
                          : ''}
                      </td>
                    </tr>
                    {calibration && (
                      <tr>
                        <td className="py-2 text-slate-500">Session reference scale</td>
                        <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                          {calibration.referenceLabel} ({calibration.knownLengthM.toFixed(2)} m ·{' '}
                          {calibration.pixelToMetreRatio.toFixed(5)} m/px)
                        </td>
                      </tr>
                    )}
                    {hasPostLengthsReady && (
                      <tr>
                        <td className="py-2 text-slate-500">Session post lengths</td>
                        <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                          P1 {post1LenNum.toFixed(2)} m · P2 {post2LenNum.toFixed(2)} m
                        </td>
                      </tr>
                    )}
                    {personCellLabel && (
                      <tr>
                        <td className="py-2 text-slate-500">Selected person target</td>
                        <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                          Cell {personCellLabel}
                        </td>
                      </tr>
                    )}
                    {goalCalibration && (() => {
                      const g = getGoalGeometrySummary(
                        goalCalibration,
                        report.width,
                        report.height
                      );
                      return (
                        <tr>
                          <td className="py-2 text-slate-500">Goalpost perspective ratio</td>
                          <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                            {g.perspectiveHeightRatio.toFixed(2)}× (P1 {g.post1HeightPx.toFixed(0)} px · P2 {g.post2HeightPx.toFixed(0)} px)
                          </td>
                        </tr>
                      );
                    })()}
                    <tr>
                      <td className="py-2 text-slate-500">Browser analysis runtime</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                        {report.processingTimeSec.toFixed(2)} s ({report.frames.length}{' '}
                        frames)
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900 mb-3">
                    Provisional Scorecard Breakdown
                  </h3>
                  <div className="space-y-3">
                    {[
                      {
                        label: 'Form (Torso posture & supporting knee)',
                        value: report.scorecard.formScore,
                      },
                      {
                        label: 'Technique (Kicking knee flexion & swing range)',
                        value: report.scorecard.techniqueScore,
                      },
                      {
                        label: `Power (Ball sub-index ${report.scorecard.ballPowerSubindex ?? '—'} · Foot sub-index ${report.scorecard.footPowerSubindex ?? '—'})`,
                        value: report.scorecard.powerScore,
                      },
                    ].map((row) => (
                      <div key={row.label}>
                        <div className="flex justify-between text-xs mb-1">
                          <span className="text-slate-600">{row.label}</span>
                          <span className="font-mono tabular-nums font-semibold text-slate-900">
                            {row.value !== null ? `${row.value} / 100` : 'Insufficient data'}
                          </span>
                        </div>
                        <div className="h-1.5 bg-slate-100 rounded overflow-hidden">
                          <div
                            className="h-full bg-emerald-600"
                            style={{ width: `${row.value ?? 0}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  {report.scorecard.notes.length > 0 && (
                    <ul className="mt-4 space-y-1 text-xs text-slate-600 list-disc pl-4">
                      {report.scorecard.notes.map((n, i) => (
                        <li key={i}>{n}</li>
                      ))}
                    </ul>
                  )}
                </div>

                <p className="mt-4 pt-3 border-t border-slate-100 text-[11px] text-slate-500 leading-relaxed">
                  {report.scorecard.disclaimer}
                </p>
              </div>
            </section>
          </>
        ) : (
          <section className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Live Stationary Booth Workflow
                </h3>
                <p className="text-xs text-slate-500 mt-1">
                  Activate camera · Start Session (Reference Object, Known Length, Post 1 &amp; Post 2 lengths) · For each person: select Person &amp; Ball centre · Record &amp; Analyse · Next Person (retains session calibration).
                </p>
              </div>
              <span className="text-xs font-mono text-slate-500">
                2-goalpost perspective homography goal detection enabled
              </span>
            </div>
          </section>
        )}
      </div>
    </div>
  );
};
