import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Pause,
  Play,
  RotateCcw,
  Ruler,
  Snowflake,
  Square,
  Target,
  Video,
} from 'lucide-react';
import type {
  AnalysisReport,
  BallSeed,
  CalibrationData,
  FrameRecord,
  GoalCalibrationData,
  GoalHandleKey,
  GoalNormalizedPoints,
  Point2D,
} from '../types/analysis';
import { createBallSeedFromImageData } from '../lib/ballTracker';
import { buildGoalCalibration, detectGoalCrossing, getGoalQuadPx } from '../lib/goalDetector';
import {
  PERSPECTIVE_LIMITATION_NOTE,
  buildCalibration,
  computePerformanceScorecard,
  pxPerSecToKmPerH,
  pxPerSecToMPerSec,
} from '../lib/kinematics';
import { runBrowserPenaltyAnalysis } from '../lib/visionEngine';
import { KinematicsChart } from './KinematicsChart';

type ClickMode = 'ball' | 'goal' | 'calibrate';

const GOAL_HANDLE_ORDER: GoalHandleKey[] = ['p1A', 'p1B', 'p2A', 'p2B'];
const GOAL_HANDLE_LABELS: Record<GoalHandleKey, string> = {
  p1A: 'Post 1 — Boundary 1',
  p1B: 'Post 1 — Boundary 2',
  p2A: 'Post 2 — Boundary 1',
  p2B: 'Post 2 — Boundary 2',
};
const GOAL_SHORT_TAGS: Record<GoalHandleKey, string> = {
  p1A: 'P1-A',
  p1B: 'P1-B',
  p2A: 'P2-A',
  p2B: 'P2-B',
};

const GRID_COLS = 12;
const GRID_ROWS = 8;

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

  // Click-to-select ball (no manual radius) & optional calibration
  const [clickMode, setClickMode] = useState<ClickMode>('ball');
  const [ballSeed, setBallSeed] = useState<BallSeed | null>(null);
  const [ballCellLabel, setBallCellLabel] = useState<string | null>(null);
  const [ballStatus, setBallStatus] = useState<string>(
    'Activate the camera, then click directly on the football inside the gridded camera frame.'
  );

  const [calPoints, setCalPoints] = useState<Point2D[]>([]);
  const [knownLengthInput, setKnownLengthInput] = useState('');
  const [referenceLabelInput, setReferenceLabelInput] = useState('');
  const [calibration, setCalibration] = useState<CalibrationData | null>(null);
  const [calError, setCalError] = useState<string | null>(null);
  const [hoverPoint, setHoverPoint] = useState<Point2D | null>(null);

  // Perspective goalpost calibration state (normalized to camera frame)
  const [goalPointsNorm, setGoalPointsNorm] = useState<GoalNormalizedPoints>({});
  const [goalCalibration, setGoalCalibration] = useState<GoalCalibrationData | null>(null);
  const [goalActiveHandle, setGoalActiveHandle] = useState<'auto' | GoalHandleKey>('auto');
  const [goalLastKey, setGoalLastKey] = useState<GoalHandleKey | null>(null);
  const [goalHeightInput, setGoalHeightInput] = useState('');
  const [goalStatus, setGoalStatus] = useState<string>(
    'Goalposts not calibrated yet. Select "Select Goal Post" and click both boundaries (bottom & top) of Post 1 and Post 2.'
  );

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
    ballSeed,
    ballCellLabel,
    calPoints,
    calibration,
    goalPointsNorm,
    goalCalibration,
    hoverPoint,
    clickMode,
    frameFrozen,
    isRecording,
    recordElapsedSec,
  });
  drawStateRef.current = {
    showGrid,
    ballSeed,
    ballCellLabel,
    calPoints,
    calibration,
    goalPointsNorm,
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

  // Recompute scorecard & goal detection immediately if calibration changes after analysis
  useEffect(() => {
    setReport((prev) => {
      if (!prev) return prev;
      const rawBalls = prev.frames
        .map((f) => f.ball)
        .filter((b): b is NonNullable<typeof b> => b !== null);
      return {
        ...prev,
        scorecard: computePerformanceScorecard(
          prev.poseSummary,
          prev.ballSummary,
          calibration
        ),
        goalCalibration,
        goalDetection: detectGoalCrossing(
          rawBalls,
          goalCalibration,
          prev.width,
          prev.height,
          ballSeed
        ),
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
          ballSeed: seed,
          ballCellLabel: cellTag,
          calPoints: pts,
          calibration: cal,
          goalPointsNorm: gPts,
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

            // Subtle hovered cell highlight so targeting the ball feels tactile
            if (hover && cameraActive && !rec) {
              const hc = Math.max(0, Math.min(GRID_COLS - 1, Math.floor(hover.x / cellW)));
              const hr = Math.max(0, Math.min(GRID_ROWS - 1, Math.floor(hover.y / cellH)));
              ctx.fillStyle =
                mode === 'ball'
                  ? 'rgba(16, 185, 129, 0.16)'
                  : 'rgba(37, 99, 235, 0.16)';
              ctx.fillRect(hc * cellW, hr * cellH, cellW, cellH);
              ctx.strokeStyle =
                mode === 'ball'
                  ? 'rgba(52, 211, 153, 0.85)'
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

          // 3. Locked Ball overlay on the gridded camera frame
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

          // 4. Perspective goalpost calibration overlay
          if (Object.keys(gPts).length > 0) {
            ctx.save();
            const toPx = (p: Point2D): Point2D => ({
              x: p.x * targetW,
              y: p.y * targetH,
            });
            if (gCal) {
              const [lb, lt, rt, rb] = getGoalQuadPx(gCal, targetW, targetH);
              ctx.fillStyle = 'rgba(14, 165, 233, 0.16)';
              ctx.beginPath();
              ctx.moveTo(lb.x, lb.y);
              ctx.lineTo(lt.x, lt.y);
              ctx.lineTo(rt.x, rt.y);
              ctx.lineTo(rb.x, rb.y);
              ctx.closePath();
              ctx.fill();

              // Posts & crossbar in cyan, ground goal line in amber-gold
              ctx.strokeStyle = '#0EA5E9';
              ctx.lineWidth = 2.5;
              ctx.beginPath();
              ctx.moveTo(lb.x, lb.y);
              ctx.lineTo(lt.x, lt.y);
              ctx.moveTo(rb.x, rb.y);
              ctx.lineTo(rt.x, rt.y);
              ctx.moveTo(lt.x, lt.y);
              ctx.lineTo(rt.x, rt.y);
              ctx.stroke();

              ctx.strokeStyle = '#F59E0B';
              ctx.lineWidth = 2.5;
              ctx.beginPath();
              ctx.moveTo(lb.x, lb.y);
              ctx.lineTo(rb.x, rb.y);
              ctx.stroke();
            } else {
              ctx.strokeStyle = '#0EA5E9';
              ctx.lineWidth = 2;
              if (gPts.p1A && gPts.p1B) {
                const a = toPx(gPts.p1A);
                const b = toPx(gPts.p1B);
                ctx.beginPath();
                ctx.moveTo(a.x, a.y);
                ctx.lineTo(b.x, b.y);
                ctx.stroke();
              }
              if (gPts.p2A && gPts.p2B) {
                const a = toPx(gPts.p2A);
                const b = toPx(gPts.p2B);
                ctx.beginPath();
                ctx.moveTo(a.x, a.y);
                ctx.lineTo(b.x, b.y);
                ctx.stroke();
              }
            }

            GOAL_HANDLE_ORDER.forEach((key) => {
              const np = gPts[key];
              if (!np) return;
              const px = toPx(np);
              ctx.beginPath();
              ctx.arc(px.x, px.y, 6, 0, Math.PI * 2);
              ctx.fillStyle = '#0EA5E9';
              ctx.fill();
              ctx.lineWidth = 2;
              ctx.strokeStyle = '#FFFFFF';
              ctx.stroke();
              ctx.font = '600 12px "IBM Plex Mono", monospace';
              ctx.fillStyle = '#FFFFFF';
              ctx.fillText(GOAL_SHORT_TAGS[key], px.x + 9, px.y - 6);
            });
            ctx.restore();
          }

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
      setBallStatus(
        'Camera live. Click directly on the football inside the gridded camera frame.'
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

    if (clickMode === 'ball') {
      const rawCtx = rawCanvas.getContext('2d', { willReadFrequently: true });
      if (!rawCtx) return;
      const imgData = rawCtx.getImageData(0, 0, rawCanvas.width, rawCanvas.height);
      const { seed, message } = createBallSeedFromImageData(imgData, { x, y });
      const cell = getGridCellLabel({ x, y }, rawCanvas.width, rawCanvas.height);
      if (seed) {
        setBallSeed(seed);
        setBallCellLabel(cell);
        setBallStatus(`Ball locked in grid cell ${cell} at (${Math.round(x)}, ${Math.round(y)}) px. Ready to record.`);
        setCameraError(null);
      } else {
        setBallStatus(message);
      }
      return;
    }

    if (clickMode === 'goal') {
      const updated: GoalNormalizedPoints = { ...goalPointsNorm };
      let targetKey: GoalHandleKey;
      if (goalActiveHandle === 'auto') {
        const missing = GOAL_HANDLE_ORDER.find((k) => !updated[k]);
        if (missing) {
          targetKey = missing;
        } else {
          targetKey = GOAL_HANDLE_ORDER.reduce((best, k) => {
            const p = updated[k]!;
            const bp = updated[best]!;
            const dK = Math.hypot(p.x * canvas.width - x, p.y * canvas.height - y);
            const dBest = Math.hypot(bp.x * canvas.width - x, bp.y * canvas.height - y);
            return dK < dBest ? k : best;
          }, GOAL_HANDLE_ORDER[0]);
        }
      } else {
        targetKey = goalActiveHandle;
      }

      updated[targetKey] = {
        x: Math.max(0, Math.min(1, x / canvas.width)),
        y: Math.max(0, Math.min(1, y / canvas.height)),
      };
      const parsedHeight = goalHeightInput.trim()
        ? Number.parseFloat(goalHeightInput)
        : null;
      const { calibration: builtGoal, message } = buildGoalCalibration(
        updated,
        canvas.width,
        canvas.height,
        parsedHeight
      );
      setGoalPointsNorm(updated);
      setGoalCalibration(builtGoal);
      setGoalLastKey(targetKey);
      setGoalStatus(message);
      return;
    }

    setCalError(null);
    setCalPoints((prev) => (prev.length >= 2 ? [{ x, y }] : [...prev, { x, y }]));
  };

  const applyGoalUpdate = (
    nextPts: GoalNormalizedPoints,
    nextHeightStr: string
  ) => {
    const parsedHeight = nextHeightStr.trim()
      ? Number.parseFloat(nextHeightStr)
      : null;
    const { calibration: builtGoal, message } = buildGoalCalibration(
      nextPts,
      cameraSize.width || 1280,
      cameraSize.height || 720,
      parsedHeight
    );
    setGoalPointsNorm(nextPts);
    setGoalCalibration(builtGoal);
    setGoalStatus(message);
  };

  const handleNudgeGoalPoint = (dxPx: number, dyPx: number) => {
    const w = cameraSize.width || 1280;
    const h = cameraSize.height || 720;
    let targetKey: GoalHandleKey | null = null;
    if (goalActiveHandle === 'auto') {
      if (goalLastKey && goalPointsNorm[goalLastKey]) {
        targetKey = goalLastKey;
      } else {
        const setKeys = GOAL_HANDLE_ORDER.filter((k) => Boolean(goalPointsNorm[k]));
        targetKey = setKeys.length ? setKeys[setKeys.length - 1] : null;
      }
    } else if (goalPointsNorm[goalActiveHandle]) {
      targetKey = goalActiveHandle;
    }
    if (!targetKey || !goalPointsNorm[targetKey]) {
      setGoalStatus('Place a goalpost point on the gridded frame before nudging.');
      return;
    }
    const cur = goalPointsNorm[targetKey]!;
    const nextPts: GoalNormalizedPoints = {
      ...goalPointsNorm,
      [targetKey]: {
        x: Math.max(0, Math.min(1, (cur.x * w + dxPx) / w)),
        y: Math.max(0, Math.min(1, (cur.y * h + dyPx) / h)),
      },
    };
    setGoalLastKey(targetKey);
    applyGoalUpdate(nextPts, goalHeightInput);
  };

  const handleUndoGoalPoint = () => {
    const setKeys = GOAL_HANDLE_ORDER.filter((k) => Boolean(goalPointsNorm[k]));
    if (!setKeys.length) return;
    const removeKey =
      goalLastKey && goalPointsNorm[goalLastKey]
        ? goalLastKey
        : setKeys[setKeys.length - 1];
    const nextPts: GoalNormalizedPoints = { ...goalPointsNorm };
    delete nextPts[removeKey];
    setGoalLastKey(null);
    applyGoalUpdate(nextPts, goalHeightInput);
  };

  const handleClearGoal = () => {
    setGoalPointsNorm({});
    setGoalCalibration(null);
    setGoalLastKey(null);
    setGoalStatus(
      'Goal calibration cleared. Select "Select Goal Post" and click both boundaries of Post 1 and Post 2.'
    );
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
    if (!ballSeed) {
      setCameraError(
        'Click the football on the gridded camera frame first so tracking locks onto your ball.'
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
    setCalibration(null);
    setCalPoints([]);
    setCalError(null);
  };

  const handleRunAnalysis = async () => {
    if (!videoUrl) return;
    if (!ballSeed) {
      setAnalysisError('Click the football on the gridded camera frame before analysing.');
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

  const handleResetVisitor = () => {
    if (playbackVideoRef.current) {
      playbackVideoRef.current.pause();
    }
    setVideoUrl(null);
    setVideoMeta(null);
    setReport(null);
    setAnalysisError(null);
    setCurrentTimeSec(0);
    setIsPlaying(false);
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

    if (showCalLine && goalCalibration) {
      const [lb, lt, rt, rb] = getGoalQuadPx(
        goalCalibration,
        canvas.width,
        canvas.height
      );
      ctx.save();
      ctx.strokeStyle = '#0EA5E9';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(lb.x, lb.y);
      ctx.lineTo(lt.x, lt.y);
      ctx.moveTo(rb.x, rb.y);
      ctx.lineTo(rt.x, rt.y);
      ctx.moveTo(lt.x, lt.y);
      ctx.lineTo(rt.x, rt.y);
      ctx.stroke();

      ctx.strokeStyle = '#F59E0B';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(lb.x, lb.y);
      ctx.lineTo(rb.x, rb.y);
      ctx.stroke();

      const crossPt = report?.goalDetection?.crossingPoint;
      if (crossPt) {
        const isGoal = report?.goalDetection?.status === 'GOAL';
        ctx.strokeStyle = isGoal ? '#22C55E' : '#F97316';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(crossPt.x - 8, crossPt.y - 8);
        ctx.lineTo(crossPt.x + 8, crossPt.y + 8);
        ctx.moveTo(crossPt.x + 8, crossPt.y - 8);
        ctx.lineTo(crossPt.x - 8, crossPt.y + 8);
        ctx.stroke();
      }
      ctx.restore();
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
    showCalLine,
    calibration,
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

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[356px_minmax(0,1fr)] gap-6 items-start">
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
            <span className="text-xs text-slate-500">Live recording only</span>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed mb-3">
            Mount the camera on a fixed tripod (USB webcam or smartphone via DroidCam / Iriun). Click directly on the football inside the gridded camera frame, then start recording ~1 s before the kick so the background model settles.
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
                <button
                  type="button"
                  onClick={handleStartRecording}
                  className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold text-white bg-emerald-600 rounded-md hover:bg-emerald-700 transition-colors"
                >
                  <Video className="w-3.5 h-3.5" />
                  Start Recording Kick
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleStopRecording}
                  className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold text-white bg-rose-600 rounded-md hover:bg-rose-700 transition-colors font-mono tabular-nums"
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

        {/* Step 2: Click on Gridded Frame (Ball Selection & Optional Calibration) */}
        <section className="p-5">
          <div className="flex items-center justify-between gap-2 mb-2.5">
            <h2 className="text-sm font-semibold text-slate-900">
              2. Gridded Frame Target
            </h2>
            <span className="text-xs text-slate-500">
              {ballSeed ? `Ball locked (${ballCellLabel ?? 'set'})` : 'Click ball on grid'}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md mb-3">
            <button
              type="button"
              onClick={() => setClickMode('ball')}
              className={`inline-flex items-center justify-center gap-1 px-1.5 py-1.5 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                clickMode === 'ball'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Crosshair className="w-3 h-3 shrink-0" />
              Select Ball
            </button>
            <button
              type="button"
              onClick={() => setClickMode('goal')}
              className={`inline-flex items-center justify-center gap-1 px-1.5 py-1.5 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                clickMode === 'goal'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Target className="w-3 h-3 shrink-0" />
              Select Goal Post
            </button>
            <button
              type="button"
              onClick={() => setClickMode('calibrate')}
              className={`inline-flex items-center justify-center gap-1 px-1.5 py-1.5 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                clickMode === 'calibrate'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Ruler className="w-3 h-3 shrink-0" />
              Calibrate Length
            </button>
          </div>

          {clickMode === 'ball' ? (
            <div className="space-y-2.5">
              <p className="text-xs text-slate-600 leading-relaxed">
                Click the football anywhere on the gridded camera frame on the right. Ball size and colour are detected automatically — no radius input needed.
              </p>
              <p className="text-xs text-slate-700 bg-slate-50 border border-slate-200 rounded p-2.5 leading-relaxed">
                {ballStatus}
              </p>
              {ballSeed && (
                <button
                  type="button"
                  onClick={() => {
                    setBallSeed(null);
                    setBallCellLabel(null);
                    setBallStatus('Ball cleared. Click the football on the gridded camera frame.');
                  }}
                  className="text-xs text-slate-600 hover:text-slate-900 underline"
                >
                  Clear ball selection
                </button>
              )}
            </div>
          ) : clickMode === 'goal' ? (
            <div className="space-y-3">
              <p className="text-xs text-slate-600 leading-relaxed">
                Click the visible bottom &amp; top boundaries of both goalposts on the live camera frame (4 points total). Works from tilted side-angled camera positions.
              </p>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Point to place / adjust
                  </label>
                  <select
                    value={goalActiveHandle}
                    onChange={(e) =>
                      setGoalActiveHandle(e.target.value as 'auto' | GoalHandleKey)
                    }
                    className="w-full px-2 py-1.5 text-xs border border-slate-300 rounded-md bg-white focus:outline-none focus:border-sky-600"
                  >
                    <option value="auto">Auto (next / nearest)</option>
                    {GOAL_HANDLE_ORDER.map((k) => (
                      <option key={k} value={k}>
                        {GOAL_HANDLE_LABELS[k]}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Goal Height (m, optional)
                  </label>
                  <input
                    type="number"
                    step="0.05"
                    min="0.1"
                    value={goalHeightInput}
                    onChange={(e) => {
                      const val = e.target.value;
                      setGoalHeightInput(val);
                      if (Object.keys(goalPointsNorm).length === 4) {
                        applyGoalUpdate(goalPointsNorm, val);
                      }
                    }}
                    placeholder="Optional"
                    className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:border-sky-600"
                  />
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                <button
                  type="button"
                  onClick={() => handleNudgeGoalPoint(-3, 0)}
                  className="px-2 py-1 text-[11px] font-mono text-slate-700 bg-slate-100 rounded hover:bg-slate-200"
                >
                  ◀ 3px
                </button>
                <button
                  type="button"
                  onClick={() => handleNudgeGoalPoint(3, 0)}
                  className="px-2 py-1 text-[11px] font-mono text-slate-700 bg-slate-100 rounded hover:bg-slate-200"
                >
                  ▶ 3px
                </button>
                <button
                  type="button"
                  onClick={() => handleNudgeGoalPoint(0, -3)}
                  className="px-2 py-1 text-[11px] font-mono text-slate-700 bg-slate-100 rounded hover:bg-slate-200"
                >
                  ▲ 3px
                </button>
                <button
                  type="button"
                  onClick={() => handleNudgeGoalPoint(0, 3)}
                  className="px-2 py-1 text-[11px] font-mono text-slate-700 bg-slate-100 rounded hover:bg-slate-200"
                >
                  ▼ 3px
                </button>
                <button
                  type="button"
                  onClick={handleUndoGoalPoint}
                  className="px-2 py-1 text-[11px] font-medium text-slate-700 bg-slate-100 rounded hover:bg-slate-200"
                >
                  Undo
                </button>
                <button
                  type="button"
                  onClick={handleClearGoal}
                  className="px-2 py-1 text-[11px] font-medium text-rose-700 bg-rose-50 rounded hover:bg-rose-100"
                >
                  Clear Goal
                </button>
              </div>

              <p
                className={`text-xs rounded p-2.5 border leading-relaxed ${
                  goalCalibration
                    ? 'text-sky-900 bg-sky-50 border-sky-200'
                    : 'text-slate-700 bg-slate-50 border-slate-200'
                }`}
              >
                {goalStatus}
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              <p className="text-xs text-slate-600 leading-relaxed">
                Click two endpoints of a known physical distance on the gridded camera frame ({calPoints.length}/2 clicked). Leave empty to display speed strictly in px/s.
              </p>
              <div className="grid grid-cols-2 gap-2.5">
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
                    placeholder="e.g. 2.44"
                    className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:border-emerald-600"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-600 mb-1">
                    Reference Label
                  </label>
                  <input
                    type="text"
                    value={referenceLabelInput}
                    onChange={(e) => setReferenceLabelInput(e.target.value)}
                    placeholder="e.g. 1m tape"
                    className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded-md focus:outline-none focus:border-emerald-600"
                  />
                </div>
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={calPoints.length !== 2}
                  onClick={handleApplyCalibration}
                  className="flex-1 px-3 py-1.5 text-xs font-semibold text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors disabled:opacity-40"
                >
                  Apply Calibration
                </button>
                <button
                  type="button"
                  onClick={handleClearCalibration}
                  className="px-3 py-1.5 text-xs font-medium text-slate-600 bg-slate-100 rounded-md hover:bg-slate-200 transition-colors"
                >
                  Clear
                </button>
              </div>
              {calError && <p className="text-xs text-rose-700">{calError}</p>}
              {calibration && (
                <div className="pt-2 border-t border-slate-100 space-y-1 text-xs">
                  <div className="flex justify-between font-mono tabular-nums text-slate-800">
                    <span className="text-slate-500 font-sans">Scale ratio</span>
                    <span>{calibration.pixelToMetreRatio.toFixed(5)} m/px</span>
                  </div>
                  <p className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded p-2 leading-relaxed">
                    {PERSPECTIVE_LIMITATION_NOTE}
                  </p>
                </div>
              )}
            </div>
          )}
        </section>

        {/* Step 3: Analyse Single Kick & Reset */}
        <section className="p-5">
          <h2 className="text-sm font-semibold text-slate-900 mb-3">
            3. Analyse Single Kick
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
              disabled={!videoUrl || !ballSeed || isAnalysing}
              onClick={handleRunAnalysis}
              className="w-full px-4 py-2.5 text-xs font-semibold text-white bg-emerald-600 rounded-md hover:bg-emerald-700 transition-colors disabled:opacity-45 disabled:cursor-not-allowed"
            >
              {isAnalysing ? 'Analysing Recorded Kick...' : 'Analyse Penalty Kick'}
            </button>

            <button
              type="button"
              onClick={handleResetVisitor}
              className="w-full inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-slate-700 bg-slate-100 rounded-md hover:bg-slate-200 transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset for Next Visitor
            </button>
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
            <div className="flex items-center gap-2 text-xs text-slate-600">
              <span className="font-semibold text-slate-900">
                {videoUrl ? 'Recorded Kick Replay' : 'Gridded Camera Frame'}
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
                    Activate your stationary camera to display the live feed inside this 12×8 grid, then click directly on the football to lock tracking onto it.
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
                  {clickMode === 'ball'
                    ? ballSeed
                      ? `Ball locked (${ballCellLabel}) — click anywhere on the grid to re-select`
                      : 'Click directly on the football inside the grid'
                    : clickMode === 'goal'
                      ? goalCalibration
                        ? 'Goalposts calibrated — click near any corner (or choose a point) to adjust'
                        : `Select Goal Post — click ${
                            GOAL_HANDLE_LABELS[
                              GOAL_HANDLE_ORDER.find((k) => !goalPointsNorm[k]) ?? 'p1A'
                            ]
                          } (${Object.keys(goalPointsNorm).length}/4)`
                      : `Calibration mode — click point ${calPoints.length < 2 ? calPoints.length + 1 : 1} of 2`}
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

            {report.goalDetection && (
              <section
                className={`border rounded-lg p-4 ${
                  report.goalDetection.status === 'GOAL'
                    ? 'bg-emerald-50 border-emerald-200'
                    : report.goalDetection.status === 'UNCERTAIN'
                      ? 'bg-amber-50 border-amber-200'
                      : report.goalDetection.status === 'NO_GOAL'
                        ? 'bg-rose-50 border-rose-200'
                        : 'bg-slate-50 border-slate-200'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <span className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                      Goal Detection
                    </span>
                    <span
                      className={`px-2 py-0.5 text-xs font-mono font-bold rounded ${
                        report.goalDetection.status === 'GOAL'
                          ? 'bg-emerald-600 text-white'
                          : report.goalDetection.status === 'UNCERTAIN'
                            ? 'bg-amber-600 text-white'
                            : report.goalDetection.status === 'NO_GOAL'
                              ? 'bg-rose-600 text-white'
                              : 'bg-slate-600 text-white'
                      }`}
                    >
                      {report.goalDetection.status}
                    </span>
                    {report.goalDetection.spotLabel && (
                      <span className="text-xs font-medium text-slate-800">
                        · {report.goalDetection.spotLabel}
                      </span>
                    )}
                  </div>
                  <span className="text-xs font-mono text-slate-600">
                    Confidence: {report.goalDetection.confidence}
                  </span>
                </div>
                <p className="text-xs text-slate-800 mt-1.5 leading-relaxed">
                  {report.goalDetection.reason}
                </p>
                {report.goalDetection.limitations.length > 0 && (
                  <ul className="mt-2 space-y-0.5 text-[11px] text-slate-600 list-disc pl-4">
                    {report.goalDetection.limitations.map((lim, idx) => (
                      <li key={idx}>{lim}</li>
                    ))}
                  </ul>
                )}
              </section>
            )}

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
                  Activate camera · Click the football inside the gridded frame · Start Recording (~1 s before kick) · Take one kick · Stop &amp; Analyse · Reset for next visitor.
                </p>
              </div>
              <span className="text-xs font-mono text-slate-500">
                {goalCalibration
                  ? 'Goalposts calibrated (perspective-aware)'
                  : 'Optional: calibrate goalposts under Select Goal Post'}
              </span>
            </div>
          </section>
        )}
      </div>
    </div>
  );
};
