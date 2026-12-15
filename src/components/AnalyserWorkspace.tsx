import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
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
  BoothResultAnalysis,
  CalibrationData,
  FrameRecord,
  PersonSeed,
  Point2D,
  TwoPostGoalLine,
} from '../types/analysis';
import { createBallSeedFromImageData } from '../lib/ballTracker';
import {
  BOOTH_CONFIG,
  appendTodayBoothScore,
  computeRankToday,
  evaluateTwoPostKick,
  getGoalLinePointsPx,
  loadTodayBoothScores,
} from '../lib/boothAnalysis';
import {
  PERSPECTIVE_LIMITATION_NOTE,
  pxPerSecToKmPerH,
  pxPerSecToMPerSec,
} from '../lib/kinematics';
import { runBrowserPenaltyAnalysis } from '../lib/visionEngine';
import { KinematicsChart } from './KinematicsChart';

type ClickMode = 'goal' | 'ball' | 'person';

const GRID_COLS = 12;
const GRID_ROWS = 8;

function drawTwoPostGoalOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  goalPointsNorm: Point2D[],
  boothResult?: BoothResultAnalysis | null
): void {
  if (goalPointsNorm.length === 0) return;

  ctx.save();
  const pxPts = goalPointsNorm.map((p) => ({ x: p.x * width, y: p.y * height }));

  if (pxPts.length === 2) {
    // Two-post goal line segment (Left post -> Right post)
    ctx.strokeStyle = '#0EA5E9';
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(pxPts[0].x, pxPts[0].y);
    ctx.lineTo(pxPts[1].x, pxPts[1].y);
    ctx.stroke();

    // Subtle ticks at Left corner (0.30) and Right corner (0.70) thresholds
    const dx = pxPts[1].x - pxPts[0].x;
    const dy = pxPts[1].y - pxPts[0].y;
    const len = Math.max(1, Math.hypot(dx, dy));
    const nx = -dy / len;
    const ny = dx / len;
    ctx.strokeStyle = 'rgba(224, 242, 254, 0.7)';
    ctx.lineWidth = 1.5;
    for (const frac of [
      BOOTH_CONFIG.GOAL_LEFT_CORNER_MAX_T,
      BOOTH_CONFIG.GOAL_RIGHT_CORNER_MIN_T,
    ]) {
      const mx = pxPts[0].x + dx * frac;
      const my = pxPts[0].y + dy * frac;
      ctx.beginPath();
      ctx.moveTo(mx - nx * 7, my - ny * 7);
      ctx.lineTo(mx + nx * 7, my + ny * 7);
      ctx.stroke();
    }
  }

  const labels = ['Left post', 'Right post'];
  pxPts.forEach((pt, idx) => {
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = '#0EA5E9';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#FFFFFF';
    ctx.stroke();

    const tag = labels[idx] ?? `Post ${idx + 1}`;
    ctx.font = '600 12px "IBM Plex Mono", monospace';
    const tw = ctx.measureText(tag).width;
    const lx = Math.max(8, Math.min(width - tw - 14, pt.x + 10));
    const ly = Math.max(22, pt.y - 10);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
    ctx.fillRect(lx - 5, ly - 13, tw + 10, 18);
    ctx.fillStyle = '#E0F2FE';
    ctx.fillText(tag, lx, ly);
  });

  if (boothResult && boothResult.crossingXY) {
    const { x: cx, y: cy } = boothResult.crossingXY;
    const color = boothResult.verdict === 'GOAL' ? '#10B981' : '#F59E0B';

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
      boothResult.verdict === 'GOAL'
        ? `GOAL · ${boothResult.detailLabel}`
        : 'WIDE';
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
  const col = Math.max(
    0,
    Math.min(GRID_COLS - 1, Math.floor((pt.x / width) * GRID_COLS))
  );
  const row = Math.max(
    0,
    Math.min(GRID_ROWS - 1, Math.floor((pt.y / height) * GRID_ROWS))
  );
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

  // Two-post goal line (left post, then right post at the same height)
  const [clickMode, setClickMode] = useState<ClickMode>('goal');
  const [goalPointsNorm, setGoalPointsNorm] = useState<Point2D[]>([]);
  const [goalWidthInput, setGoalWidthInput] = useState('2.00');
  const [goalLocked, setGoalLocked] = useState(false);
  const [goalError, setGoalError] = useState<string | null>(null);
  const [hoverPoint, setHoverPoint] = useState<Point2D | null>(null);

  // Per-visitor selections (Ball required, Kicker optional for pose overlay)
  const [ballSeed, setBallSeed] = useState<BallSeed | null>(null);
  const [ballCellLabel, setBallCellLabel] = useState<string | null>(null);
  const [ballStatus, setBallStatus] = useState<string>(
    'Click on the ball inside the gridded camera frame.'
  );
  const [personSeed, setPersonSeed] = useState<PersonSeed | null>(null);
  const [personCellLabel, setPersonCellLabel] = useState<string | null>(null);

  // Analysis & Result screen options
  const [sampleFps, setSampleFps] = useState(15);
  const [keypointConf, setKeypointConf] = useState(0.5);
  const [showRankToday, setShowRankToday] = useState<boolean>(
    BOOTH_CONFIG.SHOW_RANK_TODAY_DEFAULT
  );
  const [todayScores, setTodayScores] = useState<number[]>(() =>
    loadTodayBoothScores()
  );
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
  const [showGoalLine, setShowGoalLine] = useState(true);

  const liveVideoRef = useRef<HTMLVideoElement | null>(null);
  const playbackVideoRef = useRef<HTMLVideoElement | null>(null);
  const gridCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rawFrameCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const recordTimerRef = useRef<number | null>(null);

  const parsedGoalWidthM = Number.parseFloat(goalWidthInput);
  const twoPostGoalLine: TwoPostGoalLine | null = useMemo(() => {
    if (
      goalPointsNorm.length !== 2 ||
      !Number.isFinite(parsedGoalWidthM) ||
      parsedGoalWidthM <= 0
    ) {
      return null;
    }
    const pxDist = Math.hypot(
      (goalPointsNorm[1].x - goalPointsNorm[0].x) * cameraSize.width,
      (goalPointsNorm[1].y - goalPointsNorm[0].y) * cameraSize.height
    );
    if (pxDist < 12) return null;
    return {
      leftPostNorm: goalPointsNorm[0],
      rightPostNorm: goalPointsNorm[1],
      goalWidthM: parsedGoalWidthM,
      refFrameSize: [cameraSize.width, cameraSize.height],
    };
  }, [goalPointsNorm, parsedGoalWidthM, cameraSize.width, cameraSize.height]);

  // Derived pixel-to-metre calibration directly from the two-post goal line
  const derivedCalibration: CalibrationData | null = useMemo(() => {
    if (!twoPostGoalLine) return null;
    const { leftPost, rightPost, lengthPx, pixelToMetreRatio } =
      getGoalLinePointsPx(twoPostGoalLine, cameraSize.width, cameraSize.height);
    return {
      pointA: leftPost,
      pointB: rightPost,
      knownLengthM: twoPostGoalLine.goalWidthM,
      referenceLabel: 'Goal width (left to right post)',
      referenceLengthPx: lengthPx,
      pixelToMetreRatio,
    };
  }, [twoPostGoalLine, cameraSize.width, cameraSize.height]);

  const drawStateRef = useRef({
    showGrid,
    goalPointsNorm,
    ballSeed,
    ballCellLabel,
    personSeed,
    personCellLabel,
    hoverPoint,
    clickMode,
    frameFrozen,
    isRecording,
  });
  drawStateRef.current = {
    showGrid,
    goalPointsNorm,
    ballSeed,
    ballCellLabel,
    personSeed,
    personCellLabel,
    hoverPoint,
    clickMode,
    frameFrozen,
    isRecording,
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

  // Re-evaluate booth result immediately if goal width changes after analysis
  useEffect(() => {
    setReport((prev) => {
      if (!prev || !twoPostGoalLine) return prev;
      const ballDets = prev.frames.flatMap((f) => (f.ball ? [f.ball] : []));
      const { pixelToMetreRatio } = getGoalLinePointsPx(
        twoPostGoalLine,
        prev.width,
        prev.height
      );
      const peakKmh =
        prev.ballSummary.peakSpeedPxS !== null
          ? prev.ballSummary.peakSpeedPxS * pixelToMetreRatio * 3.6
          : 0;
      const recalculated = evaluateTwoPostKick({
        detections: ballDets,
        goalLine: twoPostGoalLine,
        frameWidth: prev.width,
        frameHeight: prev.height,
        ballSeedXY: ballSeed?.point ?? null,
        ballSeedFrameSize: ballSeed
          ? [ballSeed.frameWidth, ballSeed.frameHeight]
          : null,
        peakSpeedKmh: peakKmh,
        todayScores: todayScores.slice(0, Math.max(0, todayScores.length - 1)),
      });
      return {
        ...prev,
        boothResult: {
          ...recalculated,
          rankTodayText:
            recalculated.verdict === 'GOAL'
              ? computeRankToday(recalculated.breakdown.score, todayScores).text
              : null,
        },
      };
    });
  }, [twoPostGoalLine, ballSeed, todayScores]);

  // Continuous live gridded camera frame renderer
  useEffect(() => {
    if (videoUrl) return;
    let rafId = 0;

    const render = () => {
      const canvas = gridCanvasRef.current;
      const rawCanvas = rawFrameCanvasRef.current;
      const video = liveVideoRef.current;

      if (canvas && rawCanvas) {
        const {
          showGrid: gridOn,
          goalPointsNorm: gPts,
          ballSeed: seed,
          ballCellLabel: cellTag,
          personSeed: pSeed,
          personCellLabel: pCellTag,
          hoverPoint: hover,
          clickMode: mode,
          frameFrozen: frozen,
          isRecording: rec,
        } = drawStateRef.current;

        const hasLiveFrame =
          cameraActive &&
          video &&
          video.readyState >= 2 &&
          video.videoWidth > 0 &&
          video.videoHeight > 0;

        const targetW = hasLiveFrame ? video.videoWidth : rawCanvas.width || 1280;
        const targetH = hasLiveFrame ? video.videoHeight : rawCanvas.height || 720;

        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
          setCameraSize({ width: targetW, height: targetH });
        }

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

          if (cameraActive && rawCanvas.width > 0 && rawCanvas.height > 0) {
            ctx.drawImage(rawCanvas, 0, 0, targetW, targetH);
          } else {
            ctx.fillStyle = '#0F172A';
            ctx.fillRect(0, 0, targetW, targetH);
          }

          if (gridOn) {
            const cellW = targetW / GRID_COLS;
            const cellH = targetH / GRID_ROWS;

            if (hover && cameraActive && !rec) {
              const hc = Math.max(
                0,
                Math.min(GRID_COLS - 1, Math.floor(hover.x / cellW))
              );
              const hr = Math.max(
                0,
                Math.min(GRID_ROWS - 1, Math.floor(hover.y / cellH))
              );
              ctx.fillStyle =
                mode === 'ball'
                  ? 'rgba(16, 185, 129, 0.16)'
                  : mode === 'person'
                    ? 'rgba(245, 158, 11, 0.16)'
                    : 'rgba(14, 165, 233, 0.16)';
              ctx.fillRect(hc * cellW, hr * cellH, cellW, cellH);
              ctx.strokeStyle =
                mode === 'ball'
                  ? 'rgba(52, 211, 153, 0.85)'
                  : mode === 'person'
                    ? 'rgba(251, 191, 36, 0.9)'
                    : 'rgba(56, 189, 248, 0.9)';
              ctx.lineWidth = 2;
              ctx.strokeRect(hc * cellW + 1, hr * cellH + 1, cellW - 2, cellH - 2);
            }

            ctx.save();
            ctx.strokeStyle = cameraActive
              ? 'rgba(248, 250, 252, 0.30)'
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

          // Two-post goal line overlay
          drawTwoPostGoalOverlay(ctx, targetW, targetH, gPts, null);

          // Optional kicker overlay
          if (pSeed) {
            ctx.save();
            const px = pSeed.point.x;
            const py = pSeed.point.y;
            ctx.strokeStyle = '#F59E0B';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.arc(px, py, 18, 0, Math.PI * 2);
            ctx.stroke();

            const tag = pCellTag ? `KICKER · ${pCellTag}` : 'KICKER';
            ctx.font = '600 13px "IBM Plex Mono", monospace';
            const tw = ctx.measureText(tag).width;
            const tx = Math.min(targetW - tw - 16, px + 22);
            const ty = Math.max(26, py - 8);
            ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
            ctx.fillRect(tx - 6, ty - 14, tw + 12, 20);
            ctx.fillStyle = '#FBBF24';
            ctx.fillText(tag, tx, ty + 1);
            ctx.restore();
          }

          // Locked ball overlay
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
        'Camera live. Set left post then right post, then click on the ball.'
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

    if (clickMode === 'goal') {
      if (goalLocked) {
        setGoalError('Goal line is locked. Unlock it to re-click the two posts.');
        return;
      }
      setGoalError(null);
      const ptNorm: Point2D = {
        x: Math.max(0, Math.min(1, x / canvas.width)),
        y: Math.max(0, Math.min(1, y / canvas.height)),
      };
      const next =
        goalPointsNorm.length >= 2 ? [ptNorm] : [...goalPointsNorm, ptNorm];
      setGoalPointsNorm(next);
      if (next.length === 2) {
        const pxDist = Math.hypot(
          (next[1].x - next[0].x) * canvas.width,
          (next[1].y - next[0].y) * canvas.height
        );
        if (pxDist < 12) {
          setGoalError('Click two distinct points: left post, then right post.');
          return;
        }
        setGoalLocked(true);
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
        setBallStatus(
          `Ball locked in cell ${cell} at (${Math.round(x)}, ${Math.round(y)}) px. Ready to record.`
        );
        setCameraError(null);
      } else {
        setBallStatus(message);
      }
      return;
    }

    const cell = getGridCellLabel({ x, y }, rawCanvas.width, rawCanvas.height);
    setPersonSeed({
      point: { x, y },
      frameWidth: rawCanvas.width,
      frameHeight: rawCanvas.height,
    });
    setPersonCellLabel(cell);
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

  const handleClearGoal = () => {
    setGoalLocked(false);
    setGoalPointsNorm([]);
    setGoalError(null);
    setClickMode('goal');
  };

  const handleStartRecording = () => {
    if (!cameraActive || !streamRef.current) {
      setCameraError('Camera failed to open. Activate the stationary camera first.');
      return;
    }
    if (!twoPostGoalLine) {
      setCameraError(
        'Set the goal first: click left post, then right post (at the same height), and enter a valid goal width.'
      );
      return;
    }
    if (!ballSeed) {
      setCameraError('Click on the ball inside the gridded camera frame first.');
      return;
    }
    setCameraError(null);
    setAnalysisError(null);
    setReport(null);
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

  const handleRunAnalysis = async () => {
    if (!videoUrl) return;
    if (!twoPostGoalLine) {
      setAnalysisError(
        'Set the goal line (left post, then right post) before analysing.'
      );
      return;
    }
    if (!ballSeed) {
      setAnalysisError('Click on the ball before analysing.');
      return;
    }

    setReport(null);
    setIsAnalysing(true);
    setAnalysisError(null);
    setAnalysisProgress({
      current: 0,
      total: 1,
      message: 'Analysing two-post crossing, ball speed & score breakdown...',
    });

    try {
      const result = await runBrowserPenaltyAnalysis({
        videoUrl,
        ballSeed,
        personSeed,
        calibration: derivedCalibration,
        twoPostGoalLine,
        todayScores,
        sampleFps,
        keypointConfThreshold: keypointConf,
        onProgress: (p) => setAnalysisProgress(p),
      });

      if (result.boothResult && !result.scorecard.kickAgain) {
        const updatedScores = appendTodayBoothScore(
          result.boothResult.breakdown.score
        );
        setTodayScores(updatedScores);
        result.boothResult = {
          ...result.boothResult,
          rankTodayText:
            result.boothResult.verdict === 'GOAL'
              ? computeRankToday(
                  result.boothResult.breakdown.score,
                  updatedScores
                ).text
              : null,
        };
      } else if (result.boothResult && result.scorecard.kickAgain) {
        result.boothResult = {
          ...result.boothResult,
          rankTitle: 'KICK AGAIN',
          rankTodayText: null,
        };
      }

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
          : 'Computer-vision analysis failed. Run python_prototype/penalty_booth.py locally if offline.'
      );
    } finally {
      setIsAnalysing(false);
      setAnalysisProgress(null);
    }
  };

  const handleNextVisitor = () => {
    if (playbackVideoRef.current) {
      playbackVideoRef.current.pause();
    }
    // Keep the locked two-post goal line; clear per-visitor ball, kicker & previous clip
    setBallSeed(null);
    setBallCellLabel(null);
    setBallStatus('Next visitor: click on the ball inside the gridded frame.');
    setPersonSeed(null);
    setPersonCellLabel(null);
    setVideoUrl(null);
    setVideoMeta(null);
    setReport(null);
    setAnalysisError(null);
    setCurrentTimeSec(0);
    setIsPlaying(false);
    setClickMode(twoPostGoalLine ? 'ball' : 'goal');
  };

  const activeFrame: FrameRecord | null = useMemo(() => {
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

  // Draw CV overlays on recorded replay canvas
  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas || !videoMeta) return;
    canvas.width = videoMeta.width;
    canvas.height = videoMeta.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (showGoalLine && goalPointsNorm.length > 0) {
      drawTwoPostGoalOverlay(
        ctx,
        canvas.width,
        canvas.height,
        goalPointsNorm,
        report?.boothResult ?? null
      );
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
          const kmh = pxPerSecToKmPerH(spd, derivedCalibration);
          label =
            kmh !== null
              ? `${kmh.toFixed(1)} km/h`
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
      ctx.restore();
    }
  }, [
    videoMeta,
    report,
    activeFrame,
    showPose,
    showBall,
    showGoalLine,
    derivedCalibration,
    goalPointsNorm,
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
  const peakBallMs = pxPerSecToMPerSec(peakBallPxS, derivedCalibration);
  const peakBallKmh = pxPerSecToKmPerH(peakBallPxS, derivedCalibration);
  const readyToRecord =
    cameraActive && Boolean(twoPostGoalLine) && Boolean(ballSeed);
  const boothResult = report?.boothResult ?? null;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[364px_minmax(0,1fr)] gap-6 items-start">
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
              Live feed only
            </span>
          </div>
          <p className="text-xs text-slate-600 leading-relaxed mb-3">
            Mount one stationary camera at the side of the goal. Set left post then right post, click the ball, and record one penalty kick per visitor.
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
                    <span
                      className={
                        twoPostGoalLine
                          ? 'text-sky-700 font-medium'
                          : 'text-slate-500'
                      }
                    >
                      {twoPostGoalLine ? '✓ 2-Post Goal' : '○ 2-Post Goal'}
                    </span>
                    <span aria-hidden="true">·</span>
                    <span
                      className={
                        ballSeed
                          ? 'text-emerald-700 font-medium'
                          : 'text-slate-500'
                      }
                    >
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

        {/* Step 2: Two-Post Goal Line */}
        <section className="p-5">
          <div className="flex items-center justify-between gap-2 mb-2.5">
            <h2 className="text-sm font-semibold text-slate-900">
              2. Two-Post Goal Line
            </h2>
            <span
              className={`text-xs font-mono tabular-nums whitespace-nowrap ${
                twoPostGoalLine ? 'text-sky-700 font-semibold' : 'text-slate-500'
              }`}
            >
              {goalPointsNorm.length}/2 posts
            </span>
          </div>

          <p className="text-xs text-slate-600 leading-relaxed mb-3">
            Click exactly two points on the frame: <span className="font-medium text-slate-900">left post, then right post (at the same height)</span>. Outcomes are strictly GOAL, WIDE, or MISS.
          </p>

          <div className="space-y-3">
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">
                Goal width between posts (m)
              </label>
              <input
                type="number"
                step="0.05"
                min="0.10"
                value={goalWidthInput}
                onChange={(e) => setGoalWidthInput(e.target.value)}
                placeholder="2.00"
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:border-sky-600"
              />
              <p className="text-[11px] text-slate-500 mt-1">
                Real distance in metres between left post and right post (`--goal-width`).
              </p>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => {
                  setGoalLocked(false);
                  setClickMode('goal');
                }}
                className={`inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                  clickMode === 'goal' && !goalLocked
                    ? 'bg-sky-50 border-sky-600 text-sky-900'
                    : 'bg-slate-100 border-transparent text-slate-700 hover:bg-slate-200'
                }`}
              >
                {goalLocked ? (
                  <>
                    <Unlock className="w-3.5 h-3.5" />
                    Redo Posts
                  </>
                ) : (
                  <>
                    <Lock className="w-3.5 h-3.5" />
                    Click 2 Posts
                  </>
                )}
              </button>
              <button
                type="button"
                disabled={goalPointsNorm.length === 0}
                onClick={handleClearGoal}
                className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap"
              >
                Clear Goal
              </button>
            </div>

            {derivedCalibration && (
              <dl className="divide-y divide-slate-100 border-y border-slate-100 text-xs">
                <div className="py-1.5 flex items-baseline justify-between gap-3">
                  <dt className="text-slate-500">Goal line span</dt>
                  <dd className="font-mono tabular-nums text-slate-900">
                    {derivedCalibration.referenceLengthPx.toFixed(0)} px ·{' '}
                    {derivedCalibration.knownLengthM.toFixed(2)} m
                  </dd>
                </div>
                <div className="py-1.5 flex items-baseline justify-between gap-3">
                  <dt className="text-slate-500">Scale ratio</dt>
                  <dd className="font-mono tabular-nums text-slate-900">
                    {derivedCalibration.pixelToMetreRatio.toFixed(5)} m/px
                  </dd>
                </div>
              </dl>
            )}

            {goalError && (
              <p className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded p-2">
                {goalError}
              </p>
            )}
          </div>
        </section>

        {/* Step 3: Click Ball (& Optional Kicker) */}
        <section className="p-5">
          <div className="flex items-center justify-between gap-2 mb-2.5">
            <h2 className="text-sm font-semibold text-slate-900">
              3. Ball &amp; Visitor Setup
            </h2>
            <span className="text-xs text-slate-500 whitespace-nowrap">
              Per visitor
            </span>
          </div>

          <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md mb-3">
            <button
              type="button"
              onClick={() => setClickMode('ball')}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                clickMode === 'ball'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Click Ball (Req.)
            </button>
            <button
              type="button"
              onClick={() => setClickMode('person')}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                clickMode === 'person'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Kicker (Opt.)
            </button>
          </div>

          <dl className="divide-y divide-slate-100 border-y border-slate-100 text-xs mb-3">
            <div className="py-2 flex items-center justify-between gap-2">
              <dt className="text-slate-600">Ball</dt>
              <dd className="flex items-center gap-2 font-mono tabular-nums">
                <span
                  className={
                    ballSeed ? 'text-emerald-700 font-medium' : 'text-slate-400'
                  }
                >
                  {ballSeed ? `✓ Cell ${ballCellLabel}` : '○ Not set'}
                </span>
                {ballSeed && (
                  <button
                    type="button"
                    onClick={() => {
                      setBallSeed(null);
                      setBallCellLabel(null);
                      setBallStatus('Ball cleared. Click on the ball.');
                    }}
                    className="font-sans text-[11px] text-slate-500 hover:text-slate-900 underline"
                  >
                    Clear
                  </button>
                )}
              </dd>
            </div>
            <div className="py-2 flex items-center justify-between gap-2">
              <dt className="text-slate-600">Kicker (optional)</dt>
              <dd className="flex items-center gap-2 font-mono tabular-nums">
                <span
                  className={
                    personSeed ? 'text-amber-700 font-medium' : 'text-slate-400'
                  }
                >
                  {personSeed ? `✓ Cell ${personCellLabel}` : '○ Auto'}
                </span>
                {personSeed && (
                  <button
                    type="button"
                    onClick={() => {
                      setPersonSeed(null);
                      setPersonCellLabel(null);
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
            {ballStatus}
          </p>
        </section>

        {/* Step 4: Analyse & Result Screen Options */}
        <section className="p-5">
          <h2 className="text-sm font-semibold text-slate-900 mb-3">
            4. Analyse &amp; Next Visitor
          </h2>

          <div className="grid grid-cols-2 gap-3 mb-3">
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

          <label className="flex items-center justify-between gap-2 py-2 px-2.5 mb-3 rounded-md border border-slate-200 bg-slate-50 text-xs text-slate-700 cursor-pointer">
            <span>Show daily rank on GOAL (#N of M)</span>
            <input
              type="checkbox"
              checked={showRankToday}
              onChange={(e) => setShowRankToday(e.target.checked)}
              className="accent-emerald-600"
            />
          </label>

          <div className="space-y-2">
            <button
              type="button"
              disabled={!videoUrl || !twoPostGoalLine || !ballSeed || isAnalysing}
              onClick={handleRunAnalysis}
              className="w-full px-4 py-2.5 text-xs font-semibold text-white bg-emerald-600 rounded-md hover:bg-emerald-700 transition-colors disabled:opacity-45 disabled:cursor-not-allowed whitespace-nowrap"
            >
              {isAnalysing ? 'Analysing Penalty Kick...' : 'Analyse Penalty Kick'}
            </button>

            <button
              type="button"
              onClick={handleNextVisitor}
              className="w-full inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-slate-700 bg-slate-100 rounded-md hover:bg-slate-200 transition-colors whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Next Visitor (Keep Goal Line)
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
                    (analysisProgress.current /
                      Math.max(1, analysisProgress.total)) *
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

      {/* MAIN GRIDDED CAMERA FRAME & RESULT STAGE */}
      <div className="space-y-6 min-w-0">
        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 border-b border-slate-200 bg-slate-50/70">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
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
                    checked={showGoalLine}
                    onChange={(e) => setShowGoalLine(e.target.checked)}
                    className="accent-sky-600"
                  />
                  Goal Line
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
                    checked={showPose}
                    onChange={(e) => setShowPose(e.target.checked)}
                    className="accent-emerald-600"
                  />
                  Skeleton
                </label>
              </div>
            )}
          </div>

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
                    Live Two-Post Penalty Booth
                  </p>
                  <p className="text-xs text-slate-300 mt-1.5 max-w-md leading-relaxed">
                    Activate your stationary camera, click left post then right post (at the same height), click the ball, and record a kick to view the score breakdown, speed word, and coaching tip.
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
                  {clickMode === 'goal'
                    ? goalPointsNorm.length === 0
                      ? 'SET GOAL: Click LEFT post (same height as right post)'
                      : goalPointsNorm.length === 1
                        ? 'SET GOAL: Click RIGHT post (same height as left post)'
                        : 'Goal line locked — switch to Click Ball'
                    : clickMode === 'ball'
                      ? ballSeed
                        ? `Ball locked (${ballCellLabel}) — click to re-select or Start Recording`
                        : 'Click on the ball inside the gridded camera frame'
                      : 'Optional: click the kicker for 2D pose tracking'}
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

        {/* BOOTH RESULT SCREEN & TELEMETRY */}
        {report && boothResult ? (
          <>
            {/* Visitor-Facing Result Panel (GOAL / WIDE / MISS only) */}
            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-6 py-5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-6">
                {report.scorecard.kickAgain ? (
                  <div className="space-y-1.5">
                    <h3 className="text-xl font-bold tracking-tight text-amber-700">
                      Kick again: we couldn&apos;t confirm whether that was a goal.
                    </h3>
                    <p className="text-xs text-slate-600">
                      {report.scorecard.kickAgainReason ??
                        'Result could not be confirmed (ball path unclear). Please kick again.'}
                    </p>
                  </div>
                ) : (
                  <>
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2.5">
                        {boothResult.verdict === 'GOAL' ? (
                          <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0" />
                        ) : (
                          <XCircle
                            className={`w-5 h-5 shrink-0 ${
                              boothResult.verdict === 'WIDE'
                                ? 'text-amber-600'
                                : 'text-rose-600'
                            }`}
                          />
                        )}
                        <h3
                          className={`text-2xl font-bold tracking-tight ${
                            boothResult.verdict === 'GOAL'
                              ? 'text-emerald-700'
                              : boothResult.verdict === 'WIDE'
                                ? 'text-amber-700'
                                : 'text-rose-700'
                          }`}
                        >
                          {boothResult.verdict === 'GOAL'
                            ? 'GOAL!'
                            : boothResult.verdict}
                        </h3>
                        <span className="text-slate-300" aria-hidden="true">
                          ·
                        </span>
                        <span className="text-sm font-semibold tracking-wide text-slate-900">
                          {boothResult.rankTitle}
                        </span>
                        {showRankToday &&
                          boothResult.verdict === 'GOAL' &&
                          boothResult.rankTodayText && (
                            <>
                              <span className="text-slate-300" aria-hidden="true">
                                ·
                              </span>
                              <span className="text-xs font-mono font-semibold tabular-nums text-emerald-700">
                                {boothResult.rankTodayText}
                              </span>
                            </>
                          )}
                      </div>

                      {/* Speed + Speed Word | Placement detail line */}
                      <p className="text-sm font-mono tabular-nums text-slate-800">
                        {boothResult.speedKmh.toFixed(0)} km/h - {boothResult.speedWord} |{' '}
                        {boothResult.detailLabel}
                      </p>
                    </div>

                    {/* Main Score + Result, Power & Placement sub-scores */}
                    <div className="text-right">
                      <div className="flex items-baseline justify-end gap-1.5">
                        <span className="text-4xl font-mono font-bold tabular-nums text-slate-900">
                          {boothResult.breakdown.score}
                        </span>
                        <span className="text-xs font-mono text-slate-400">/ 100</span>
                      </div>
                      <div className="mt-1 flex items-center justify-end gap-2 text-xs font-mono tabular-nums text-slate-600">
                        <span>Result {boothResult.breakdown.outcome}</span>
                        <span aria-hidden="true">·</span>
                        <span>Power {boothResult.breakdown.power}</span>
                        <span aria-hidden="true">·</span>
                        <span>Placement {boothResult.breakdown.accuracy}</span>
                      </div>
                    </div>
                  </>
                )}
              </div>

              {/* Score Sub-bars (Result, Power, Placement) */}
              <div className="px-6 py-4 grid grid-cols-1 sm:grid-cols-3 gap-5 border-b border-slate-200 bg-slate-50/50">
                {[
                  { label: 'Result', value: boothResult.breakdown.outcome },
                  { label: 'Power', value: boothResult.breakdown.power },
                  { label: 'Placement', value: boothResult.breakdown.accuracy },
                ].map((sub) => (
                  <div key={sub.label}>
                    <div className="flex items-baseline justify-between text-xs mb-1.5">
                      <span className="font-medium text-slate-700">{sub.label}</span>
                      <span className="font-mono font-semibold tabular-nums text-slate-900">
                        {sub.value} / 100
                      </span>
                    </div>
                    <div className="h-1.5 bg-slate-200 rounded overflow-hidden">
                      <div
                        className={`h-full transition-all duration-200 ${
                          boothResult.verdict === 'GOAL'
                            ? 'bg-emerald-600'
                            : boothResult.verdict === 'WIDE'
                              ? 'bg-amber-500'
                              : 'bg-slate-600'
                        }`}
                        style={{ width: `${sub.value}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              {/* Coaching Tip Row (shown on every result screen) */}
              <div className="px-6 py-3.5 bg-white flex flex-wrap items-baseline justify-between gap-3">
                <p className="text-xs text-slate-700 leading-relaxed">
                  <span className="font-semibold text-slate-900 mr-2">Tip:</span>
                  {boothResult.tipLine}
                </p>
                {boothResult.crossingFrame !== null && (
                  <span className="text-[11px] font-mono tabular-nums text-slate-500 whitespace-nowrap">
                    Crossing frame {boothResult.crossingFrame}
                    {boothResult.tAlongLine !== null
                      ? ` · t=${boothResult.tAlongLine.toFixed(2)}`
                      : ''}
                  </span>
                )}
              </div>
            </section>

            {/* Telemetry Chart */}
            <KinematicsChart
              frames={report.frames}
              calibration={derivedCalibration}
              kickingLeg={report.poseSummary.kickingLeg}
              activeTimeSec={currentTimeSec}
              onSelectTime={seekTo}
            />

            {/* Extracted 2D Measurements */}
            <section className="bg-white border border-slate-200 rounded-lg p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">
                Extracted Kick Measurements
              </h3>
              <table className="w-full text-xs">
                <tbody className="divide-y divide-slate-100">
                  <tr>
                    <td className="py-2 text-slate-500">Outcome &amp; placement</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                      {boothResult.verdict} · {boothResult.detailLabel}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 text-slate-500">Peak ball speed</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                      {peakBallKmh !== null && peakBallMs !== null
                        ? `${peakBallKmh.toFixed(1)} km/h (${boothResult.speedWord}) · ${peakBallMs.toFixed(2)} m/s`
                        : peakBallPxS !== null
                          ? `${peakBallPxS.toFixed(0)} px/s`
                          : '—'}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 text-slate-500">Tracked ball frames</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                      {report.ballSummary.detectedFrames} /{' '}
                      {report.ballSummary.totalProcessedFrames} frames
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 text-slate-500">Two-post scale</td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                      {derivedCalibration
                        ? `${derivedCalibration.knownLengthM.toFixed(2)} m / ${derivedCalibration.referenceLengthPx.toFixed(0)} px (${derivedCalibration.pixelToMetreRatio.toFixed(5)} m/px)`
                        : '—'}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 text-slate-500">Kicking leg (2D pose)</td>
                    <td className="py-2 text-right font-mono text-slate-900 capitalize">
                      {report.poseSummary.kickingLeg ?? '—'}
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
              <p className="mt-3 pt-3 border-t border-slate-100 text-[11px] text-slate-500 leading-relaxed">
                {PERSPECTIVE_LIMITATION_NOTE}
              </p>
            </section>
          </>
        ) : (
          <section className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Two-Post Booth Flow
                </h3>
                <p className="text-xs text-slate-600 mt-1 leading-relaxed">
                  1. Activate camera · 2. Click left post, then right post (at the same height) and set goal width (m) · 3. Click on the ball · 4. Record &amp; Analyse to display Verdict (GOAL / WIDE / MISS), Result / Power / Placement breakdown, Speed Word, and Coaching Tip.
                </p>
              </div>
              <span className="text-xs font-mono text-slate-500 whitespace-nowrap">
                Left corner · Centre · Right corner
              </span>
            </div>
          </section>
        )}
      </div>
    </div>
  );
};
