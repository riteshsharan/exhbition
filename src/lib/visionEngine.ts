import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';
import type {
  AnalysisReport,
  BallDetection,
  BallSeed,
  CalibrationData,
  FrameRecord,
  GoalCalibrationData,
  JointPoint,
  PersonSeed,
  Point2D,
  PoseFrameData,
  SkeletonJoints,
  TwoPostGoalLine,
} from '../types/analysis';
import { BrowserClickedBallTracker } from './ballTracker';
import { evaluateTwoPostKick, getGoalLinePointsPx } from './boothAnalysis';
import { detectGoalCrossing } from './goalDetector';
import {
  applyMissPenalty,
  calculateSideKneeAngle,
  calculateTorsoInclinationDeg,
  computeBallKinematics,
  computePerformanceScorecard,
  pxPerSecToKmPerH,
  summarisePoseSequence,
} from './kinematics';

const WASM_ROOT =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

let poseLandmarkerPromise: Promise<PoseLandmarker> | null = null;

async function getPoseModel(
  onStatus?: (msg: string) => void
): Promise<PoseLandmarker> {
  if (!poseLandmarkerPromise) {
    onStatus?.('Loading browser pose model (ball tracking runs locally with zero neural net)...');
    const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
    poseLandmarkerPromise = PoseLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: POSE_MODEL_URL,
      },
      runningMode: 'IMAGE',
      numPoses: 3,
      minPoseDetectionConfidence: 0.45,
      minPosePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });
  }

  try {
    return await poseLandmarkerPromise;
  } catch (err) {
    poseLandmarkerPromise = null;
    throw err;
  }
}

function seekVideo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const clamped = Math.max(0, Math.min(timeSec, Math.max(0, video.duration - 0.01)));
    if (Math.abs(video.currentTime - clamped) < 0.004 && video.readyState >= 2) {
      resolve();
      return;
    }
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error('Video frame seek failed during analysis.'));
    };
    const cleanup = () => {
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
    };
    video.addEventListener('seeked', onSeeked, { once: true });
    video.addEventListener('error', onError, { once: true });
    video.currentTime = clamped;
  });
}

function toJoint(
  lm: { x: number; y: number; visibility?: number } | undefined,
  width: number,
  height: number
): JointPoint | undefined {
  if (!lm) return undefined;
  return {
    x: lm.x * width,
    y: lm.y * height,
    visibility: typeof lm.visibility === 'number' ? lm.visibility : 0.8,
  };
}

export interface RunAnalysisOptions {
  videoUrl: string;
  ballSeed: BallSeed;
  personSeed?: PersonSeed | null;
  calibration: CalibrationData | null;
  goalCalibration?: GoalCalibrationData | null;
  twoPostGoalLine?: TwoPostGoalLine | null;
  todayScores?: readonly number[];
  sampleFps?: number;
  keypointConfThreshold?: number;
  onProgress?: (progress: { current: number; total: number; message: string }) => void;
}

type RawLandmark = { x: number; y: number; visibility?: number };

function selectKickerPose(
  landmarksList: RawLandmark[][],
  targetXY: Point2D | null,
  width: number,
  height: number
): { lm: RawLandmark[]; center: Point2D | null } {
  if (landmarksList.length === 1 || !targetXY) {
    const lm = landmarksList[0];
    return { lm, center: estimateTorsoCenter(lm, width, height) };
  }

  let bestIdx = 0;
  let bestDist = Infinity;
  const keyIndices = [11, 12, 23, 24, 25, 26, 27, 28, 0];

  for (let i = 0; i < landmarksList.length; i++) {
    const lm = landmarksList[i];
    let minD = Infinity;
    for (const k of keyIndices) {
      const pt = lm[k];
      if (!pt) continue;
      const d = Math.hypot(pt.x * width - targetXY.x, pt.y * height - targetXY.y);
      if (d < minD) minD = d;
    }
    if (minD < bestDist) {
      bestDist = minD;
      bestIdx = i;
    }
  }
  const chosen = landmarksList[bestIdx];
  return { lm: chosen, center: estimateTorsoCenter(chosen, width, height) };
}

function estimateTorsoCenter(
  lm: RawLandmark[],
  width: number,
  height: number
): Point2D | null {
  const pts = [lm[11], lm[12], lm[23], lm[24]].filter(Boolean);
  if (pts.length === 0) return null;
  const sx = pts.reduce((acc, p) => acc + p.x * width, 0) / pts.length;
  const sy = pts.reduce((acc, p) => acc + p.y * height, 0) / pts.length;
  return { x: sx, y: sy };
}

export async function runBrowserPenaltyAnalysis(
  options: RunAnalysisOptions
): Promise<AnalysisReport> {
  const {
    videoUrl,
    ballSeed,
    personSeed = null,
    calibration,
    goalCalibration = null,
    twoPostGoalLine = null,
    todayScores = [],
    sampleFps = 15,
    keypointConfThreshold = 0.5,
    onProgress,
  } = options;

  const tStart = performance.now();
  const poseLandmarker = await getPoseModel((msg) =>
    onProgress?.({ current: 0, total: 1, message: msg })
  );

  const video = document.createElement('video');
  video.src = videoUrl;
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';

  await new Promise<void>((resolve, reject) => {
    video.onloadedmetadata = () => resolve();
    video.onerror = () => reject(new Error('Could not decode recorded clip in browser.'));
  });

  let durationSec = video.duration;
  if (!Number.isFinite(durationSec) || durationSec <= 0) {
    await seekVideo(video, 1e6);
    durationSec = video.duration;
    await seekVideo(video, 0);
  }
  if (!Number.isFinite(durationSec) || durationSec <= 0) {
    throw new Error('Could not determine recorded clip duration. Record at least 1.5 seconds.');
  }

  const width = video.videoWidth;
  const height = video.videoHeight;
  if (width === 0 || height === 0) {
    throw new Error('Recorded video dimensions are 0x0 — unable to extract frames.');
  }

  const dtStep = 1 / Math.max(8, Math.min(30, sampleFps));
  const timestamps: number[] = [];
  for (let t = 0; t <= durationSec - 0.01; t += dtStep) {
    timestamps.push(Number(t.toFixed(4)));
    if (timestamps.length >= 240) break;
  }
  if (timestamps.length < 2) {
    timestamps.push(Number(Math.max(0.05, durationSec - 0.02).toFixed(4)));
  }

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context unavailable.');

  const ballTracker = new BrowserClickedBallTracker(ballSeed, width, height);
  const rawBalls: BallDetection[] = [];
  const rawPoses: PoseFrameData[] = [];
  const frames: FrameRecord[] = [];
  let trackedPersonTarget: Point2D | null = personSeed
    ? {
        x:
          personSeed.point.x *
          (personSeed.frameWidth > 0 ? width / personSeed.frameWidth : 1),
        y:
          personSeed.point.y *
          (personSeed.frameHeight > 0 ? height / personSeed.frameHeight : 1),
      }
    : null;

  for (let i = 0; i < timestamps.length; i++) {
    const tSec = timestamps[i];
    onProgress?.({
      current: i + 1,
      total: timestamps.length,
      message: `Tracking clicked ball & pose · frame ${i + 1}/${timestamps.length} (${tSec.toFixed(2)}s)`,
    });

    await seekVideo(video, tSec);
    ctx.drawImage(video, 0, 0, width, height);
    const imgData = ctx.getImageData(0, 0, width, height);

    // 1. Click-selected stationary-camera ball tracker (tracks ONLY the clicked ball)
    const ballDet = ballTracker.update(imgData, i, tSec);
    if (ballDet) {
      rawBalls.push(ballDet);
    }

    // 2. Selected-person pose estimation
    let poseData: PoseFrameData | null = null;
    const poseRes = poseLandmarker.detect(canvas);
    if (poseRes.landmarks && poseRes.landmarks.length > 0) {
      const { lm, center } = selectKickerPose(
        poseRes.landmarks,
        trackedPersonTarget,
        width,
        height
      );
      if (trackedPersonTarget && center) {
        trackedPersonTarget = center;
      }
      const joints: SkeletonJoints = {
        leftShoulder: toJoint(lm[11], width, height),
        rightShoulder: toJoint(lm[12], width, height),
        leftElbow: toJoint(lm[13], width, height),
        rightElbow: toJoint(lm[14], width, height),
        leftWrist: toJoint(lm[15], width, height),
        rightWrist: toJoint(lm[16], width, height),
        leftHip: toJoint(lm[23], width, height),
        rightHip: toJoint(lm[24], width, height),
        leftKnee: toJoint(lm[25], width, height),
        rightKnee: toJoint(lm[26], width, height),
        leftAnkle: toJoint(lm[27], width, height),
        rightAnkle: toJoint(lm[28], width, height),
      };

      poseData = {
        frameIndex: i,
        timestampSec: tSec,
        joints,
        torsoInclinationDeg: calculateTorsoInclinationDeg(joints, keypointConfThreshold),
        leftKneeAngleDeg: calculateSideKneeAngle(joints, 'left', keypointConfThreshold),
        rightKneeAngleDeg: calculateSideKneeAngle(joints, 'right', keypointConfThreshold),
        leftAnkleSpeedPxS: null,
        rightAnkleSpeedPxS: null,
      };
      rawPoses.push(poseData);
    }

    frames.push({
      frameIndex: i,
      timestampSec: tSec,
      ball: ballDet,
      pose: poseData,
    });
  }

  const ballSummary = computeBallKinematics(rawBalls, width, height, frames.length);
  const poseSummary = summarisePoseSequence(rawPoses, frames.length, keypointConfThreshold);
  const effectiveCalibration: CalibrationData | null =
    calibration ??
    (twoPostGoalLine
      ? (() => {
          const { leftPost, rightPost, lengthPx, pixelToMetreRatio } =
            getGoalLinePointsPx(twoPostGoalLine, width, height);
          return {
            pointA: leftPost,
            pointB: rightPost,
            knownLengthM: twoPostGoalLine.goalWidthM,
            referenceLabel: 'Goal width (left to right post)',
            referenceLengthPx: lengthPx,
            pixelToMetreRatio,
          };
        })()
      : null);

  const rawScorecard = computePerformanceScorecard(
    poseSummary,
    ballSummary,
    effectiveCalibration
  );
  const goalDetection = detectGoalCrossing({
    detections: rawBalls,
    goalCal: goalCalibration,
    frameWidth: width,
    frameHeight: height,
    ballSeedXY: ballSeed.point,
    ballSeedRadiusPx: ballSeed.radiusPx,
    ballSeedFrameSize: [ballSeed.frameWidth, ballSeed.frameHeight],
  });
  const scorecard = applyMissPenalty(rawScorecard, goalDetection);

  const peakKmh =
    pxPerSecToKmPerH(ballSummary.peakSpeedPxS, effectiveCalibration) ?? 0;

  const boothResult = twoPostGoalLine
    ? evaluateTwoPostKick({
        detections: rawBalls,
        goalLine: twoPostGoalLine,
        frameWidth: width,
        frameHeight: height,
        ballSeedXY: ballSeed.point,
        ballSeedFrameSize: [ballSeed.frameWidth, ballSeed.frameHeight],
        peakSpeedKmh: peakKmh,
        todayScores,
      })
    : null;

  return {
    width,
    height,
    durationSec,
    sampleFps,
    processingTimeSec: (performance.now() - tStart) / 1000,
    frames,
    ballSummary,
    poseSummary,
    scorecard,
    goalDetection,
    boothResult,
  };
}
