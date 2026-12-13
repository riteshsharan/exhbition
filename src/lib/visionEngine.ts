import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';
import type {
  AnalysisReport,
  BallDetection,
  BallSeed,
  CalibrationData,
  FrameRecord,
  GoalCalibrationData,
  JointPoint,
  PoseFrameData,
  SkeletonJoints,
} from '../types/analysis';
import { BrowserClickedBallTracker } from './ballTracker';
import { detectGoalCrossing } from './goalDetector';
import {
  calculateSideKneeAngle,
  calculateTorsoInclinationDeg,
  computeBallKinematics,
  computePerformanceScorecard,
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
      numPoses: 1,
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
  calibration: CalibrationData | null;
  goalCalibration?: GoalCalibrationData | null;
  sampleFps?: number;
  keypointConfThreshold?: number;
  onProgress?: (progress: { current: number; total: number; message: string }) => void;
}

export async function runBrowserPenaltyAnalysis(
  options: RunAnalysisOptions
): Promise<AnalysisReport> {
  const {
    videoUrl,
    ballSeed,
    calibration,
    goalCalibration = null,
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

    // 2. Single-player pose estimation
    let poseData: PoseFrameData | null = null;
    const poseRes = poseLandmarker.detect(canvas);
    if (poseRes.landmarks && poseRes.landmarks.length > 0) {
      const lm = poseRes.landmarks[0];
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
  const scorecard = computePerformanceScorecard(poseSummary, ballSummary, calibration);
  const goalDetection = detectGoalCrossing({
    detections: rawBalls,
    goalCal: goalCalibration,
    frameWidth: width,
    frameHeight: height,
    ballSeedXY: ballSeed.point,
    ballSeedRadiusPx: ballSeed.radiusPx,
    ballSeedFrameSize: [ballSeed.frameWidth, ballSeed.frameHeight],
  });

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
  };
}
