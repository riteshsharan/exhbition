export interface Point2D {
  x: number;
  y: number;
}

export interface JointPoint extends Point2D {
  visibility: number;
}

export interface SkeletonJoints {
  leftShoulder?: JointPoint;
  rightShoulder?: JointPoint;
  leftElbow?: JointPoint;
  rightElbow?: JointPoint;
  leftWrist?: JointPoint;
  rightWrist?: JointPoint;
  leftHip?: JointPoint;
  rightHip?: JointPoint;
  leftKnee?: JointPoint;
  rightKnee?: JointPoint;
  leftAnkle?: JointPoint;
  rightAnkle?: JointPoint;
}

export interface CalibrationData {
  pointA: Point2D;
  pointB: Point2D;
  knownLengthM: number;
  referenceLabel: string;
  referenceLengthPx: number;
  pixelToMetreRatio: number;
}

export interface BallSeed {
  hist: Float32Array;
  radiusPx: number;
  point: Point2D;
  frameWidth: number;
  frameHeight: number;
  method: string;
}

export interface BallDetection {
  frameIndex: number;
  timestampSec: number;
  bbox: { x1: number; y1: number; x2: number; y2: number };
  center: Point2D;
  confidence: number;
  displacementPx: number | null;
  dtSec: number | null;
  speedPxS: number | null;
  rejectedOutlier: boolean;
  inFlight?: boolean;
  apparentRadiusPx?: number;
}

export type GoalHandleKey = 'p1A' | 'p1B' | 'p2A' | 'p2B';

export type GoalNormalizedPoints = Partial<Record<GoalHandleKey, Point2D>>;

export interface GoalCalibrationData {
  post1BottomNorm: Point2D;
  post1TopNorm: Point2D;
  post2BottomNorm: Point2D;
  post2TopNorm: Point2D;
  refFrameWidth: number;
  refFrameHeight: number;
  goalHeightM: number | null;
  post1HeightPx: number;
  post2HeightPx: number;
  perspectiveHeightRatio: number;
  post1TiltDeg: number;
  post2TiltDeg: number;
}

export interface GoalDetectionResult {
  status: 'GOAL' | 'NO_GOAL' | 'UNCERTAIN' | 'NOT_CALIBRATED';
  reason: string;
  confidence: 'HIGH' | 'MEDIUM' | 'LOW' | 'N/A';
  spotLabel: string | null;
  crossingFrame: number | null;
  crossingPoint: Point2D | null;
  crossingUv: Point2D | null;
  entryMode: string | null;
  limitations: string[];
  diagnostics: Record<string, string | number | boolean | null | number[]>;
}

export interface PoseFrameData {
  frameIndex: number;
  timestampSec: number;
  joints: SkeletonJoints;
  torsoInclinationDeg: number | null;
  leftKneeAngleDeg: number | null;
  rightKneeAngleDeg: number | null;
  leftAnkleSpeedPxS: number | null;
  rightAnkleSpeedPxS: number | null;
}

export interface FrameRecord {
  frameIndex: number;
  timestampSec: number;
  ball: BallDetection | null;
  pose: PoseFrameData | null;
}

export interface BallSummary {
  detectedFrames: number;
  totalProcessedFrames: number;
  peakSpeedPxS: number | null;
  peakSpeedFrame: number | null;
  meanSpeedPxS: number | null;
  totalPathLengthPx: number;
}

export interface PoseSummary {
  detectedFrames: number;
  totalProcessedFrames: number;
  kickingLeg: 'left' | 'right' | null;
  supportingLeg: 'left' | 'right' | null;
  meanTorsoInclinationDeg: number | null;
  maxTorsoInclinationDeg: number | null;
  leftKneeMinDeg: number | null;
  leftKneeMaxDeg: number | null;
  rightKneeMinDeg: number | null;
  rightKneeMaxDeg: number | null;
  kickingKneeMinDeg: number | null;
  kickingKneeMaxDeg: number | null;
  supportingKneeMeanDeg: number | null;
  leftAnklePeakSpeedPxS: number | null;
  rightAnklePeakSpeedPxS: number | null;
  kickingFootPeakSpeedPxS: number | null;
  supportingFootShiftPx: number | null;
  kickingFootTravelPx: number | null;
}

export interface PerformanceScorecard {
  formScore: number | null;
  techniqueScore: number | null;
  powerScore: number | null;
  overallScore: number | null;
  ballPowerSubindex: number | null;
  footPowerSubindex: number | null;
  powerUsedCalibratedKmh: boolean;
  notes: string[];
  disclaimer: string;
}

export interface AnalysisReport {
  width: number;
  height: number;
  durationSec: number;
  sampleFps: number;
  processingTimeSec: number;
  frames: FrameRecord[];
  ballSummary: BallSummary;
  poseSummary: PoseSummary;
  scorecard: PerformanceScorecard;
  goalCalibration?: GoalCalibrationData | null;
  goalDetection?: GoalDetectionResult;
}

export interface PythonFileItem {
  filename: string;
  stage: string;
  summary: string;
  language: 'python' | 'markdown' | 'text';
  content: string;
}
