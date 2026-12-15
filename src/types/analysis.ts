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

export interface PersonSeed {
  point: Point2D;
  frameWidth: number;
  frameHeight: number;
}

export interface TwoGoalpostsNorm {
  post1: Point2D[];
  post2: Point2D[];
}

export interface GoalGeometrySummary {
  post1HeightPx: number;
  post2HeightPx: number;
  perspectiveHeightRatio: number;
  post1TiltDeg: number;
  post2TiltDeg: number;
  goalHeightM: number | null;
  post1LengthM?: number | null;
  post2LengthM?: number | null;
}

export interface GoalCalibrationData {
  post1BottomNorm: Point2D;
  post1TopNorm: Point2D;
  post2BottomNorm: Point2D;
  post2TopNorm: Point2D;
  refFrameSize: [number, number];
  goalHeightM: number | null;
  post1LengthM?: number | null;
  post2LengthM?: number | null;
}

export type GoalDetectionStatus =
  | 'GOAL'
  | 'NO_GOAL'
  | 'UNCERTAIN'
  | 'NOT_CALIBRATED';

export type GoalDetectionConfidence = 'HIGH' | 'MEDIUM' | 'LOW' | 'N/A';

export interface GoalDetectionDiagnostics {
  inFlightFrames?: number;
  entryUv?: [number, number];
  deepestUv?: [number, number];
  maxInteriorDepth?: number;
  groundCrossU?: number | null;
  exitEdge?: string | null;
  vEntryPxS?: number;
  minPostSpeedPxS?: number;
  netCaptured?: boolean;
  sizeRatioVsSpot?: number;
  sizeRatioVsGoalPlane?: number | null;
  rExpectedGoalPx?: number | null;
  rMeasuredPx?: number;
}

export interface GoalDetectionResult {
  status: GoalDetectionStatus;
  reason: string;
  confidence: GoalDetectionConfidence;
  spotLabel: string | null;
  crossingFrame: number | null;
  crossingXY: Point2D | null;
  crossingUV: Point2D | null;
  entryMode: string | null;
  limitations: string[];
  diagnostics: GoalDetectionDiagnostics;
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
  apparentRadiusPx?: number | null;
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
  rawOverallScore?: number | null;
  missPenaltyApplied?: boolean;
  kickAgain?: boolean;
  kickAgainReason?: string | null;
  ballPowerSubindex: number | null;
  footPowerSubindex: number | null;
  powerUsedCalibratedKmh: boolean;
  notes: string[];
  disclaimer: string;
}

export interface TwoPostGoalLine {
  leftPostNorm: Point2D;
  rightPostNorm: Point2D;
  goalWidthM: number;
  refFrameSize: [number, number];
}

export type BoothVerdict = 'GOAL' | 'WIDE' | 'MISS';

export interface BoothScoreBreakdown {
  score: number;
  outcome: number;
  power: number;
  accuracy: number;
}

export interface BoothResultAnalysis {
  verdict: BoothVerdict;
  detailLabel: string;
  tAlongLine: number | null;
  crossingXY: Point2D | null;
  crossingFrame: number | null;
  speedKmh: number;
  speedWord: string;
  breakdown: BoothScoreBreakdown;
  rankTitle: string;
  tipLine: string;
  rankTodayText: string | null;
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
  goalDetection: GoalDetectionResult;
  boothResult?: BoothResultAnalysis | null;
}

export interface PythonFileItem {
  filename: string;
  stage: string;
  summary: string;
  language: 'python' | 'markdown' | 'text';
  content: string;
}
