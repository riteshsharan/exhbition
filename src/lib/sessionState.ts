import type {
  BallSeed,
  CalibrationData,
  GoalCalibrationData,
  PersonSeed,
  Point2D,
  TwoGoalpostsNorm,
} from '../types/analysis';
import { buildCalibration } from './kinematics';
import { evaluateGoalpostsNorm } from './goalDetector';

export interface SessionCalibrationState {
  sessionActive: boolean;
  referenceLabelInput: string;
  calPoints: Point2D[];
  knownLengthInput: string;
  calibration: CalibrationData | null;
  post1LengthInput: string;
  post2LengthInput: string;
  goalPostsNorm: TwoGoalpostsNorm;
  goalCalibration: GoalCalibrationData | null;
}

export interface IndividualCalibrationState {
  personSeed: PersonSeed | null;
  personCellLabel: string | null;
  ballSeed: BallSeed | null;
  ballCellLabel: string | null;
}

export function createInitialSessionCalibration(): SessionCalibrationState {
  return {
    sessionActive: false,
    referenceLabelInput: '',
    calPoints: [],
    knownLengthInput: '',
    calibration: null,
    post1LengthInput: '',
    post2LengthInput: '',
    goalPostsNorm: { post1: [], post2: [] },
    goalCalibration: null,
  };
}

export function createInitialIndividualCalibration(): IndividualCalibrationState {
  return {
    personSeed: null,
    personCellLabel: null,
    ballSeed: null,
    ballCellLabel: null,
  };
}

export interface StartSessionValidationResult {
  ok: boolean;
  error: string | null;
  calibration: CalibrationData | null;
  goalCalibration: GoalCalibrationData | null;
}

/**
 * Validate and lock session-level parameters:
 * - Reference object (2 points on frame + reference object label)
 * - Known reference object length (> 0 m)
 * - Post 1 length (> 0 m)
 * - Post 2 length (> 0 m)
 */
export function validateAndBuildSessionCalibration(
  session: SessionCalibrationState,
  frameWidth: number,
  frameHeight: number
): StartSessionValidationResult {
  const refLabel = session.referenceLabelInput.trim();
  if (!refLabel) {
    return {
      ok: false,
      error: 'Select/enter a Reference Object label before starting a session.',
      calibration: null,
      goalCalibration: session.goalCalibration,
    };
  }

  if (session.calPoints.length !== 2) {
    return {
      ok: false,
      error: 'Click two endpoints of the Reference Object on the gridded camera frame before starting a session.',
      calibration: null,
      goalCalibration: session.goalCalibration,
    };
  }

  const knownLenM = Number.parseFloat(session.knownLengthInput);
  if (!Number.isFinite(knownLenM) || knownLenM <= 0) {
    return {
      ok: false,
      error: 'Enter a positive Known Reference Object Length (> 0 m).',
      calibration: null,
      goalCalibration: session.goalCalibration,
    };
  }

  const builtCal = buildCalibration(
    session.calPoints[0],
    session.calPoints[1],
    knownLenM,
    refLabel
  );
  if (!builtCal) {
    return {
      ok: false,
      error: 'Reference Object endpoints must be two distinct points on the camera frame.',
      calibration: null,
      goalCalibration: session.goalCalibration,
    };
  }

  const post1LenM = Number.parseFloat(session.post1LengthInput);
  if (!Number.isFinite(post1LenM) || post1LenM <= 0) {
    return {
      ok: false,
      error: 'Enter a positive Post 1 length (> 0 m).',
      calibration: null,
      goalCalibration: session.goalCalibration,
    };
  }

  const post2LenM = Number.parseFloat(session.post2LengthInput);
  if (!Number.isFinite(post2LenM) || post2LenM <= 0) {
    return {
      ok: false,
      error: 'Enter a positive Post 2 length (> 0 m).',
      calibration: null,
      goalCalibration: session.goalCalibration,
    };
  }

  const p1Pts = session.goalPostsNorm.post1;
  const p2Pts = session.goalPostsNorm.post2;
  if ((p1Pts.length === 1 || p2Pts.length === 1) || (p1Pts.length > 0 && p2Pts.length === 0) || (p2Pts.length > 0 && p1Pts.length === 0)) {
    return {
      ok: false,
      error: 'Finish marking both bottom and top points of Post 1 and Post 2 (or clear incomplete post points).',
      calibration: null,
      goalCalibration: session.goalCalibration,
    };
  }

  let builtGoalCal: GoalCalibrationData | null = null;
  if (p1Pts.length === 2 && p2Pts.length === 2) {
    const evalRes = evaluateGoalpostsNorm(
      session.goalPostsNorm,
      frameWidth,
      frameHeight,
      session.post1LengthInput,
      session.post2LengthInput
    );
    if (evalRes.isError || !evalRes.calibration) {
      return {
        ok: false,
        error: evalRes.statusMessage,
        calibration: null,
        goalCalibration: null,
      };
    }
    builtGoalCal = evalRes.calibration;
  }

  return {
    ok: true,
    error: null,
    calibration: builtCal,
    goalCalibration: builtGoalCal,
  };
}

/**
 * Recalibrate for a new person within the active session.
 * Retains ALL session-level calibration unchanged and resets ONLY individual-level parameters
 * (Person and Ball centre).
 */
export function resetIndividualCalibration(): IndividualCalibrationState {
  return createInitialIndividualCalibration();
}
