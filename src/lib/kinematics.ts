import type {
  BallDetection,
  BallSummary,
  CalibrationData,
  GoalDetectionResult,
  PerformanceScorecard,
  Point2D,
  PoseFrameData,
  PoseSummary,
  SkeletonJoints,
} from '../types/analysis';

export const PERSPECTIVE_LIMITATION_NOTE =
  'Single-ratio calibration assumes the ball stays near the calibrated depth plane. Perspective depth changes along the trajectory will affect physical speed accuracy.';

export const PROVISIONAL_SCORE_DISCLAIMER =
  'Prototype Performance Index: Derived from 2D single-camera keypoints and provisional heuristic targets for exhibition demonstration — not scientifically validated coaching standards.';

export const PROVISIONAL_TARGETS = {
  idealTorsoDeg: 15.0,
  torsoToleranceDeg: 25.0,
  idealKickingKneeMinDeg: 75.0,
  kneeToleranceDeg: 45.0,
  idealSupportKneeDeg: 155.0,
  supportKneeToleranceDeg: 35.0,
  ballSpeedRefPxS: 1200.0,
  ballSpeedRefKmh: 95.0,
  footSpeedRefPxS: 900.0,
};

export function buildCalibration(
  pointA: Point2D,
  pointB: Point2D,
  knownLengthM: number,
  referenceLabel: string
): CalibrationData | null {
  if (!Number.isFinite(knownLengthM) || knownLengthM <= 0) return null;
  const referenceLengthPx = Math.hypot(pointB.x - pointA.x, pointB.y - pointA.y);
  if (referenceLengthPx <= 1) return null;
  return {
    pointA,
    pointB,
    knownLengthM,
    referenceLabel: referenceLabel.trim() || 'Reference object',
    referenceLengthPx,
    pixelToMetreRatio: knownLengthM / referenceLengthPx,
  };
}

export function pxPerSecToMPerSec(
  speedPxS: number | null,
  calibration: CalibrationData | null
): number | null {
  if (speedPxS === null || !calibration) return null;
  return speedPxS * calibration.pixelToMetreRatio;
}

export function pxPerSecToKmPerH(
  speedPxS: number | null,
  calibration: CalibrationData | null
): number | null {
  const ms = pxPerSecToMPerSec(speedPxS, calibration);
  return ms === null ? null : ms * 3.6;
}

export function calculateThreePointAngle(
  a: Point2D,
  b: Point2D,
  c: Point2D
): number | null {
  const bax = a.x - b.x;
  const bay = a.y - b.y;
  const bcx = c.x - b.x;
  const bcy = c.y - b.y;
  const normBA = Math.hypot(bax, bay);
  const normBC = Math.hypot(bcx, bcy);
  if (normBA < 1e-6 || normBC < 1e-6) return null;
  const dot = bax * bcx + bay * bcy;
  const cosVal = Math.max(-1, Math.min(1, dot / (normBA * normBC)));
  return (Math.acos(cosVal) * 180) / Math.PI;
}

export function calculateTorsoInclinationDeg(
  joints: SkeletonJoints,
  confThreshold: number
): number | null {
  const leftOk =
    joints.leftShoulder &&
    joints.leftHip &&
    joints.leftShoulder.visibility >= confThreshold &&
    joints.leftHip.visibility >= confThreshold;
  const rightOk =
    joints.rightShoulder &&
    joints.rightHip &&
    joints.rightShoulder.visibility >= confThreshold &&
    joints.rightHip.visibility >= confThreshold;

  let sx = 0;
  let sy = 0;
  let hx = 0;
  let hy = 0;

  if (leftOk && rightOk) {
    sx = 0.5 * (joints.leftShoulder!.x + joints.rightShoulder!.x);
    sy = 0.5 * (joints.leftShoulder!.y + joints.rightShoulder!.y);
    hx = 0.5 * (joints.leftHip!.x + joints.rightHip!.x);
    hy = 0.5 * (joints.leftHip!.y + joints.rightHip!.y);
  } else if (leftOk) {
    sx = joints.leftShoulder!.x;
    sy = joints.leftShoulder!.y;
    hx = joints.leftHip!.x;
    hy = joints.leftHip!.y;
  } else if (rightOk) {
    sx = joints.rightShoulder!.x;
    sy = joints.rightShoulder!.y;
    hx = joints.rightHip!.x;
    hy = joints.rightHip!.y;
  } else {
    return null;
  }

  const dx = sx - hx;
  const dy = hy - sy; // Image +Y points downward
  if (Math.hypot(dx, dy) < 1e-6) return null;
  return Math.abs((Math.atan2(dx, dy) * 180) / Math.PI);
}

export function calculateSideKneeAngle(
  joints: SkeletonJoints,
  side: 'left' | 'right',
  confThreshold: number
): number | null {
  const hip = side === 'left' ? joints.leftHip : joints.rightHip;
  const knee = side === 'left' ? joints.leftKnee : joints.rightKnee;
  const ankle = side === 'left' ? joints.leftAnkle : joints.rightAnkle;

  if (
    !hip ||
    !knee ||
    !ankle ||
    hip.visibility < confThreshold ||
    knee.visibility < confThreshold ||
    ankle.visibility < confThreshold
  ) {
    return null;
  }
  return calculateThreePointAngle(hip, knee, ankle);
}

export function computeBallKinematics(
  rawDetections: BallDetection[],
  frameWidth: number,
  frameHeight: number,
  totalProcessedFrames: number,
  maxJumpDiagRatio = 0.35
): BallSummary {
  const ordered = [...rawDetections].sort((a, b) => a.frameIndex - b.frameIndex);
  const frameDiag = Math.hypot(frameWidth, frameHeight);
  const validSpeeds: Array<{ frameIndex: number; speed: number }> = [];
  let totalPath = 0;
  let prev: BallDetection | null = null;

  for (const det of ordered) {
    if (prev) {
      const dt = det.timestampSec - prev.timestampSec;
      if (dt > 1e-4) {
        const dist = Math.hypot(
          det.center.x - prev.center.x,
          det.center.y - prev.center.y
        );
        const intervals = Math.max(dt / (1 / 30), 1);
        const maxPlausible = frameDiag * maxJumpDiagRatio * Math.min(intervals, 4);
        if (dist <= maxPlausible) {
          const speed = dist / dt;
          det.displacementPx = dist;
          det.dtSec = dt;
          det.speedPxS = speed;
          det.rejectedOutlier = false;
          validSpeeds.push({ frameIndex: det.frameIndex, speed });
          totalPath += dist;
          prev = det;
        } else {
          det.displacementPx = dist;
          det.dtSec = dt;
          det.speedPxS = null;
          det.rejectedOutlier = true;
        }
      } else {
        prev = det;
      }
    } else {
      prev = det;
    }
  }

  let peakSpeedPxS: number | null = null;
  let peakSpeedFrame: number | null = null;
  let meanSpeedPxS: number | null = null;

  if (validSpeeds.length > 0) {
    let best = validSpeeds[0];
    let sum = 0;
    for (const item of validSpeeds) {
      sum += item.speed;
      if (item.speed > best.speed) best = item;
    }
    peakSpeedPxS = best.speed;
    peakSpeedFrame = best.frameIndex;
    meanSpeedPxS = sum / validSpeeds.length;
  }

  return {
    detectedFrames: ordered.length,
    totalProcessedFrames,
    peakSpeedPxS,
    peakSpeedFrame,
    meanSpeedPxS,
    totalPathLengthPx: totalPath,
  };
}

export function summarisePoseSequence(
  poseFrames: PoseFrameData[],
  totalProcessedFrames: number,
  confThreshold = 0.5
): PoseSummary {
  const ordered = [...poseFrames].sort((a, b) => a.frameIndex - b.frameIndex);

  let prevLeft: { t: number; pt: Point2D } | null = null;
  let prevRight: { t: number; pt: Point2D } | null = null;

  const leftSpeeds: number[] = [];
  const rightSpeeds: number[] = [];
  let leftTravel = 0;
  let rightTravel = 0;

  const torsoVals: number[] = [];
  const leftKnees: number[] = [];
  const rightKnees: number[] = [];

  for (const pf of ordered) {
    if (pf.torsoInclinationDeg !== null) torsoVals.push(pf.torsoInclinationDeg);
    if (pf.leftKneeAngleDeg !== null) leftKnees.push(pf.leftKneeAngleDeg);
    if (pf.rightKneeAngleDeg !== null) rightKnees.push(pf.rightKneeAngleDeg);

    const la = pf.joints.leftAnkle;
    if (la && la.visibility >= confThreshold) {
      if (prevLeft) {
        const dt = pf.timestampSec - prevLeft.t;
        if (dt > 1e-4) {
          const dist = Math.hypot(la.x - prevLeft.pt.x, la.y - prevLeft.pt.y);
          const spd = dist / dt;
          pf.leftAnkleSpeedPxS = spd;
          leftSpeeds.push(spd);
          leftTravel += dist;
        }
      }
      prevLeft = { t: pf.timestampSec, pt: { x: la.x, y: la.y } };
    }

    const ra = pf.joints.rightAnkle;
    if (ra && ra.visibility >= confThreshold) {
      if (prevRight) {
        const dt = pf.timestampSec - prevRight.t;
        if (dt > 1e-4) {
          const dist = Math.hypot(ra.x - prevRight.pt.x, ra.y - prevRight.pt.y);
          const spd = dist / dt;
          pf.rightAnkleSpeedPxS = spd;
          rightSpeeds.push(spd);
          rightTravel += dist;
        }
      }
      prevRight = { t: pf.timestampSec, pt: { x: ra.x, y: ra.y } };
    }
  }

  const leftPeak = leftSpeeds.length ? Math.max(...leftSpeeds) : null;
  const rightPeak = rightSpeeds.length ? Math.max(...rightSpeeds) : null;

  let kickingLeg: 'left' | 'right' | null = null;
  if (leftPeak !== null && rightPeak !== null) {
    if (Math.abs(leftPeak - rightPeak) > 1e-3) {
      kickingLeg = leftPeak > rightPeak ? 'left' : 'right';
    } else if (leftTravel !== rightTravel) {
      kickingLeg = leftTravel > rightTravel ? 'left' : 'right';
    }
  } else if (leftPeak !== null) {
    kickingLeg = 'left';
  } else if (rightPeak !== null) {
    kickingLeg = 'right';
  }

  const supportingLeg: 'left' | 'right' | null =
    kickingLeg === 'left' ? 'right' : kickingLeg === 'right' ? 'left' : null;

  const kickingKnees =
    kickingLeg === 'left' ? leftKnees : kickingLeg === 'right' ? rightKnees : [];
  const supportKnees =
    supportingLeg === 'left'
      ? leftKnees
      : supportingLeg === 'right'
        ? rightKnees
        : [];

  const avg = (arr: number[]) =>
    arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null;

  return {
    detectedFrames: ordered.length,
    totalProcessedFrames,
    kickingLeg,
    supportingLeg,
    meanTorsoInclinationDeg: avg(torsoVals),
    maxTorsoInclinationDeg: torsoVals.length ? Math.max(...torsoVals) : null,
    leftKneeMinDeg: leftKnees.length ? Math.min(...leftKnees) : null,
    leftKneeMaxDeg: leftKnees.length ? Math.max(...leftKnees) : null,
    rightKneeMinDeg: rightKnees.length ? Math.min(...rightKnees) : null,
    rightKneeMaxDeg: rightKnees.length ? Math.max(...rightKnees) : null,
    kickingKneeMinDeg: kickingKnees.length ? Math.min(...kickingKnees) : null,
    kickingKneeMaxDeg: kickingKnees.length ? Math.max(...kickingKnees) : null,
    supportingKneeMeanDeg: avg(supportKnees),
    leftAnklePeakSpeedPxS: leftPeak,
    rightAnklePeakSpeedPxS: rightPeak,
    kickingFootPeakSpeedPxS:
      kickingLeg === 'left'
        ? leftPeak
        : kickingLeg === 'right'
          ? rightPeak
          : null,
    supportingFootShiftPx:
      supportingLeg === 'left'
        ? leftTravel
        : supportingLeg === 'right'
          ? rightTravel
          : null,
    kickingFootTravelPx:
      kickingLeg === 'left'
        ? leftTravel
        : kickingLeg === 'right'
          ? rightTravel
          : null,
  };
}

function clampScore(v: number): number {
  return Math.round(Math.max(0, Math.min(100, v)));
}

function proximityScore(measured: number, target: number, tolerance: number): number {
  if (tolerance <= 0) return 0;
  return Math.max(0, 100 * (1 - Math.abs(measured - target) / tolerance));
}

export function computePerformanceScorecard(
  poseSummary: PoseSummary,
  ballSummary: BallSummary,
  calibration: CalibrationData | null
): PerformanceScorecard {
  const notes: string[] = [];

  // 1. Form score: torso posture + supporting-leg stability
  const formParts: number[] = [];
  if (poseSummary.meanTorsoInclinationDeg !== null) {
    formParts.push(
      proximityScore(
        poseSummary.meanTorsoInclinationDeg,
        PROVISIONAL_TARGETS.idealTorsoDeg,
        PROVISIONAL_TARGETS.torsoToleranceDeg
      )
    );
  } else {
    notes.push('Form: Torso inclination unavailable (shoulders/hips below confidence threshold).');
  }
  if (poseSummary.supportingKneeMeanDeg !== null) {
    formParts.push(
      proximityScore(
        poseSummary.supportingKneeMeanDeg,
        PROVISIONAL_TARGETS.idealSupportKneeDeg,
        PROVISIONAL_TARGETS.supportKneeToleranceDeg
      )
    );
  } else {
    notes.push('Form: Supporting-leg knee landmarks unavailable.');
  }
  const formScore = formParts.length
    ? clampScore(formParts.reduce((a, b) => a + b, 0) / formParts.length)
    : null;

  // 2. Technique score: kicking knee flexion & swing range
  const techParts: number[] = [];
  if (poseSummary.kickingKneeMinDeg !== null) {
    techParts.push(
      proximityScore(
        poseSummary.kickingKneeMinDeg,
        PROVISIONAL_TARGETS.idealKickingKneeMinDeg,
        PROVISIONAL_TARGETS.kneeToleranceDeg
      )
    );
    if (poseSummary.kickingKneeMaxDeg !== null) {
      const rom = Math.max(0, poseSummary.kickingKneeMaxDeg - poseSummary.kickingKneeMinDeg);
      techParts.push(Math.min(100, (rom / 70) * 100));
    }
  } else {
    notes.push('Technique: Kicking-leg knee landmarks unavailable.');
  }
  const techniqueScore = techParts.length
    ? clampScore(techParts.reduce((a, b) => a + b, 0) / techParts.length)
    : null;

  // 3. Power score: independently normalised ball & kicking-foot sub-indices
  let ballSub: number | null = null;
  let footSub: number | null = null;
  let usedCalibratedKmh = false;

  if (ballSummary.peakSpeedPxS !== null) {
    const peakKmh = pxPerSecToKmPerH(ballSummary.peakSpeedPxS, calibration);
    if (peakKmh !== null) {
      ballSub = Math.min(100, (peakKmh / PROVISIONAL_TARGETS.ballSpeedRefKmh) * 100);
      usedCalibratedKmh = true;
    } else {
      ballSub = Math.min(
        100,
        (ballSummary.peakSpeedPxS / PROVISIONAL_TARGETS.ballSpeedRefPxS) * 100
      );
      notes.push('Power: Ball sub-index normalised from uncalibrated px/s (calibrate for km/h).');
    }
  } else {
    notes.push('Power: No football trajectory detected.');
  }

  if (poseSummary.kickingFootPeakSpeedPxS !== null) {
    footSub = Math.min(
      100,
      (poseSummary.kickingFootPeakSpeedPxS / PROVISIONAL_TARGETS.footSpeedRefPxS) * 100
    );
  } else {
    notes.push('Power: Kicking ankle speed unavailable.');
  }

  let powerScore: number | null = null;
  if (ballSub !== null && footSub !== null) {
    powerScore = clampScore(0.65 * ballSub + 0.35 * footSub);
  } else if (ballSub !== null) {
    powerScore = clampScore(ballSub);
  } else if (footSub !== null) {
    powerScore = clampScore(footSub);
  }

  // 4. Combined overall score (exact baseline formula: floor((f + t + p) / 3))
  const overallScore =
    formScore !== null && techniqueScore !== null && powerScore !== null
      ? Math.floor((formScore + techniqueScore + powerScore) / 3)
      : null;

  if (overallScore === null) {
    notes.push(
      'Overall score omitted because one or more component measurements lacked reliable detections.'
    );
  }

  return {
    formScore,
    techniqueScore,
    powerScore,
    overallScore,
    rawOverallScore: overallScore,
    missPenaltyApplied: false,
    kickAgain: false,
    kickAgainReason: null,
    ballPowerSubindex: ballSub !== null ? Math.round(ballSub * 10) / 10 : null,
    footPowerSubindex: footSub !== null ? Math.round(footSub * 10) / 10 : null,
    powerUsedCalibratedKmh: usedCalibratedKmh,
    notes,
    disclaimer: PROVISIONAL_SCORE_DISCLAIMER,
  };
}

export const MISS_PENALTY_DEFAULTS = {
  factorHigh: 0.5,
  capHigh: 40,
  factorMedium: 0.7,
  capMedium: 55,
  factorLow: 1.0,
  capLow: 100,
} as const;

export function roundHalfUp(value: number): number {
  return Math.floor(value + 0.5 + 1e-9);
}

export function isResultUnconfirmed(
  goalResult: GoalDetectionResult | null | undefined
): boolean {
  if (!goalResult) return false;
  if (goalResult.status === 'UNCERTAIN') return true;
  if (goalResult.status === 'NO_GOAL') {
    if (goalResult.confidence === 'LOW') return true;
    if (goalResult.diagnostics?.inFlightFrames === 0) return true;
  }
  return false;
}

export function applyMissPenalty(
  scorecard: PerformanceScorecard,
  goalResult: GoalDetectionResult | null | undefined,
  cfg = MISS_PENALTY_DEFAULTS
): PerformanceScorecard {
  if (!goalResult) return scorecard;

  const rawOverall =
    scorecard.rawOverallScore !== undefined && scorecard.rawOverallScore !== null
      ? scorecard.rawOverallScore
      : scorecard.overallScore;

  if (isResultUnconfirmed(goalResult)) {
    const reason =
      goalResult.status === 'NO_GOAL' &&
      goalResult.diagnostics?.inFlightFrames === 0
        ? 'Result could not be confirmed (no in-flight ball movement detected). Please kick again.'
        : 'Result could not be confirmed (ball path unclear). Please kick again.';
    return {
      ...scorecard,
      overallScore: null,
      rawOverallScore: rawOverall,
      missPenaltyApplied: false,
      kickAgain: true,
      kickAgainReason: reason,
      notes: [...scorecard.notes, reason],
    };
  }

  if (scorecard.overallScore === null || rawOverall === null) return scorecard;
  if (goalResult.status !== 'NO_GOAL') return scorecard;

  let factor: number;
  let cap: number;
  if (goalResult.confidence === 'HIGH') {
    factor = cfg.factorHigh;
    cap = cfg.capHigh;
  } else if (goalResult.confidence === 'MEDIUM') {
    factor = cfg.factorMedium;
    cap = cfg.capMedium;
  } else {
    return scorecard;
  }

  const scaled = roundHalfUp(rawOverall * factor);
  const penalised = Math.max(0, Math.min(rawOverall, Math.min(cap, scaled)));

  return {
    ...scorecard,
    overallScore: penalised,
    rawOverallScore: rawOverall,
    missPenaltyApplied: true,
    kickAgain: false,
    kickAgainReason: null,
    notes: [
      ...scorecard.notes,
      `Missed goal: Overall reduced (${rawOverall} -> ${penalised}).`,
    ],
  };
}
