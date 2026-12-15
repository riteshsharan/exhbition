/**
 * Perspective-aware 4-point manual goalpost calibration and single-camera goal detection.
 *
 * Pure-TypeScript port of `python_prototype/goal_detector.py` so the live browser
 * Analyser matches the Python exhibition booth's exact geometry, homography, and
 * GOAL / NO_GOAL / UNCERTAIN decision gates.
 */

import type {
  BallDetection,
  GoalCalibrationData,
  GoalDetectionDiagnostics,
  GoalDetectionResult,
  GoalGeometrySummary,
  Point2D,
  TwoGoalpostsNorm,
} from '../types/analysis';

export const GOAL_MONOCULAR_LIMITATION =
  'Single-camera limitation: A single tilted camera cannot uniquely resolve 3D ' +
  'depth along an optical ray for airborne shots. Goal detection relies on ' +
  'perspective homography, directed crossing, apparent ball size, and net ' +
  'deceleration inside the goal; fast blurred shots or high balls aligned with ' +
  'the crossbar ray may be reported as Uncertain.';

type Matrix3x3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number],
];

function cross2d(ux: number, uy: number, vx: number, vy: number): number {
  return ux * vy - uy * vx;
}

function dist(a: Point2D, b: Point2D): number {
  return Math.hypot(b.x - a.x, b.y - a.y);
}

function roundTo(val: number, decimals: number): number {
  const factor = 10 ** decimals;
  return Math.round(val * factor) / factor;
}

function isConvexQuad(pts: readonly Point2D[]): boolean {
  if (pts.length !== 4) return false;
  let firstSign = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = pts[i];
    const p1 = pts[(i + 1) % 4];
    const p2 = pts[(i + 2) % 4];
    const c = cross2d(p1.x - p0.x, p1.y - p0.y, p2.x - p1.x, p2.y - p1.y);
    if (Math.abs(c) <= 1e-6) return false;
    const sign = c > 0 ? 1 : -1;
    if (firstSign === 0) firstSign = sign;
    else if (sign !== firstSign) return false;
  }
  return firstSign !== 0;
}

function quadArea(pts: readonly Point2D[]): number {
  let area2 = 0;
  for (let i = 0; i < 4; i++) {
    const p1 = pts[i];
    const p2 = pts[(i + 1) % 4];
    area2 += p1.x * p2.y - p2.x * p1.y;
  }
  return Math.abs(area2) * 0.5;
}

function det3x3(m: Matrix3x3): number {
  return (
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
  );
}

/**
 * Solve an 8x8 linear system Ax = b via Gaussian elimination with partial pivoting.
 */
function solveLinear8x8(aIn: number[][], bIn: number[]): number[] | null {
  const n = 8;
  const a = aIn.map((row, idx) => [...row, bIn[idx]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(a[col][col]);
    for (let r = col + 1; r < n; r++) {
      const cand = Math.abs(a[r][col]);
      if (cand > maxAbs) {
        maxAbs = cand;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = a[col];
      a[col] = a[pivotRow];
      a[pivotRow] = tmp;
    }

    const pivot = a[col][col];
    for (let c = col; c <= n; c++) {
      a[col][c] /= pivot;
    }
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = a[r][col];
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) {
        a[r][c] -= factor * a[col][c];
      }
    }
  }

  return a.map((row) => row[n]);
}

function solveHomography(
  src: readonly Point2D[],
  dst: readonly Point2D[]
): Matrix3x3 | null {
  if (src.length !== 4 || dst.length !== 4) return null;
  const aMat: number[][] = [];
  const bVec: number[] = [];

  for (let i = 0; i < 4; i++) {
    const x = src[i].x;
    const y = src[i].y;
    const u = dst[i].x;
    const v = dst[i].y;
    aMat.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    bVec.push(u);
    aMat.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    bVec.push(v);
  }

  const sol = solveLinear8x8(aMat, bVec);
  if (!sol) return null;

  const hMat: Matrix3x3 = [
    [sol[0], sol[1], sol[2]],
    [sol[3], sol[4], sol[5]],
    [sol[6], sol[7], 1.0],
  ];
  if (Math.abs(det3x3(hMat)) < 1e-12) return null;
  return hMat;
}

function applyHomography(hMat: Matrix3x3, pt: Point2D): Point2D | null {
  const vx = hMat[0][0] * pt.x + hMat[0][1] * pt.y + hMat[0][2];
  const vy = hMat[1][0] * pt.x + hMat[1][1] * pt.y + hMat[1][2];
  const vz = hMat[2][0] * pt.x + hMat[2][1] * pt.y + hMat[2][2];
  if (Math.abs(vz) < 1e-8) return null;
  return { x: vx / vz, y: vy / vz };
}

function segmentIntersection(
  a1: Point2D,
  a2: Point2D,
  b1: Point2D,
  b2: Point2D
): { pt: Point2D; tA: number; tB: number } | null {
  const rx = a2.x - a1.x;
  const ry = a2.y - a1.y;
  const sx = b2.x - b1.x;
  const sy = b2.y - b1.y;
  const denom = cross2d(rx, ry, sx, sy);
  if (Math.abs(denom) < 1e-9) return null;
  const qpx = b1.x - a1.x;
  const qpy = b1.y - a1.y;
  const t = cross2d(qpx, qpy, sx, sy) / denom;
  const u = cross2d(qpx, qpy, rx, ry) / denom;
  if (t >= -1e-6 && t <= 1 + 1e-6 && u >= -1e-6 && u <= 1 + 1e-6) {
    const tc = Math.max(0, Math.min(1, t));
    const uc = Math.max(0, Math.min(1, u));
    return {
      pt: { x: a1.x + tc * rx, y: a1.y + tc * ry },
      tA: tc,
      tB: uc,
    };
  }
  return null;
}

export function getPostsPx(
  cal: GoalCalibrationData,
  frameW?: number,
  frameH?: number
): {
  post1Bottom: Point2D;
  post1Top: Point2D;
  post2Bottom: Point2D;
  post2Top: Point2D;
} {
  const w = frameW && frameW > 0 ? frameW : cal.refFrameSize[0];
  const h = frameH && frameH > 0 ? frameH : cal.refFrameSize[1];
  return {
    post1Bottom: { x: cal.post1BottomNorm.x * w, y: cal.post1BottomNorm.y * h },
    post1Top: { x: cal.post1TopNorm.x * w, y: cal.post1TopNorm.y * h },
    post2Bottom: { x: cal.post2BottomNorm.x * w, y: cal.post2BottomNorm.y * h },
    post2Top: { x: cal.post2TopNorm.x * w, y: cal.post2TopNorm.y * h },
  };
}

/**
 * Return [leftBot, leftTop, rightTop, rightBot] ordered for non-twisted homography.
 */
export function getCanonicalQuadPx(
  cal: GoalCalibrationData,
  frameW?: number,
  frameH?: number
): [Point2D, Point2D, Point2D, Point2D] {
  const pts = getPostsPx(cal, frameW, frameH);
  let p1b = pts.post1Bottom;
  let p1t = pts.post1Top;
  let p2b = pts.post2Bottom;
  let p2t = pts.post2Top;

  if (p1b.y < p1t.y) [p1b, p1t] = [p1t, p1b];
  if (p2b.y < p2t.y) [p2b, p2t] = [p2t, p2b];

  const p1MidX = 0.5 * (p1b.x + p1t.x);
  const p2MidX = 0.5 * (p2b.x + p2t.x);
  if (p1MidX <= p2MidX) {
    return [p1b, p1t, p2t, p2b];
  }
  return [p2b, p2t, p1t, p1b];
}

export function validateGoalCalibration(
  cal: GoalCalibrationData,
  frameW?: number,
  frameH?: number
): { valid: boolean; message: string } {
  const w = Math.trunc(frameW && frameW > 0 ? frameW : cal.refFrameSize[0]);
  const h = Math.trunc(frameH && frameH > 0 ? frameH : cal.refFrameSize[1]);
  if (w <= 0 || h <= 0) {
    return { valid: false, message: 'Invalid reference frame dimensions.' };
  }
  const quad = getCanonicalQuadPx(cal, w, h);
  const [lb, lt, rt, rb] = quad;
  const hLeft = dist(lb, lt);
  const hRight = dist(rb, rt);
  const wBot = dist(lb, rb);
  const wTop = dist(lt, rt);

  if (hLeft < 12 || hRight < 12) {
    return {
      valid: false,
      message: 'Each goalpost must span at least 12 pixels between bottom and top.',
    };
  }
  if (wBot < 12 || wTop < 12) {
    return {
      valid: false,
      message: 'The two goalposts must be separated by at least 12 pixels.',
    };
  }
  if (!isConvexQuad(quad)) {
    return {
      valid: false,
      message:
        'Selected goalpost boundaries cross or collapse; adjust corners to form a convex goal mouth.',
    };
  }
  if (quadArea(quad) < 200) {
    return { valid: false, message: 'Calibrated goal area is too small.' };
  }
  if (cal.goalHeightM !== null && cal.goalHeightM <= 0) {
    return {
      valid: false,
      message: 'Optional goal height must be positive (> 0 m) when provided.',
    };
  }
  return { valid: true, message: 'Valid goal calibration.' };
}

function buildHomographyToUv(
  cal: GoalCalibrationData,
  frameW?: number,
  frameH?: number
): Matrix3x3 | null {
  if (!validateGoalCalibration(cal, frameW, frameH).valid) return null;
  const quad = getCanonicalQuadPx(cal, frameW, frameH);
  const unitDst: Point2D[] = [
    { x: 0, y: 0 },
    { x: 0, y: 1 },
    { x: 1, y: 1 },
    { x: 1, y: 0 },
  ];
  return solveHomography(quad, unitDst);
}

function buildUvToPxHomography(
  cal: GoalCalibrationData,
  frameW?: number,
  frameH?: number
): Matrix3x3 | null {
  if (!validateGoalCalibration(cal, frameW, frameH).valid) return null;
  const quad = getCanonicalQuadPx(cal, frameW, frameH);
  const unitSrc: Point2D[] = [
    { x: 0, y: 0 },
    { x: 0, y: 1 },
    { x: 1, y: 1 },
    { x: 1, y: 0 },
  ];
  return solveHomography(unitSrc, quad);
}

export function pxToGoalUv(
  cal: GoalCalibrationData,
  pt: Point2D,
  frameW?: number,
  frameH?: number
): Point2D | null {
  const hMat = buildHomographyToUv(cal, frameW, frameH);
  return hMat ? applyHomography(hMat, pt) : null;
}

export function goalUvToPx(
  cal: GoalCalibrationData,
  uv: Point2D,
  frameW?: number,
  frameH?: number
): Point2D | null {
  const hInv = buildUvToPxHomography(cal, frameW, frameH);
  return hInv ? applyHomography(hInv, uv) : null;
}

export function getGoalGeometrySummary(
  cal: GoalCalibrationData,
  frameW?: number,
  frameH?: number
): GoalGeometrySummary {
  const pts = getPostsPx(cal, frameW, frameH);
  const p1H = dist(pts.post1Bottom, pts.post1Top);
  const p2H = dist(pts.post2Bottom, pts.post2Top);
  const p1Tilt =
    (Math.atan2(
      pts.post1Top.x - pts.post1Bottom.x,
      Math.max(1e-6, pts.post1Bottom.y - pts.post1Top.y)
    ) *
      180) /
    Math.PI;
  const p2Tilt =
    (Math.atan2(
      pts.post2Top.x - pts.post2Bottom.x,
      Math.max(1e-6, pts.post2Bottom.y - pts.post2Top.y)
    ) *
      180) /
    Math.PI;
  const ratio = Math.max(p1H, p2H) / Math.max(1, Math.min(p1H, p2H));

  return {
    post1HeightPx: roundTo(p1H, 1),
    post2HeightPx: roundTo(p2H, 1),
    perspectiveHeightRatio: roundTo(ratio, 3),
    post1TiltDeg: roundTo(p1Tilt, 1),
    post2TiltDeg: roundTo(p2Tilt, 1),
    goalHeightM: cal.goalHeightM !== null ? roundTo(cal.goalHeightM, 3) : null,
    post1LengthM:
      cal.post1LengthM !== undefined && cal.post1LengthM !== null
        ? roundTo(cal.post1LengthM, 3)
        : null,
    post2LengthM:
      cal.post2LengthM !== undefined && cal.post2LengthM !== null
        ? roundTo(cal.post2LengthM, 3)
        : null,
  };
}

export function buildGoalCalibrationFromPoints(
  post1PtA: Point2D,
  post1PtB: Point2D,
  post2PtA: Point2D,
  post2PtB: Point2D,
  frameWidth: number,
  frameHeight: number,
  goalHeightM?: number | null,
  post1LengthM?: number | null,
  post2LengthM?: number | null
): { calibration: GoalCalibrationData | null; message: string } {
  if (frameWidth <= 0 || frameHeight <= 0) {
    return { calibration: null, message: 'Invalid camera frame dimensions.' };
  }

  const [p1Bot, p1Top] =
    post1PtA.y >= post1PtB.y ? [post1PtA, post1PtB] : [post1PtB, post1PtA];
  const [p2Bot, p2Top] =
    post2PtA.y >= post2PtB.y ? [post2PtA, post2PtB] : [post2PtB, post2PtA];

  const p1Len =
    post1LengthM !== undefined && post1LengthM !== null && post1LengthM > 0
      ? post1LengthM
      : null;
  const p2Len =
    post2LengthM !== undefined && post2LengthM !== null && post2LengthM > 0
      ? post2LengthM
      : null;

  if (
    goalHeightM !== undefined &&
    goalHeightM !== null &&
    (!Number.isFinite(goalHeightM) || goalHeightM <= 0)
  ) {
    return {
      calibration: null,
      message: 'Optional goal height must be greater than 0 m (or leave blank).',
    };
  }
  const gh =
    goalHeightM !== undefined && goalHeightM !== null && goalHeightM > 0
      ? goalHeightM
      : p1Len !== null && p2Len !== null
        ? (p1Len + p2Len) / 2
        : (p1Len ?? p2Len);

  const cal: GoalCalibrationData = {
    post1BottomNorm: { x: p1Bot.x / frameWidth, y: p1Bot.y / frameHeight },
    post1TopNorm: { x: p1Top.x / frameWidth, y: p1Top.y / frameHeight },
    post2BottomNorm: { x: p2Bot.x / frameWidth, y: p2Bot.y / frameHeight },
    post2TopNorm: { x: p2Top.x / frameWidth, y: p2Top.y / frameHeight },
    refFrameSize: [Math.round(frameWidth), Math.round(frameHeight)],
    goalHeightM: gh,
    post1LengthM: p1Len,
    post2LengthM: p2Len,
  };

  const { valid, message } = validateGoalCalibration(cal, frameWidth, frameHeight);
  if (!valid) {
    return { calibration: null, message };
  }
  return { calibration: cal, message };
}

function parseOptionalPositiveLength(raw: string, label: string): {
  value: number | null;
  error: string | null;
} {
  const trimmed = raw.trim();
  if (trimmed.length === 0) return { value: null, error: null };
  const val = Number.parseFloat(trimmed);
  if (!Number.isFinite(val) || val <= 0) {
    return { value: null, error: `${label} must be > 0 m.` };
  }
  return { value: val, error: null };
}

export function evaluateGoalpostsNorm(
  goalPostsNorm: TwoGoalpostsNorm,
  frameWidth: number,
  frameHeight: number,
  post1LengthInput: string,
  post2LengthInput = ''
): {
  calibration: GoalCalibrationData | null;
  statusMessage: string;
  isError: boolean;
} {
  const p1 = goalPostsNorm.post1;
  const p2 = goalPostsNorm.post2;

  const parsedP1 = parseOptionalPositiveLength(post1LengthInput, 'Post 1 length');
  if (parsedP1.error) {
    return {
      calibration: null,
      statusMessage: parsedP1.error,
      isError: true,
    };
  }
  const parsedP2 = parseOptionalPositiveLength(post2LengthInput, 'Post 2 length');
  if (parsedP2.error) {
    return {
      calibration: null,
      statusMessage: parsedP2.error,
      isError: true,
    };
  }

  const p1Len = parsedP1.value;
  const p2Len = parsedP2.value;
  const parsedHeight =
    p1Len !== null && p2Len !== null ? (p1Len + p2Len) / 2 : (p1Len ?? p2Len);

  if (p1.length < 2 || p2.length < 2) {
    if (p1.length === 0 && p2.length === 0) {
      return {
        calibration: null,
        statusMessage:
          'Goalposts not set. Click bottom & top of Post 1, then bottom & top of Post 2.',
        isError: false,
      };
    }
    return {
      calibration: null,
      statusMessage: `Post 1: ${p1.length}/2 pts · Post 2: ${p2.length}/2 pts — click bottom & top of both goalposts.`,
      isError: false,
    };
  }

  const { calibration, message } = buildGoalCalibrationFromPoints(
    { x: p1[0].x * frameWidth, y: p1[0].y * frameHeight },
    { x: p1[1].x * frameWidth, y: p1[1].y * frameHeight },
    { x: p2[0].x * frameWidth, y: p2[0].y * frameHeight },
    { x: p2[1].x * frameWidth, y: p2[1].y * frameHeight },
    frameWidth,
    frameHeight,
    parsedHeight,
    p1Len,
    p2Len
  );

  if (!calibration) {
    return {
      calibration: null,
      statusMessage: message,
      isError: true,
    };
  }

  const geom = getGoalGeometrySummary(calibration, frameWidth, frameHeight);
  const lengthParts: string[] = [];
  if (geom.post1LengthM !== null && geom.post1LengthM !== undefined) {
    lengthParts.push(`P1 ${geom.post1LengthM.toFixed(2)} m`);
  }
  if (geom.post2LengthM !== null && geom.post2LengthM !== undefined) {
    lengthParts.push(`P2 ${geom.post2LengthM.toFixed(2)} m`);
  }
  const heightNote =
    lengthParts.length > 0
      ? ` · ${lengthParts.join(' / ')}`
      : geom.goalHeightM !== null
        ? ` · Goal height ${geom.goalHeightM.toFixed(2)} m`
        : '';
  return {
    calibration,
    statusMessage: `2 Goalposts calibrated · Post 1 ${geom.post1HeightPx.toFixed(0)} px (${geom.post1TiltDeg >= 0 ? '+' : ''}${geom.post1TiltDeg.toFixed(1)}°) · Post 2 ${geom.post2HeightPx.toFixed(0)} px (${geom.post2TiltDeg >= 0 ? '+' : ''}${geom.post2TiltDeg.toFixed(1)}°) · Ratio ${geom.perspectiveHeightRatio.toFixed(2)}×${heightNote}`,
    isError: false,
  };
}

function describeGoalSpot(u: number, v: number): string {
  const horiz = u < 0.33 ? 'Left' : u > 0.67 ? 'Right' : 'Centre';
  const vert = v < 0.33 ? 'Bottom' : v > 0.67 ? 'Top' : 'Mid';
  if (horiz === 'Centre' && vert === 'Mid') return 'Centre';
  if (vert === 'Mid') return horiz;
  if (horiz === 'Centre') return `${vert} centre`;
  return `${vert} ${horiz.toLowerCase()} corner`;
}

function apparentRadiusFromDet(det: BallDetection): number {
  if (
    det.apparentRadiusPx !== undefined &&
    det.apparentRadiusPx !== null &&
    det.apparentRadiusPx > 1
  ) {
    return det.apparentRadiusPx;
  }
  const bw = Math.max(1, det.bbox.x2 - det.bbox.x1);
  const bh = Math.max(1, det.bbox.y2 - det.bbox.y1);
  if (Math.max(bw, bh) / Math.min(bw, bh) > 1.35) {
    return 0.5 * Math.min(bw, bh);
  }
  return 0.5 * Math.sqrt(bw * bh);
}

function pointInUnitBox(uv: Point2D, margin = 0): boolean {
  return (
    uv.x >= -margin &&
    uv.x <= 1 + margin &&
    uv.y >= -margin &&
    uv.y <= 1 + margin
  );
}

function interiorDepth(uv: Point2D): number {
  return Math.min(uv.x, 1 - uv.x, uv.y, 1 - uv.y);
}

function segmentEntersUnitBox(
  uv1: Point2D,
  uv2: Point2D
): { entryUv: Point2D; tSeg: number } | null {
  if (pointInUnitBox(uv1, 0)) {
    return { entryUv: uv1, tSeg: 0 };
  }
  const edges: Array<[Point2D, Point2D]> = [
    [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
    ],
    [
      { x: 1, y: 0 },
      { x: 1, y: 1 },
    ],
    [
      { x: 1, y: 1 },
      { x: 0, y: 1 },
    ],
    [
      { x: 0, y: 1 },
      { x: 0, y: 0 },
    ],
  ];

  let bestT = 2;
  let bestPt: Point2D | null = null;
  for (const [e1, e2] of edges) {
    const hit = segmentIntersection(uv1, uv2, e1, e2);
    if (hit && hit.tA < bestT) {
      bestT = hit.tA;
      bestPt = hit.pt;
    }
  }
  if (bestPt) return { entryUv: bestPt, tSeg: bestT };
  return null;
}

function segmentExitsUnitBox(
  _uv1: Point2D,
  uv2: Point2D,
  tol = 0.02
): { edge: string; pt: Point2D } | null {
  if (pointInUnitBox(uv2, tol)) return null;
  if (uv2.y > 1 + tol) return { edge: 'crossbar_top', pt: uv2 };
  if (uv2.x < -tol) return { edge: 'left_outside', pt: uv2 };
  if (uv2.x > 1 + tol) return { edge: 'right_outside', pt: uv2 };
  if (uv2.y < -tol) return { edge: 'front_kicker_side', pt: uv2 };
  return null;
}

export interface DetectGoalCrossingOptions {
  detections: readonly BallDetection[];
  goalCal: GoalCalibrationData | null | undefined;
  frameWidth: number;
  frameHeight: number;
  ballSeedXY?: Point2D | null;
  ballSeedRadiusPx?: number | null;
  ballSeedFrameSize?: [number, number] | null;
  ballDiameterM?: number;
}

export function detectGoalCrossing(
  options: DetectGoalCrossingOptions
): GoalDetectionResult {
  const {
    detections,
    goalCal,
    frameWidth,
    frameHeight,
    ballSeedXY = null,
    ballSeedRadiusPx = null,
    ballSeedFrameSize = null,
    ballDiameterM = 0.22,
  } = options;

  if (!goalCal) {
    return {
      status: 'NOT_CALIBRATED',
      reason: 'Goalposts not calibrated yet.',
      confidence: 'N/A',
      spotLabel: null,
      crossingFrame: null,
      crossingXY: null,
      crossingUV: null,
      entryMode: null,
      limitations: [GOAL_MONOCULAR_LIMITATION],
      diagnostics: {},
    };
  }

  const val = validateGoalCalibration(goalCal, frameWidth, frameHeight);
  if (!val.valid) {
    return {
      status: 'NOT_CALIBRATED',
      reason: `Goal calibration invalid: ${val.message}`,
      confidence: 'N/A',
      spotLabel: null,
      crossingFrame: null,
      crossingXY: null,
      crossingUV: null,
      entryMode: null,
      limitations: [GOAL_MONOCULAR_LIMITATION],
      diagnostics: {},
    };
  }

  const hToUv = buildHomographyToUv(goalCal, frameWidth, frameHeight);
  const hToPx = buildUvToPxHomography(goalCal, frameWidth, frameHeight);
  if (!hToUv || !hToPx) {
    return {
      status: 'NOT_CALIBRATED',
      reason: 'Failed to compute perspective homography for goalposts.',
      confidence: 'N/A',
      spotLabel: null,
      crossingFrame: null,
      crossingXY: null,
      crossingUV: null,
      entryMode: null,
      limitations: [GOAL_MONOCULAR_LIMITATION],
      diagnostics: {},
    };
  }

  const quad = getCanonicalQuadPx(goalCal, frameWidth, frameHeight);
  const [leftBot, , , rightBot] = quad;
  const geom = getGoalGeometrySummary(goalCal, frameWidth, frameHeight);

  const limitations: string[] = [GOAL_MONOCULAR_LIMITATION];
  if (goalCal.goalHeightM === null) {
    limitations.push(
      'Goal physical height not provided — apparent ball-size depth validation uses relative spot size only.'
    );
  }
  if (geom.perspectiveHeightRatio >= 1.35) {
    limitations.push(
      `Strong perspective skew between posts (height ratio ${geom.perspectiveHeightRatio.toFixed(2)}x); spatial resolution near the smaller far post is lower.`
    );
  }

  const validDets = [...detections]
    .sort((a, b) => a.frameIndex - b.frameIndex)
    .filter((d) => !d.rejectedOutlier);

  const flightDets = validDets.filter((d) => Boolean(d.inFlight));
  if (flightDets.length === 0) {
    return {
      status: 'NO_GOAL',
      reason: 'No kick launch / in-flight ball movement detected.',
      confidence: 'MEDIUM',
      spotLabel: null,
      crossingFrame: null,
      crossingXY: null,
      crossingUV: null,
      entryMode: null,
      limitations,
      diagnostics: { inFlightFrames: 0 },
    };
  }

  const firstFlyIdx = flightDets[0].frameIndex;
  const preDets = validDets.filter(
    (d) => !d.inFlight && d.frameIndex < firstFlyIdx
  );
  const traj: BallDetection[] =
    preDets.length > 0 ? [preDets[preDets.length - 1], ...flightDets] : [...flightDets];

  if (traj.length < 2) {
    return {
      status: 'UNCERTAIN',
      reason: 'Insufficient in-flight ball frames to evaluate goal crossing.',
      confidence: 'LOW',
      spotLabel: null,
      crossingFrame: null,
      crossingXY: null,
      crossingUV: null,
      entryMode: null,
      limitations: [...limitations, 'Only 1 in-flight detection recorded.'],
      diagnostics: { inFlightFrames: flightDets.length },
    };
  }

  let spotXY: Point2D;
  if (ballSeedXY) {
    if (
      ballSeedFrameSize &&
      ballSeedFrameSize[0] > 0 &&
      ballSeedFrameSize[1] > 0
    ) {
      const sx = frameWidth / ballSeedFrameSize[0];
      const sy = frameHeight / ballSeedFrameSize[1];
      spotXY = { x: ballSeedXY.x * sx, y: ballSeedXY.y * sy };
    } else {
      spotXY = { x: ballSeedXY.x, y: ballSeedXY.y };
    }
  } else {
    spotXY = traj[0].center;
  }

  const spotUv = applyHomography(hToUv, spotXY);
  if (spotUv && pointInUnitBox(spotUv, 0) && interiorDepth(spotUv) > 0.08) {
    limitations.push(
      'Ball starting spot appears inside the 2D goal mouth quad; ground-line direction cues may be degraded.'
    );
  }

  const baseVecX = rightBot.x - leftBot.x;
  const baseVecY = rightBot.y - leftBot.y;
  const baseLen = Math.max(1e-6, Math.hypot(baseVecX, baseVecY));
  const cSpot = cross2d(
    baseVecX,
    baseVecY,
    spotXY.x - leftBot.x,
    spotXY.y - leftBot.y
  );
  const kickerSign = cSpot >= 0 ? 1 : -1;

  const groundSignedDist = (pt: Point2D): number =>
    (kickerSign *
      cross2d(baseVecX, baseVecY, pt.x - leftBot.x, pt.y - leftBot.y)) /
    baseLen;

  const uvs: Array<Point2D | null> = traj.map((d) =>
    applyHomography(hToUv, d.center)
  );
  const sds: number[] = traj.map((d) => groundSignedDist(d.center));
  const radii: number[] = traj.map((d) => apparentRadiusFromDet(d));
  const speeds: number[] = traj.map((d, i) => {
    if (d.speedPxS !== null && Number.isFinite(d.speedPxS)) return d.speedPxS;
    if (i > 0) {
      const dt = Math.max(1e-4, d.timestampSec - traj[i - 1].timestampSec);
      return dist(traj[i - 1].center, d.center) / dt;
    }
    return 0;
  });

  const rSpot =
    ballSeedRadiusPx && ballSeedRadiusPx > 1 ? ballSeedRadiusPx : radii[0];

  // 1. Directed ground goal-line crossing (kicker side -> goal side)
  let groundCrossIdx: number | null = null;
  let groundCrossU: number | null = null;
  let groundCrossXY: Point2D | null = null;
  for (let i = 1; i < traj.length; i++) {
    if (sds[i - 1] > 0 && sds[i] <= 0) {
      const denom = sds[i - 1] - sds[i];
      const frac = Math.max(0, Math.min(1, sds[i - 1] / Math.max(1e-6, denom)));
      const ix =
        traj[i - 1].center.x + frac * (traj[i].center.x - traj[i - 1].center.x);
      const iy =
        traj[i - 1].center.y + frac * (traj[i].center.y - traj[i - 1].center.y);
      const crossUv = applyHomography(hToUv, { x: ix, y: iy });
      const uVal =
        crossUv !== null
          ? crossUv.x
          : ((ix - leftBot.x) * baseVecX + (iy - leftBot.y) * baseVecY) /
            (baseLen * baseLen);
      groundCrossIdx = i;
      groundCrossU = uVal;
      groundCrossXY = { x: ix, y: iy };
      break;
    }
  }

  // 2. Scan for 2D goal-mouth quad entry
  let entryIdx: number | null = null;
  let entryUv: Point2D | null = null;
  let entryXY: Point2D | null = null;
  for (let i = 1; i < traj.length; i++) {
    const uvPrev = uvs[i - 1];
    const uvCurr = uvs[i];
    if (!uvPrev || !uvCurr) continue;
    const hit = segmentEntersUnitBox(uvPrev, uvCurr);
    if (hit) {
      entryIdx = i;
      entryUv = hit.entryUv;
      entryXY = {
        x:
          traj[i - 1].center.x +
          hit.tSeg * (traj[i].center.x - traj[i - 1].center.x),
        y:
          traj[i - 1].center.y +
          hit.tSeg * (traj[i].center.y - traj[i - 1].center.y),
      };
      break;
    }
  }

  if (entryIdx === null || !entryUv) {
    if (groundCrossIdx !== null && groundCrossU !== null) {
      const sideDesc = groundCrossU < 0 ? 'wide left' : 'wide right';
      return {
        status: 'NO_GOAL',
        reason: `Ball crossed the goal-line plane ${sideDesc} outside the posts (u=${groundCrossU.toFixed(2)}).`,
        confidence: 'HIGH',
        spotLabel: null,
        crossingFrame: traj[groundCrossIdx].frameIndex,
        crossingXY: groundCrossXY,
        crossingUV: { x: groundCrossU, y: 0 },
        entryMode: 'outside_posts',
        limitations,
        diagnostics: { groundCrossU: roundTo(groundCrossU, 3) },
      };
    }
    return {
      status: 'NO_GOAL',
      reason: 'Ball trajectory stayed outside the calibrated goalpost boundaries.',
      confidence: 'HIGH',
      spotLabel: null,
      crossingFrame: null,
      crossingXY: null,
      crossingUV: null,
      entryMode: 'no_overlap',
      limitations,
      diagnostics: { inFlightFrames: flightDets.length },
    };
  }

  // Measure interior trajectory after entryIdx
  const insideUvs: Point2D[] = [];
  let maxDepth = interiorDepth(entryUv);
  let deepestUv: Point2D = entryUv;
  let deepestIdx = entryIdx;
  let exitEdge: string | null = null;
  let exitIdx: number | null = null;

  for (let j = entryIdx; j < traj.length; j++) {
    const uvJ = uvs[j];
    if (!uvJ) continue;
    if (pointInUnitBox(uvJ, 0.02)) {
      insideUvs.push(uvJ);
      const dIn = interiorDepth(uvJ);
      if (dIn > maxDepth) {
        maxDepth = dIn;
        deepestUv = uvJ;
        deepestIdx = j;
      }
    } else {
      const prevUv = j === entryIdx ? entryUv : (uvs[j - 1] ?? entryUv);
      if (j === entryIdx) {
        const ext = segmentExitsUnitBox(entryUv, uvJ, 0.02);
        const midUv: Point2D = {
          x: 0.5 * (entryUv.x + Math.max(0, Math.min(1, uvJ.x))),
          y: 0.5 * (entryUv.y + Math.max(0, Math.min(1, uvJ.y))),
        };
        if (pointInUnitBox(midUv, 0.02)) {
          const dMid = interiorDepth(midUv);
          if (dMid > maxDepth) {
            maxDepth = dMid;
            deepestUv = midUv;
            deepestIdx = j;
          }
        }
        if (ext) {
          exitEdge = ext.edge;
          exitIdx = j;
          break;
        }
      } else {
        const ext = segmentExitsUnitBox(prevUv, uvJ, 0.02);
        if (ext) {
          exitEdge = ext.edge;
          exitIdx = j;
          break;
        }
      }
    }
  }

  // Apparent ball radius depth validation
  const uRef = Math.max(0, Math.min(1, deepestUv.x));
  const rAtEntry = radii[deepestIdx];
  let sizeRatioGoal: number | null = null;
  let rExpectedGoal: number | null = null;
  if (goalCal.goalHeightM !== null) {
    const topPx = applyHomography(hToPx, { x: uRef, y: 1 });
    const botPx = applyHomography(hToPx, { x: uRef, y: 0 });
    if (topPx && botPx) {
      const hPostU = dist(botPx, topPx);
      rExpectedGoal = (ballDiameterM / (2 * goalCal.goalHeightM)) * hPostU;
      if (rExpectedGoal > 1) {
        sizeRatioGoal = rAtEntry / rExpectedGoal;
      }
    }
  }

  const sizeRatioSpot = rAtEntry / Math.max(1, rSpot);

  // Speed / net-capture analysis after entering the goal quad
  const preEntrySpeeds = speeds.slice(0, entryIdx + 1).filter((s) => s > 1);
  const vEntry =
    preEntrySpeeds.length > 0
      ? Math.max(...preEntrySpeeds.slice(-2))
      : speeds[entryIdx];
  const postSpeeds = speeds.slice(entryIdx + 1);
  const minPostSpeed =
    postSpeeds.length > 0 ? Math.min(...postSpeeds) : vEntry;

  const deceleratedInNet =
    postSpeeds.length >= 1 &&
    maxDepth >= 0.05 &&
    vEntry > 20 &&
    (minPostSpeed <= 0.45 * vEntry || minPostSpeed < 60);

  let reboundedInsideNet = false;
  if (traj.length >= entryIdx + 3) {
    const vInX = traj[entryIdx].center.x - traj[entryIdx - 1].center.x;
    const vInY = traj[entryIdx].center.y - traj[entryIdx - 1].center.y;
    const inNorm = Math.hypot(vInX, vInY);
    if (inNorm > 1e-3) {
      for (let j = entryIdx + 1; j < traj.length; j++) {
        const dxJ = traj[j].center.x - traj[j - 1].center.x;
        const dyJ = traj[j].center.y - traj[j - 1].center.y;
        const dot = (dxJ * vInX + dyJ * vInY) / inNorm;
        if (dot < -3 && maxDepth >= 0.08) {
          reboundedInsideNet = true;
          break;
        }
      }
    }
  }

  const lastUv = uvs[uvs.length - 1];
  const endedInsideGoal =
    lastUv !== null &&
    pointInUnitBox(lastUv, 0) &&
    maxDepth >= 0.06 &&
    insideUvs.length >= 2 &&
    exitEdge === null;

  const netCaptured =
    deceleratedInNet || reboundedInsideNet || endedInsideGoal;

  const diagnostics: GoalDetectionDiagnostics = {
    inFlightFrames: flightDets.length,
    entryUv: [roundTo(entryUv.x, 3), roundTo(entryUv.y, 3)],
    deepestUv: [roundTo(deepestUv.x, 3), roundTo(deepestUv.y, 3)],
    maxInteriorDepth: roundTo(maxDepth, 3),
    groundCrossU: groundCrossU !== null ? roundTo(groundCrossU, 3) : null,
    exitEdge,
    vEntryPxS: roundTo(vEntry, 1),
    minPostSpeedPxS: roundTo(minPostSpeed, 1),
    netCaptured,
    sizeRatioVsSpot: roundTo(sizeRatioSpot, 2),
    sizeRatioVsGoalPlane:
      sizeRatioGoal !== null ? roundTo(sizeRatioGoal, 2) : null,
    rExpectedGoalPx: rExpectedGoal !== null ? roundTo(rExpectedGoal, 1) : null,
    rMeasuredPx: roundTo(rAtEntry, 1),
  };

  // --- Decision Gate A: Pure boundary graze / woodwork rebound without interior penetration ---
  if (maxDepth < 0.035 && exitEdge !== null) {
    return {
      status: 'NO_GOAL',
      reason:
        'Ball only grazed the 2D goalpost/crossbar boundary without entering the goal interior.',
      confidence: 'HIGH',
      spotLabel: null,
      crossingFrame: traj[entryIdx].frameIndex,
      crossingXY: entryXY,
      crossingUV: entryUv,
      entryMode: 'boundary_graze',
      limitations,
      diagnostics,
    };
  }

  // --- Decision Gate B: Apparent ball size contradicts goal-plane depth ---
  if (sizeRatioGoal !== null && rExpectedGoal !== null) {
    if (sizeRatioGoal > 1.75) {
      return {
        status: 'NO_GOAL',
        reason: `Ball overlapped the 2D goal region, but its apparent size (${rAtEntry.toFixed(1)} px vs expected ${rExpectedGoal.toFixed(1)} px) indicates it passed in front of the goal.`,
        confidence: 'MEDIUM',
        spotLabel: null,
        crossingFrame: traj[entryIdx].frameIndex,
        crossingXY: entryXY,
        crossingUV: entryUv,
        entryMode: '2d_overlap_in_front',
        limitations,
        diagnostics,
      };
    }
    if (sizeRatioGoal < 0.45) {
      return {
        status: 'NO_GOAL',
        reason: `Ball overlapped the 2D goal region, but its apparent size (${rAtEntry.toFixed(1)} px vs expected ${rExpectedGoal.toFixed(1)} px) indicates it passed well behind the goal.`,
        confidence: 'MEDIUM',
        spotLabel: null,
        crossingFrame: traj[entryIdx].frameIndex,
        crossingXY: entryXY,
        crossingUV: entryUv,
        entryMode: '2d_overlap_behind',
        limitations,
        diagnostics,
      };
    }
  } else if (sizeRatioSpot > 1.85 && !netCaptured) {
    return {
      status: 'NO_GOAL',
      reason:
        'Ball grew dramatically larger than at the spot without net capture (passed wide toward camera).',
      confidence: 'MEDIUM',
      spotLabel: null,
      crossingFrame: traj[entryIdx].frameIndex,
      crossingXY: entryXY,
      crossingUV: entryUv,
      entryMode: '2d_overlap_in_front',
      limitations,
      diagnostics,
    };
  }

  // --- Decision Gate C: High-speed pass-through exiting opposite edge (not caught by net) ---
  if (exitEdge !== null && !netCaptured) {
    if (exitEdge === 'crossbar_top') {
      return {
        status: 'NO_GOAL',
        reason:
          'Ball passed over the crossbar (2D overlap during upward flight, no net capture).',
        confidence: 'HIGH',
        spotLabel: null,
        crossingFrame:
          exitIdx !== null
            ? traj[exitIdx].frameIndex
            : traj[entryIdx].frameIndex,
        crossingXY: entryXY,
        crossingUV: deepestUv,
        entryMode: 'over_crossbar',
        limitations,
        diagnostics,
      };
    }
    if (exitEdge === 'front_kicker_side') {
      return {
        status: 'NO_GOAL',
        reason:
          'Ball bounced back toward the kicker without entering/settling inside the goal.',
        confidence: 'MEDIUM',
        spotLabel: null,
        crossingFrame: traj[entryIdx].frameIndex,
        crossingXY: entryXY,
        crossingUV: deepestUv,
        entryMode: 'rebound_out',
        limitations,
        diagnostics,
      };
    }
    return {
      status: 'NO_GOAL',
      reason:
        'Ball overlapped and exited the side of the 2D goal quad at speed without net deceleration (likely passed wide outside the goal plane).',
      confidence: 'MEDIUM',
      spotLabel: null,
      crossingFrame:
        exitIdx !== null ? traj[exitIdx].frameIndex : traj[entryIdx].frameIndex,
      crossingXY: entryXY,
      crossingUV: deepestUv,
      entryMode: `pass_through_${exitEdge}`,
      limitations,
      diagnostics,
    };
  }

  // --- Decision Gate D: Valid GOAL (ground-line crossing OR airborne entry + net capture) ---
  const groundValid =
    groundCrossIdx !== null &&
    groundCrossU !== null &&
    groundCrossU >= 0.03 &&
    groundCrossU <= 0.97 &&
    deepestUv.y <= 0.96;

  if (
    groundValid &&
    groundCrossIdx !== null &&
    groundCrossU !== null &&
    (netCaptured ||
      (insideUvs.length >= 2 &&
        lastUv !== null &&
        sds[sds.length - 1] <= 0 &&
        deepestUv.y <= 0.35))
  ) {
    const spotUvPt: Point2D = {
      x: Math.max(0, Math.min(1, groundCrossU)),
      y: Math.max(0, Math.min(1, deepestUv.y)),
    };
    return {
      status: 'GOAL',
      reason:
        'Ball crossed the calibrated ground goal line between both posts and remained/settled inside the goal.',
      confidence: netCaptured ? 'HIGH' : 'MEDIUM',
      spotLabel: describeGoalSpot(spotUvPt.x, spotUvPt.y),
      crossingFrame: traj[groundCrossIdx].frameIndex,
      crossingXY: groundCrossXY,
      crossingUV: spotUvPt,
      entryMode: 'ground_crossing',
      limitations,
      diagnostics,
    };
  }

  if (netCaptured && maxDepth >= 0.05) {
    const spotUvPt: Point2D = {
      x: Math.max(0, Math.min(1, deepestUv.x)),
      y: Math.max(0, Math.min(1, deepestUv.y)),
    };
    const conf = deceleratedInNet || reboundedInsideNet ? 'HIGH' : 'MEDIUM';
    return {
      status: 'GOAL',
      reason:
        'Ball entered the perspective-calibrated goal mouth interior and showed net capture (deceleration/rebound/occlusion inside goal).',
      confidence: conf,
      spotLabel: describeGoalSpot(spotUvPt.x, spotUvPt.y),
      crossingFrame: traj[deepestIdx].frameIndex,
      crossingXY: traj[deepestIdx].center,
      crossingUV: spotUvPt,
      entryMode: 'interior_net_capture',
      limitations,
      diagnostics,
    };
  }

  // --- Decision Gate E: Ambiguous single-camera overlap ---
  return {
    status: 'UNCERTAIN',
    reason:
      'Ball overlapped the 2D goal mouth, but too few post-entry frames or missing depth cues prevent reliable confirmation of whether it entered the net or passed outside along the camera ray.',
    confidence: 'LOW',
    spotLabel: describeGoalSpot(
      Math.max(0, Math.min(1, deepestUv.x)),
      Math.max(0, Math.min(1, deepestUv.y))
    ),
    crossingFrame: traj[deepestIdx].frameIndex,
    crossingXY: traj[deepestIdx].center,
    crossingUV: deepestUv,
    entryMode: 'ambiguous_overlap',
    limitations,
    diagnostics,
  };
}
