import type {
  BallDetection,
  BallSeed,
  GoalCalibrationData,
  GoalDetectionResult,
  GoalNormalizedPoints,
  Point2D,
} from '../types/analysis';

export const GOAL_MONOCULAR_LIMITATION =
  'Single-camera limitation: A single tilted camera cannot uniquely resolve 3D depth along an optical ray for airborne shots. Goal detection relies on perspective homography, directed crossing, apparent ball size, and net deceleration inside the goal; fast blurred shots or high balls aligned with the crossbar ray may be reported as Uncertain.';

export type GoalQuadPx = [Point2D, Point2D, Point2D, Point2D]; // [leftBot, leftTop, rightTop, rightBot]

function cross2D(ux: number, uy: number, vx: number, vy: number): number {
  return ux * vy - uy * vx;
}

function dist(a: Point2D, b: Point2D): number {
  return Math.hypot(b.x - a.x, b.y - a.y);
}

function isConvexQuad(pts: GoalQuadPx): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = pts[i];
    const p1 = pts[(i + 1) % 4];
    const p2 = pts[(i + 2) % 4];
    const c = cross2D(p1.x - p0.x, p1.y - p0.y, p2.x - p1.x, p2.y - p1.y);
    if (Math.abs(c) <= 1e-6) return false;
    const s = c > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
  }
  return true;
}

function quadArea(pts: GoalQuadPx): number {
  let area2 = 0;
  for (let i = 0; i < 4; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % 4];
    area2 += a.x * b.y - b.x * a.y;
  }
  return Math.abs(area2) * 0.5;
}

function solveLinear8x8(aIn: number[][], bIn: number[]): number[] | null {
  const n = 8;
  const a = aIn.map((row, idx) => [...row, bIn[idx]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(a[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(a[r][col]);
      if (val > maxAbs) {
        maxAbs = val;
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
      if (Math.abs(factor) < 1e-15) continue;
      for (let c = col; c <= n; c++) {
        a[r][c] -= factor * a[col][c];
      }
    }
  }
  return a.map((row) => row[n]);
}

function solveHomography(src: GoalQuadPx, dst: GoalQuadPx): number[] | null {
  const mat: number[][] = [];
  const rhs: number[] = [];
  for (let i = 0; i < 4; i++) {
    const x = src[i].x;
    const y = src[i].y;
    const u = dst[i].x;
    const v = dst[i].y;
    mat.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    rhs.push(u);
    mat.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    rhs.push(v);
  }
  const sol = solveLinear8x8(mat, rhs);
  if (!sol) return null;
  const h = [sol[0], sol[1], sol[2], sol[3], sol[4], sol[5], sol[6], sol[7], 1];
  const det =
    h[0] * (h[4] * h[8] - h[5] * h[7]) -
    h[1] * (h[3] * h[8] - h[5] * h[6]) +
    h[2] * (h[3] * h[7] - h[4] * h[6]);
  if (Math.abs(det) < 1e-12) return null;
  return h;
}

function applyHomography(h: number[], pt: Point2D): Point2D | null {
  const x = h[0] * pt.x + h[1] * pt.y + h[2];
  const y = h[3] * pt.x + h[4] * pt.y + h[5];
  const w = h[6] * pt.x + h[7] * pt.y + h[8];
  if (Math.abs(w) < 1e-8) return null;
  return { x: x / w, y: y / w };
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
  const denom = cross2D(rx, ry, sx, sy);
  if (Math.abs(denom) < 1e-9) return null;
  const qpx = b1.x - a1.x;
  const qpy = b1.y - a1.y;
  const t = cross2D(qpx, qpy, sx, sy) / denom;
  const u = cross2D(qpx, qpy, rx, ry) / denom;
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

export function getGoalQuadPx(
  cal: GoalCalibrationData,
  frameWidth: number,
  frameHeight: number
): GoalQuadPx {
  const w = frameWidth || cal.refFrameWidth;
  const h = frameHeight || cal.refFrameHeight;
  let p1b: Point2D = { x: cal.post1BottomNorm.x * w, y: cal.post1BottomNorm.y * h };
  let p1t: Point2D = { x: cal.post1TopNorm.x * w, y: cal.post1TopNorm.y * h };
  let p2b: Point2D = { x: cal.post2BottomNorm.x * w, y: cal.post2BottomNorm.y * h };
  let p2t: Point2D = { x: cal.post2TopNorm.x * w, y: cal.post2TopNorm.y * h };

  if (p1b.y < p1t.y) [p1b, p1t] = [p1t, p1b];
  if (p2b.y < p2t.y) [p2b, p2t] = [p2t, p2b];

  const p1MidX = 0.5 * (p1b.x + p1t.x);
  const p2MidX = 0.5 * (p2b.x + p2t.x);
  return p1MidX <= p2MidX ? [p1b, p1t, p2t, p2b] : [p2b, p2t, p1t, p1b];
}

export function buildGoalCalibration(
  ptsNorm: GoalNormalizedPoints,
  frameWidth: number,
  frameHeight: number,
  goalHeightM: number | null = null
): { calibration: GoalCalibrationData | null; message: string } {
  if (!ptsNorm.p1A || !ptsNorm.p1B || !ptsNorm.p2A || !ptsNorm.p2B) {
    const done = [ptsNorm.p1A, ptsNorm.p1B, ptsNorm.p2A, ptsNorm.p2B].filter(Boolean).length;
    return {
      calibration: null,
      message: `Goalpost points selected: ${done}/4. Click both boundaries (bottom & top) of Post 1 and Post 2.`,
    };
  }
  if (frameWidth <= 0 || frameHeight <= 0) {
    return { calibration: null, message: 'Invalid camera frame dimensions.' };
  }
  if (goalHeightM !== null && (!Number.isFinite(goalHeightM) || goalHeightM <= 0)) {
    return {
      calibration: null,
      message: 'Optional goal height must be greater than 0 m (or leave blank).',
    };
  }

  const toPx = (p: Point2D): Point2D => ({ x: p.x * frameWidth, y: p.y * frameHeight });
  const a1 = toPx(ptsNorm.p1A);
  const b1 = toPx(ptsNorm.p1B);
  const a2 = toPx(ptsNorm.p2A);
  const b2 = toPx(ptsNorm.p2B);

  const [p1b, p1t] = a1.y >= b1.y ? [a1, b1] : [b1, a1];
  const [p2b, p2t] = a2.y >= b2.y ? [a2, b2] : [b2, a2];

  const p1MidX = 0.5 * (p1b.x + p1t.x);
  const p2MidX = 0.5 * (p2b.x + p2t.x);
  const quad: GoalQuadPx = p1MidX <= p2MidX ? [p1b, p1t, p2t, p2b] : [p2b, p2t, p1t, p1b];

  const [lb, lt, rt, rb] = quad;
  if (dist(lb, lt) < 12 || dist(rb, rt) < 12) {
    return {
      calibration: null,
      message: 'Each goalpost must span at least 12 pixels between bottom and top.',
    };
  }
  if (dist(lb, rb) < 12 || dist(lt, rt) < 12) {
    return {
      calibration: null,
      message: 'The two goalposts must be separated by at least 12 pixels.',
    };
  }
  if (!isConvexQuad(quad)) {
    return {
      calibration: null,
      message: 'Selected goalpost boundaries cross or collapse; adjust points to form a convex goal mouth.',
    };
  }
  if (quadArea(quad) < 200) {
    return { calibration: null, message: 'Calibrated goal area is too small.' };
  }

  const p1H = dist(p1b, p1t);
  const p2H = dist(p2b, p2t);
  const p1Tilt =
    (Math.atan2(p1t.x - p1b.x, Math.max(1e-6, p1b.y - p1t.y)) * 180) / Math.PI;
  const p2Tilt =
    (Math.atan2(p2t.x - p2b.x, Math.max(1e-6, p2b.y - p2t.y)) * 180) / Math.PI;
  const ratio = Math.max(p1H, p2H) / Math.max(1, Math.min(p1H, p2H));

  const calibration: GoalCalibrationData = {
    post1BottomNorm: { x: p1b.x / frameWidth, y: p1b.y / frameHeight },
    post1TopNorm: { x: p1t.x / frameWidth, y: p1t.y / frameHeight },
    post2BottomNorm: { x: p2b.x / frameWidth, y: p2b.y / frameHeight },
    post2TopNorm: { x: p2t.x / frameWidth, y: p2t.y / frameHeight },
    refFrameWidth: frameWidth,
    refFrameHeight: frameHeight,
    goalHeightM,
    post1HeightPx: Number(p1H.toFixed(1)),
    post2HeightPx: Number(p2H.toFixed(1)),
    perspectiveHeightRatio: Number(ratio.toFixed(3)),
    post1TiltDeg: Number(p1Tilt.toFixed(1)),
    post2TiltDeg: Number(p2Tilt.toFixed(1)),
  };

  const ghText = goalHeightM ? ` | Goal height: ${goalHeightM.toFixed(2)} m` : ' | Goal height: optional (unset)';
  return {
    calibration,
    message: `Goal calibrated (perspective-aware): Post 1=${calibration.post1HeightPx} px (tilt ${calibration.post1TiltDeg}°), Post 2=${calibration.post2HeightPx} px (tilt ${calibration.post2TiltDeg}°), ratio=${calibration.perspectiveHeightRatio}x${ghText}.`,
  };
}

export function pxToGoalUv(
  cal: GoalCalibrationData,
  pt: Point2D,
  frameWidth: number,
  frameHeight: number
): Point2D | null {
  const quad = getGoalQuadPx(cal, frameWidth, frameHeight);
  const unitDst: GoalQuadPx = [
    { x: 0, y: 0 },
    { x: 0, y: 1 },
    { x: 1, y: 1 },
    { x: 1, y: 0 },
  ];
  const h = solveHomography(quad, unitDst);
  return h ? applyHomography(h, pt) : null;
}

export function goalUvToPx(
  cal: GoalCalibrationData,
  uv: Point2D,
  frameWidth: number,
  frameHeight: number
): Point2D | null {
  const quad = getGoalQuadPx(cal, frameWidth, frameHeight);
  const unitSrc: GoalQuadPx = [
    { x: 0, y: 0 },
    { x: 0, y: 1 },
    { x: 1, y: 1 },
    { x: 1, y: 0 },
  ];
  const h = solveHomography(unitSrc, quad);
  return h ? applyHomography(h, uv) : null;
}

function pointInUnitBox(uv: Point2D, margin = 0): boolean {
  return uv.x >= -margin && uv.x <= 1 + margin && uv.y >= -margin && uv.y <= 1 + margin;
}

function interiorDepth(uv: Point2D): number {
  return Math.min(uv.x, 1 - uv.x, uv.y, 1 - uv.y);
}

function segmentEntersUnitBox(
  uv1: Point2D,
  uv2: Point2D
): { uv: Point2D; tSeg: number } | null {
  if (pointInUnitBox(uv1, 0)) return { uv: uv1, tSeg: 0 };
  const edges: Array<[Point2D, Point2D]> = [
    [{ x: 0, y: 0 }, { x: 1, y: 0 }],
    [{ x: 1, y: 0 }, { x: 1, y: 1 }],
    [{ x: 1, y: 1 }, { x: 0, y: 1 }],
    [{ x: 0, y: 1 }, { x: 0, y: 0 }],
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
  return bestPt ? { uv: bestPt, tSeg: bestT } : null;
}

function classifyExitEdge(uv2: Point2D, tol = 0.02): string | null {
  if (pointInUnitBox(uv2, tol)) return null;
  if (uv2.y > 1 + tol) return 'crossbar_top';
  if (uv2.x < -tol) return 'left_outside';
  if (uv2.x > 1 + tol) return 'right_outside';
  if (uv2.y < -tol) return 'front_kicker_side';
  return null;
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
  if (det.apparentRadiusPx && det.apparentRadiusPx > 1) {
    return det.apparentRadiusPx;
  }
  const bw = Math.max(1, det.bbox.x2 - det.bbox.x1);
  const bh = Math.max(1, det.bbox.y2 - det.bbox.y1);
  if (Math.max(bw, bh) / Math.min(bw, bh) > 1.35) {
    return 0.5 * Math.min(bw, bh);
  }
  return 0.5 * Math.sqrt(bw * bh);
}

export function detectGoalCrossing(
  detections: BallDetection[],
  goalCal: GoalCalibrationData | null | undefined,
  frameWidth: number,
  frameHeight: number,
  ballSeed?: BallSeed | null,
  ballDiameterM = 0.22
): GoalDetectionResult {
  if (!goalCal) {
    return {
      status: 'NOT_CALIBRATED',
      reason: 'Goalposts not calibrated yet.',
      confidence: 'N/A',
      spotLabel: null,
      crossingFrame: null,
      crossingPoint: null,
      crossingUv: null,
      entryMode: null,
      limitations: [GOAL_MONOCULAR_LIMITATION],
      diagnostics: {},
    };
  }

  const quad = getGoalQuadPx(goalCal, frameWidth, frameHeight);
  const unitDst: GoalQuadPx = [
    { x: 0, y: 0 },
    { x: 0, y: 1 },
    { x: 1, y: 1 },
    { x: 1, y: 0 },
  ];
  const hToUv = solveHomography(quad, unitDst);
  const hToPx = solveHomography(unitDst, quad);
  if (!hToUv || !hToPx || !isConvexQuad(quad) || quadArea(quad) < 200) {
    return {
      status: 'NOT_CALIBRATED',
      reason: 'Goalpost calibration geometry is invalid.',
      confidence: 'N/A',
      spotLabel: null,
      crossingFrame: null,
      crossingPoint: null,
      crossingUv: null,
      entryMode: null,
      limitations: [GOAL_MONOCULAR_LIMITATION],
      diagnostics: {},
    };
  }

  const limitations: string[] = [GOAL_MONOCULAR_LIMITATION];
  if (goalCal.goalHeightM === null) {
    limitations.push(
      'Goal physical height not provided — apparent ball-size depth validation uses relative spot size only.'
    );
  }
  if (goalCal.perspectiveHeightRatio >= 1.35) {
    limitations.push(
      `Strong perspective skew between posts (height ratio ${goalCal.perspectiveHeightRatio.toFixed(2)}x); spatial resolution near the smaller far post is lower.`
    );
  }

  const valid = [...detections]
    .filter((d) => !d.rejectedOutlier)
    .sort((a, b) => a.frameIndex - b.frameIndex);

  const hasExplicitFlight = valid.some((d) => d.inFlight === true);
  const flight = hasExplicitFlight ? valid.filter((d) => d.inFlight) : valid;

  if (!flight.length) {
    return {
      status: 'NO_GOAL',
      reason: 'No kick launch / in-flight ball movement detected.',
      confidence: 'MEDIUM',
      spotLabel: null,
      crossingFrame: null,
      crossingPoint: null,
      crossingUv: null,
      entryMode: 'no_flight',
      limitations,
      diagnostics: { inFlightFrames: 0 },
    };
  }

  const firstFlyIdx = flight[0].frameIndex;
  const preDets = valid.filter((d) => !d.inFlight && d.frameIndex < firstFlyIdx);
  const traj = (preDets.length ? [preDets[preDets.length - 1]] : []).concat(flight);

  if (traj.length < 2) {
    return {
      status: 'UNCERTAIN',
      reason: 'Insufficient in-flight ball frames to evaluate goal crossing.',
      confidence: 'LOW',
      spotLabel: null,
      crossingFrame: null,
      crossingPoint: null,
      crossingUv: null,
      entryMode: 'insufficient_frames',
      limitations: [...limitations, 'Only 1 in-flight detection recorded.'],
      diagnostics: { inFlightFrames: flight.length },
    };
  }

  const [leftBot, , , rightBot] = quad;
  let spotPt: Point2D = traj[0].center;
  if (ballSeed) {
    const sx = ballSeed.frameWidth ? frameWidth / ballSeed.frameWidth : 1;
    const sy = ballSeed.frameHeight ? frameHeight / ballSeed.frameHeight : 1;
    spotPt = { x: ballSeed.point.x * sx, y: ballSeed.point.y * sy };
  }

  const spotUv = applyHomography(hToUv, spotPt);
  if (spotUv && pointInUnitBox(spotUv, 0) && interiorDepth(spotUv) > 0.08) {
    limitations.push(
      'Ball starting spot appears inside the 2D goal mouth quad; ground-line direction cues may be degraded.'
    );
  }

  const baseVec = { x: rightBot.x - leftBot.x, y: rightBot.y - leftBot.y };
  const baseLen = Math.max(1e-6, Math.hypot(baseVec.x, baseVec.y));
  const cSpot = cross2D(baseVec.x, baseVec.y, spotPt.x - leftBot.x, spotPt.y - leftBot.y);
  const kickerSign = cSpot >= 0 ? 1 : -1;

  const groundSignedDist = (pt: Point2D) =>
    kickerSign *
    (cross2D(baseVec.x, baseVec.y, pt.x - leftBot.x, pt.y - leftBot.y) / baseLen);

  const uvs = traj.map((d) => applyHomography(hToUv, d.center));
  const sds = traj.map((d) => groundSignedDist(d.center));
  const radii = traj.map(apparentRadiusFromDet);
  const speeds = traj.map((d, i) => {
    if (d.speedPxS !== null) return d.speedPxS;
    if (i > 0) {
      const dt = Math.max(1e-4, d.timestampSec - traj[i - 1].timestampSec);
      return dist(traj[i - 1].center, d.center) / dt;
    }
    return 0;
  });

  const rSpot =
    ballSeed && ballSeed.radiusPx > 1 ? ballSeed.radiusPx : radii[0];

  // 1. Ground goal-line crossing check
  let groundCrossIdx: number | null = null;
  let groundCrossU: number | null = null;
  let groundCrossPt: Point2D | null = null;
  for (let i = 1; i < traj.length; i++) {
    if (sds[i - 1] > 0 && sds[i] <= 0) {
      const denom = sds[i - 1] - sds[i];
      const frac = Math.max(0, Math.min(1, sds[i - 1] / Math.max(1e-6, denom)));
      const ix = traj[i - 1].center.x + frac * (traj[i].center.x - traj[i - 1].center.x);
      const iy = traj[i - 1].center.y + frac * (traj[i].center.y - traj[i - 1].center.y);
      const crossUv = applyHomography(hToUv, { x: ix, y: iy });
      const uVal = crossUv
        ? crossUv.x
        : ((ix - leftBot.x) * baseVec.x + (iy - leftBot.y) * baseVec.y) /
          (baseLen * baseLen);
      groundCrossIdx = i;
      groundCrossU = uVal;
      groundCrossPt = { x: ix, y: iy };
      break;
    }
  }

  // 2. Scan for 2D quad entries
  let entryIdx: number | null = null;
  let entryUv: Point2D | null = null;
  let entryPt: Point2D | null = null;
  for (let i = 1; i < traj.length; i++) {
    const uvPrev = uvs[i - 1];
    const uvCurr = uvs[i];
    if (!uvPrev || !uvCurr) continue;
    const hit = segmentEntersUnitBox(uvPrev, uvCurr);
    if (hit) {
      entryIdx = i;
      entryUv = hit.uv;
      entryPt = {
        x: traj[i - 1].center.x + hit.tSeg * (traj[i].center.x - traj[i - 1].center.x),
        y: traj[i - 1].center.y + hit.tSeg * (traj[i].center.y - traj[i - 1].center.y),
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
        crossingPoint: groundCrossPt,
        crossingUv: { x: groundCrossU, y: 0 },
        entryMode: 'outside_posts',
        limitations,
        diagnostics: { groundCrossU: Number(groundCrossU.toFixed(3)) },
      };
    }
    return {
      status: 'NO_GOAL',
      reason: 'Ball trajectory stayed outside the calibrated goalpost boundaries.',
      confidence: 'HIGH',
      spotLabel: null,
      crossingFrame: null,
      crossingPoint: null,
      crossingUv: null,
      entryMode: 'no_overlap',
      limitations,
      diagnostics: { inFlightFrames: flight.length },
    };
  }

  const insideUvs: Point2D[] = [];
  let maxDepth = interiorDepth(entryUv);
  let deepestUv = entryUv;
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
    } else if (j === entryIdx) {
      const ext = classifyExitEdge(uvJ, 0.02);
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
        exitEdge = ext;
        exitIdx = j;
        break;
      }
    } else {
      const ext = classifyExitEdge(uvJ, 0.02);
      if (ext) {
        exitEdge = ext;
        exitIdx = j;
        break;
      }
    }
  }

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
      if (rExpectedGoal > 1) sizeRatioGoal = rAtEntry / rExpectedGoal;
    }
  }

  const sizeRatioSpot = rAtEntry / Math.max(1, rSpot);
  const preEntrySpeeds = speeds.slice(0, entryIdx + 1).filter((s) => s > 1);
  const vEntry = preEntrySpeeds.length
    ? Math.max(...preEntrySpeeds.slice(-2))
    : speeds[entryIdx];
  const postSpeeds = speeds.slice(entryIdx + 1);
  const minPostSpeed = postSpeeds.length ? Math.min(...postSpeeds) : vEntry;

  const deceleratedInNet =
    postSpeeds.length >= 1 &&
    maxDepth >= 0.05 &&
    vEntry > 20 &&
    (minPostSpeed <= 0.45 * vEntry || minPostSpeed < 60);

  let reboundedInsideNet = false;
  if (traj.length >= entryIdx + 3) {
    const vinX = traj[entryIdx].center.x - traj[entryIdx - 1].center.x;
    const vinY = traj[entryIdx].center.y - traj[entryIdx - 1].center.y;
    const inNorm = Math.hypot(vinX, vinY);
    if (inNorm > 1e-3) {
      for (let j = entryIdx + 1; j < traj.length; j++) {
        const dx = traj[j].center.x - traj[j - 1].center.x;
        const dy = traj[j].center.y - traj[j - 1].center.y;
        const dot = (dx * vinX + dy * vinY) / inNorm;
        if (dot < -3 && maxDepth >= 0.08) {
          reboundedInsideNet = true;
          break;
        }
      }
    }
  }

  const lastUv = uvs[uvs.length - 1];
  const endedInsideGoal =
    Boolean(lastUv && pointInUnitBox(lastUv, 0)) &&
    maxDepth >= 0.06 &&
    insideUvs.length >= 2 &&
    exitEdge === null;

  const netCaptured = deceleratedInNet || reboundedInsideNet || endedInsideGoal;

  const diagnostics: Record<string, string | number | boolean | null | number[]> = {
    entryUv: [Number(entryUv.x.toFixed(3)), Number(entryUv.y.toFixed(3))],
    deepestUv: [Number(deepestUv.x.toFixed(3)), Number(deepestUv.y.toFixed(3))],
    maxInteriorDepth: Number(maxDepth.toFixed(3)),
    groundCrossU: groundCrossU !== null ? Number(groundCrossU.toFixed(3)) : null,
    exitEdge,
    vEntryPxS: Number(vEntry.toFixed(1)),
    minPostSpeedPxS: Number(minPostSpeed.toFixed(1)),
    netCaptured,
    sizeRatioVsSpot: Number(sizeRatioSpot.toFixed(2)),
    sizeRatioVsGoalPlane: sizeRatioGoal !== null ? Number(sizeRatioGoal.toFixed(2)) : null,
    rExpectedGoalPx: rExpectedGoal !== null ? Number(rExpectedGoal.toFixed(1)) : null,
    rMeasuredPx: Number(rAtEntry.toFixed(1)),
  };

  if (maxDepth < 0.035 && exitEdge !== null) {
    return {
      status: 'NO_GOAL',
      reason: 'Ball only grazed the 2D goalpost/crossbar boundary without entering the goal interior.',
      confidence: 'HIGH',
      spotLabel: null,
      crossingFrame: traj[entryIdx].frameIndex,
      crossingPoint: entryPt,
      crossingUv: entryUv,
      entryMode: 'boundary_graze',
      limitations,
      diagnostics,
    };
  }

  if (sizeRatioGoal !== null) {
    if (sizeRatioGoal > 1.75) {
      return {
        status: 'NO_GOAL',
        reason: `Ball overlapped the 2D goal region, but its apparent size (${rAtEntry.toFixed(1)} px vs expected ${rExpectedGoal!.toFixed(1)} px) indicates it passed in front of the goal.`,
        confidence: 'MEDIUM',
        spotLabel: null,
        crossingFrame: traj[entryIdx].frameIndex,
        crossingPoint: entryPt,
        crossingUv: entryUv,
        entryMode: '2d_overlap_in_front',
        limitations,
        diagnostics,
      };
    }
    if (sizeRatioGoal < 0.45) {
      return {
        status: 'NO_GOAL',
        reason: `Ball overlapped the 2D goal region, but its apparent size (${rAtEntry.toFixed(1)} px vs expected ${rExpectedGoal!.toFixed(1)} px) indicates it passed well behind the goal.`,
        confidence: 'MEDIUM',
        spotLabel: null,
        crossingFrame: traj[entryIdx].frameIndex,
        crossingPoint: entryPt,
        crossingUv: entryUv,
        entryMode: '2d_overlap_behind',
        limitations,
        diagnostics,
      };
    }
  } else if (sizeRatioSpot > 1.85 && !netCaptured) {
    return {
      status: 'NO_GOAL',
      reason: 'Ball grew dramatically larger than at the spot without net capture (passed wide toward camera).',
      confidence: 'MEDIUM',
      spotLabel: null,
      crossingFrame: traj[entryIdx].frameIndex,
      crossingPoint: entryPt,
      crossingUv: entryUv,
      entryMode: '2d_overlap_in_front',
      limitations,
      diagnostics,
    };
  }

  if (exitEdge !== null && !netCaptured) {
    if (exitEdge === 'crossbar_top') {
      return {
        status: 'NO_GOAL',
        reason: 'Ball passed over the crossbar (2D overlap during upward flight, no net capture).',
        confidence: 'HIGH',
        spotLabel: null,
        crossingFrame: exitIdx !== null ? traj[exitIdx].frameIndex : traj[entryIdx].frameIndex,
        crossingPoint: entryPt,
        crossingUv: deepestUv,
        entryMode: 'over_crossbar',
        limitations,
        diagnostics,
      };
    }
    if (exitEdge === 'front_kicker_side') {
      return {
        status: 'NO_GOAL',
        reason: 'Ball bounced back toward the kicker without entering/settling inside the goal.',
        confidence: 'MEDIUM',
        spotLabel: null,
        crossingFrame: traj[entryIdx].frameIndex,
        crossingPoint: entryPt,
        crossingUv: deepestUv,
        entryMode: 'rebound_out',
        limitations,
        diagnostics,
      };
    }
    return {
      status: 'NO_GOAL',
      reason: 'Ball overlapped and exited the side of the 2D goal quad at speed without net deceleration (likely passed wide outside the goal plane).',
      confidence: 'MEDIUM',
      spotLabel: null,
      crossingFrame: exitIdx !== null ? traj[exitIdx].frameIndex : traj[entryIdx].frameIndex,
      crossingPoint: entryPt,
      crossingUv: deepestUv,
      entryMode: `pass_through_${exitEdge}`,
      limitations,
      diagnostics,
    };
  }

  const groundValid =
    groundCrossIdx !== null &&
    groundCrossU !== null &&
    groundCrossU >= 0.03 &&
    groundCrossU <= 0.97 &&
    deepestUv.y <= 0.96;

  if (
    groundValid &&
    (netCaptured ||
      (insideUvs.length >= 2 && sds[sds.length - 1] <= 0 && deepestUv.y <= 0.35))
  ) {
    const spotUvPt: Point2D = {
      x: Math.max(0, Math.min(1, groundCrossU!)),
      y: Math.max(0, Math.min(1, deepestUv.y)),
    };
    return {
      status: 'GOAL',
      reason: 'Ball crossed the calibrated ground goal line between both posts and remained/settled inside the goal.',
      confidence: netCaptured ? 'HIGH' : 'MEDIUM',
      spotLabel: describeGoalSpot(spotUvPt.x, spotUvPt.y),
      crossingFrame: traj[groundCrossIdx!].frameIndex,
      crossingPoint: groundCrossPt,
      crossingUv: spotUvPt,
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
    return {
      status: 'GOAL',
      reason: 'Ball entered the perspective-calibrated goal mouth interior and showed net capture (deceleration/rebound/occlusion inside goal).',
      confidence: deceleratedInNet || reboundedInsideNet ? 'HIGH' : 'MEDIUM',
      spotLabel: describeGoalSpot(spotUvPt.x, spotUvPt.y),
      crossingFrame: traj[deepestIdx].frameIndex,
      crossingPoint: traj[deepestIdx].center,
      crossingUv: spotUvPt,
      entryMode: 'interior_net_capture',
      limitations,
      diagnostics,
    };
  }

  return {
    status: 'UNCERTAIN',
    reason: 'Ball overlapped the 2D goal mouth, but too few post-entry frames or missing depth cues prevent reliable confirmation of whether it entered the net or passed outside along the camera ray.',
    confidence: 'LOW',
    spotLabel: describeGoalSpot(
      Math.max(0, Math.min(1, deepestUv.x)),
      Math.max(0, Math.min(1, deepestUv.y))
    ),
    crossingFrame: traj[deepestIdx].frameIndex,
    crossingPoint: traj[deepestIdx].center,
    crossingUv: deepestUv,
    entryMode: 'ambiguous_overlap',
    limitations,
    diagnostics,
  };
}
