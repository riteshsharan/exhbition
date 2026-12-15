/// <reference types="node" />
import assert from 'node:assert/strict';
import { test } from 'vitest';
import type { BallDetection, BallSeed, Point2D } from '../types/analysis';
import {
  GOAL_MONOCULAR_LIMITATION,
  buildGoalCalibrationFromPoints,
  detectGoalCrossing,
  getCanonicalQuadPx,
  getGoalGeometrySummary,
  goalUvToPx,
  pxToGoalUv,
} from './goalDetector';

const W = 1280;
const H = 720;

const P1_BOT: Point2D = { x: 440, y: 460 };
const P1_TOP: Point2D = { x: 452, y: 270 };
const P2_BOT: Point2D = { x: 810, y: 385 };
const P2_TOP: Point2D = { x: 802, y: 270 };
const SPOT: Point2D = { x: 240, y: 560 };

const SEED: BallSeed = {
  hist: new Float32Array(12 * 8 * 8),
  radiusPx: 15,
  point: SPOT,
  frameWidth: W,
  frameHeight: H,
  method: 'test',
};

function makeDet(
  frameIndex: number,
  timestampSec: number,
  center: Point2D,
  rPx = 14,
  speedPxS = 800,
  inFlight = true
): BallDetection {
  return {
    frameIndex,
    timestampSec,
    bbox: {
      x1: center.x - rPx,
      y1: center.y - rPx,
      x2: center.x + rPx,
      y2: center.y + rPx,
    },
    center,
    confidence: 0.92,
    displacementPx: null,
    dtSec: null,
    speedPxS,
    rejectedOutlier: false,
    inFlight,
    apparentRadiusPx: rPx,
  };
}

test('stores frame-relative coordinates and normalizes click order', () => {
  const { calibration: cal1, message } = buildGoalCalibrationFromPoints(
    P1_BOT,
    P1_TOP,
    P2_BOT,
    P2_TOP,
    W,
    H,
    null,
    2.44,
    2.44
  );
  assert.ok(cal1, message);

  const { calibration: calSwapped } = buildGoalCalibrationFromPoints(
    P2_TOP,
    P2_BOT,
    P1_TOP,
    P1_BOT,
    W,
    H,
    null,
    2.44,
    2.44
  );
  assert.ok(calSwapped);
  assert.deepEqual(getCanonicalQuadPx(cal1, W, H), getCanonicalQuadPx(calSwapped, W, H));

  // Scales cleanly to 1920x1080
  const q1080 = getCanonicalQuadPx(cal1, 1920, 1080);
  assert.ok(Math.abs(q1080[0].x - P1_BOT.x * 1.5) < 1e-3);
  assert.ok(Math.abs(q1080[0].y - P1_BOT.y * 1.5) < 1e-3);

  // Rejects bowtie / crossed quad
  const { calibration: badCal } = buildGoalCalibrationFromPoints(
    P1_BOT,
    P2_TOP,
    P2_BOT,
    P1_TOP,
    W,
    H
  );
  assert.equal(badCal, null);
});

test('perspective homography accurately maps tilted unequal posts', () => {
  const { calibration: cal } = buildGoalCalibrationFromPoints(
    P1_BOT,
    P1_TOP,
    P2_BOT,
    P2_TOP,
    W,
    H,
    null,
    2.44,
    2.44
  );
  assert.ok(cal);
  const geom = getGoalGeometrySummary(cal, W, H);
  assert.ok(geom.perspectiveHeightRatio > 1.5);
  assert.notEqual(geom.post1TiltDeg, 0);
  assert.notEqual(geom.post2TiltDeg, 0);

  const corners = [P1_BOT, P1_TOP, P2_TOP, P2_BOT];
  const expected = [
    { x: 0, y: 0 },
    { x: 0, y: 1 },
    { x: 1, y: 1 },
    { x: 1, y: 0 },
  ];
  for (let i = 0; i < 4; i++) {
    const uv = pxToGoalUv(cal, corners[i], W, H);
    assert.ok(uv);
    assert.ok(Math.abs(uv.x - expected[i].x) < 1e-4);
    assert.ok(Math.abs(uv.y - expected[i].y) < 1e-4);
  }

  const centerPx = goalUvToPx(cal, { x: 0.5, y: 0.5 }, W, H);
  assert.ok(centerPx);
  const roundTrip = pxToGoalUv(cal, centerPx, W, H);
  assert.ok(roundTrip);
  assert.ok(Math.abs(roundTrip.x - 0.5) < 1e-4);
  assert.ok(Math.abs(roundTrip.y - 0.5) < 1e-4);
});

test('detects ground goal crossing with net settle and rejects 2D pass-through', () => {
  const { calibration: cal } = buildGoalCalibrationFromPoints(
    P1_BOT,
    P1_TOP,
    P2_BOT,
    P2_TOP,
    W,
    H
  );
  assert.ok(cal);

  const goalRes = detectGoalCrossing({
    detections: [
      makeDet(10, 0.3, SPOT, 15, 0, false),
      makeDet(11, 0.33, { x: 350, y: 505 }, 14, 950),
      makeDet(12, 0.37, { x: 510, y: 455 }, 13, 920),
      makeDet(13, 0.4, { x: 625, y: 380 }, 12, 700),
      makeDet(14, 0.43, { x: 645, y: 365 }, 12, 180),
      makeDet(15, 0.47, { x: 648, y: 370 }, 12, 40),
    ],
    goalCal: cal,
    frameWidth: W,
    frameHeight: H,
    ballSeedXY: SEED.point,
    ballSeedRadiusPx: SEED.radiusPx,
    ballSeedFrameSize: [SEED.frameWidth, SEED.frameHeight],
  });
  assert.equal(goalRes.status, 'GOAL');
  assert.equal(goalRes.confidence, 'HIGH');

  const wideOverlapRes = detectGoalCrossing({
    detections: [
      makeDet(10, 0.3, SPOT, 15, 0, false),
      makeDet(11, 0.33, { x: 390, y: 430 }, 16, 1200),
      makeDet(12, 0.37, goalUvToPx(cal, { x: 0.25, y: 0.45 }, W, H)!, 17, 1180),
      makeDet(13, 0.4, goalUvToPx(cal, { x: 0.75, y: 0.5 }, W, H)!, 17.5, 1160),
      makeDet(14, 0.43, goalUvToPx(cal, { x: 1.25, y: 0.55 }, W, H)!, 18, 1140),
    ],
    goalCal: cal,
    frameWidth: W,
    frameHeight: H,
    ballSeedXY: SEED.point,
    ballSeedRadiusPx: SEED.radiusPx,
    ballSeedFrameSize: [SEED.frameWidth, SEED.frameHeight],
  });
  assert.equal(wideOverlapRes.status, 'NO_GOAL');

  const overBarRes = detectGoalCrossing({
    detections: [
      makeDet(10, 0.3, SPOT, 15, 0, false),
      makeDet(11, 0.33, { x: 400, y: 420 }, 13.5, 1150),
      makeDet(12, 0.37, goalUvToPx(cal, { x: 0.5, y: 0.55 }, W, H)!, 12.5, 1120),
      makeDet(13, 0.4, goalUvToPx(cal, { x: 0.52, y: 0.9 }, W, H)!, 12, 1090),
      makeDet(14, 0.43, goalUvToPx(cal, { x: 0.55, y: 1.25 }, W, H)!, 11.5, 1060),
    ],
    goalCal: cal,
    frameWidth: W,
    frameHeight: H,
    ballSeedXY: SEED.point,
    ballSeedRadiusPx: SEED.radiusPx,
    ballSeedFrameSize: [SEED.frameWidth, SEED.frameHeight],
  });
  assert.equal(overBarRes.status, 'NO_GOAL');
  assert.equal(overBarRes.entryMode, 'over_crossbar');

  const uncertainRes = detectGoalCrossing({
    detections: [
      makeDet(10, 0.3, SPOT, 15, 0, false),
      makeDet(11, 0.33, { x: 400, y: 480 }, 14, 950),
      makeDet(12, 0.37, goalUvToPx(cal, { x: 0.5, y: 0.08 }, W, H)!, 14, 920),
    ],
    goalCal: cal,
    frameWidth: W,
    frameHeight: H,
    ballSeedXY: SEED.point,
    ballSeedRadiusPx: SEED.radiusPx,
    ballSeedFrameSize: [SEED.frameWidth, SEED.frameHeight],
  });
  assert.equal(uncertainRes.status, 'UNCERTAIN');
  assert.ok(uncertainRes.limitations.includes(GOAL_MONOCULAR_LIMITATION));
});
