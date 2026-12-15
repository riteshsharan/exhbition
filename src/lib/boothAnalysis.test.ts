import assert from 'node:assert/strict';
import { describe, test } from 'vitest';
import {
  BOOTH_CONFIG,
  computeRankToday,
  computeScoreBreakdown,
  describeGoalSpot,
  evaluateTwoPostKick,
  getRankTitle,
  getSpeedWord,
  selectResultTip,
} from './boothAnalysis';

describe('boothAnalysis', () => {
  test('reference scores match penalty_booth.py exactly', () => {
    assert.equal(computeScoreBreakdown('GOAL', 20, 0.5).score, 47);
    assert.equal(computeScoreBreakdown('GOAL', 40, 0.9).score, 73);
    assert.equal(computeScoreBreakdown('GOAL', 70, 0.95).score, 87);
    assert.equal(computeScoreBreakdown('WIDE', 60, -0.1).score, 40);
    assert.equal(computeScoreBreakdown('MISS', 60, null).score, 19);
  });

  test('score breakdown sub-scores', () => {
    const bdGoal = computeScoreBreakdown('GOAL', 70, 0.95);
    assert.deepEqual(bdGoal, { score: 87, outcome: 100, power: 69, accuracy: 94 });
    const bdMiss = computeScoreBreakdown('MISS', 60, null);
    assert.deepEqual(bdMiss, { score: 19, outcome: 0, power: 56, accuracy: 0 });
  });

  test('speed bands', () => {
    assert.equal(getSpeedWord(0), 'Gentle');
    assert.equal(getSpeedWord(34.9), 'Gentle');
    assert.equal(getSpeedWord(35), 'Solid');
    assert.equal(getSpeedWord(54.9), 'Solid');
    assert.equal(getSpeedWord(55), 'Powerful');
    assert.equal(getSpeedWord(74.9), 'Powerful');
    assert.equal(getSpeedWord(75), 'Rocket');
    assert.equal(getSpeedWord(105), 'Rocket');
  });

  test('rank titles per outcome', () => {
    assert.equal(getRankTitle(92, 'GOAL'), 'LEGEND');
    assert.equal(getRankTitle(80, 'GOAL'), 'STRIKER');
    assert.equal(getRankTitle(60, 'GOAL'), 'RISING STAR');
    assert.equal(getRankTitle(40, 'GOAL'), 'WEEKEND PLAYER');
    assert.equal(getRankTitle(20, 'GOAL'), 'KEEP PRACTISING');
    assert.equal(getRankTitle(80), 'STRIKER');
    assert.equal(getRankTitle(75, 'WIDE'), 'SO CLOSE');
    assert.equal(getRankTitle(19, 'MISS'), 'TRY AGAIN');
  });

  test('placement labels strictly Left corner / Centre / Right corner', () => {
    assert.equal(describeGoalSpot(0.15), 'Left corner');
    assert.equal(describeGoalSpot(0.5), 'Centre');
    assert.equal(describeGoalSpot(0.85), 'Right corner');
  });

  test('all 5 coaching tip rules + Power tie-break', () => {
    assert.equal(selectResultTip('WIDE', 80, 30), BOOTH_CONFIG.RESULT_TIPS.WIDE);
    assert.equal(selectResultTip('MISS', 80, 0), BOOTH_CONFIG.RESULT_TIPS.MISS);
    assert.equal(selectResultTip('GOAL', 80, 80), BOOTH_CONFIG.RESULT_TIPS.GOAL_HIGH);
    assert.equal(selectResultTip('GOAL', 50, 80), BOOTH_CONFIG.RESULT_TIPS.GOAL_POWER);
    assert.equal(selectResultTip('GOAL', 65, 65), BOOTH_CONFIG.RESULT_TIPS.GOAL_POWER);
    assert.equal(selectResultTip('GOAL', 80, 55), BOOTH_CONFIG.RESULT_TIPS.GOAL_ACCURACY);
  });

  test('daily rank calculation', () => {
    assert.deepEqual(computeRankToday(80, [50, 90, 80, 65]), {
      rank: 2,
      total: 4,
      text: '#2 of 4 today',
    });
    assert.deepEqual(computeRankToday(80, []), {
      rank: 1,
      total: 1,
      text: '#1 of 1 today',
    });
  });

  test('two-post crossing never emits OVER (even on steep side-camera segment)', () => {
    const goalLine = {
      leftPostNorm: { x: 0.75, y: 0.2 },
      rightPostNorm: { x: 0.78, y: 0.8 },
      goalWidthM: 2.0,
      refFrameSize: [1000, 1000] as [number, number],
    };
    const resGoal = evaluateTwoPostKick({
      detections: [
        {
          frameIndex: 0,
          timestampSec: 0,
          bbox: { x1: 290, y1: 490, x2: 310, y2: 510 },
          center: { x: 300, y: 500 },
          confidence: 1,
          displacementPx: null,
          dtSec: null,
          speedPxS: null,
          rejectedOutlier: false,
        },
        {
          frameIndex: 1,
          timestampSec: 0.033,
          bbox: { x1: 890, y1: 290, x2: 910, y2: 310 },
          center: { x: 900, y: 300 },
          confidence: 1,
          displacementPx: 632,
          dtSec: 0.033,
          speedPxS: 19000,
          rejectedOutlier: false,
        },
      ],
      goalLine,
      frameWidth: 1000,
      frameHeight: 1000,
      ballSeedXY: { x: 300, y: 500 },
      ballSeedFrameSize: [1000, 1000],
      peakSpeedKmh: 62,
      todayScores: [70, 85],
    });
    assert.equal(resGoal.verdict, 'GOAL');
    assert.equal(resGoal.detailLabel, 'Left corner');
    assert.equal(resGoal.speedWord, 'Powerful');
    assert.equal(resGoal.rankTodayText, '#2 of 3 today');

    const resWide = evaluateTwoPostKick({
      detections: [
        {
          frameIndex: 0,
          timestampSec: 0,
          bbox: { x1: 290, y1: 490, x2: 310, y2: 510 },
          center: { x: 300, y: 500 },
          confidence: 1,
          displacementPx: null,
          dtSec: null,
          speedPxS: null,
          rejectedOutlier: false,
        },
        {
          frameIndex: 1,
          timestampSec: 0.033,
          bbox: { x1: 890, y1: 40, x2: 910, y2: 60 },
          center: { x: 900, y: 50 },
          confidence: 1,
          displacementPx: 750,
          dtSec: 0.033,
          speedPxS: 22000,
          rejectedOutlier: false,
        },
      ],
      goalLine,
      frameWidth: 1000,
      frameHeight: 1000,
      ballSeedXY: { x: 300, y: 500 },
      ballSeedFrameSize: [1000, 1000],
      peakSpeedKmh: 60,
      todayScores: [70, 85],
    });
    assert.equal(resWide.verdict, 'WIDE');
    assert.equal(resWide.rankTitle, 'SO CLOSE');
    assert.equal(resWide.rankTodayText, null);
  });
});
