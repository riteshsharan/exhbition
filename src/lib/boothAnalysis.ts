/**
 * Two-post penalty booth analysis engine.
 *
 * Exact TypeScript counterpart of `python_prototype/penalty_booth.py` so the
 * browser Analyser UI matches the standalone Python booth on:
 * - Two-post goal line (left post -> right post at the same height)
 * - Visitor-facing outcomes strictly GOAL, WIDE, and MISS (never OVER)
 * - GOAL placement wording strictly Left corner / Centre / Right corner
 * - Score breakdown (Result / Power / Placement 0-100) + unchanged 0-100 score
 * - Speed-band words (Gentle / Solid / Powerful / Rocket)
 * - Outcome-based rank titles (GOAL bands, WIDE -> SO CLOSE, MISS -> TRY AGAIN)
 * - 5-case coaching tip selection (with Power tie-break)
 * - Optional "#N of M today" daily rank (GOAL results only)
 */

import type {
  BallDetection,
  BoothResultAnalysis,
  BoothScoreBreakdown,
  BoothVerdict,
  Point2D,
  TwoPostGoalLine,
} from '../types/analysis';

export const BOOTH_CONFIG = {
  GOAL_LEFT_CORNER_MAX_T: 0.3,
  GOAL_RIGHT_CORNER_MIN_T: 0.7,
  SCORE_POWER_MIN_KMH: 15.0,
  SCORE_POWER_MAX_KMH: 95.0,
  SCORE_OUTCOME_GOAL: 100.0,
  SCORE_OUTCOME_WIDE: 30.0,
  SCORE_OUTCOME_MISS: 0.0,
  SCORE_ACCURACY_CENTRE_MIN: 35.0,
  SCORE_ACCURACY_CORNER_MAX: 100.0,
  SCORE_ACCURACY_CLOSE_MAX: 40.0,
  SCORE_MISS_MAX_FINAL: 39,
  SPEED_BANDS: [
    { upperExclusive: 35.0, word: 'Gentle' },
    { upperExclusive: 55.0, word: 'Solid' },
    { upperExclusive: 75.0, word: 'Powerful' },
  ] as const,
  SPEED_BAND_TOP_WORD: 'Rocket',
  TITLE_WIDE: 'SO CLOSE',
  TITLE_MISS: 'TRY AGAIN',
  TIP_HIGH_SCORE_THRESHOLD: 75.0,
  RESULT_TIPS: {
    WIDE: 'Point your standing foot at your target and keep your head still.',
    MISS: 'Try again: pick your corner before the run-up and aim inside the posts.',
    GOAL_HIGH: 'Now go for the very corner for the maximum score.',
    GOAL_POWER: 'Strike through the middle of the ball and follow through.',
    GOAL_ACCURACY: 'Aim for the corners. The keeper covers the middle.',
  } as const,
  SHOW_RANK_TODAY_DEFAULT: false,
} as const;

const DAILY_SCORES_STORAGE_KEY = 'penalty_booth_today_scores_v1';

function cross2d(ax: number, ay: number, bx: number, by: number): number {
  return ax * by - ay * bx;
}

export function describeGoalSpot(t: number): 'Left corner' | 'Centre' | 'Right corner' {
  if (t <= BOOTH_CONFIG.GOAL_LEFT_CORNER_MAX_T) return 'Left corner';
  if (t >= BOOTH_CONFIG.GOAL_RIGHT_CORNER_MIN_T) return 'Right corner';
  return 'Centre';
}

export function getSpeedWord(speedKmh: number): string {
  const s = Math.max(0, speedKmh);
  for (const band of BOOTH_CONFIG.SPEED_BANDS) {
    if (s < band.upperExclusive) return band.word;
  }
  return BOOTH_CONFIG.SPEED_BAND_TOP_WORD;
}

export function getRankTitle(score: number, verdict?: BoothVerdict | null): string {
  if (verdict === 'WIDE') return BOOTH_CONFIG.TITLE_WIDE;
  if (verdict === 'MISS') return BOOTH_CONFIG.TITLE_MISS;
  if (score >= 90) return 'WORLD CLASS';
  if (score >= 80) return 'TOP BINS';
  if (score >= 65) return 'CLINICAL FINISH';
  if (score >= 50) return 'CLEAN STRIKE';
  return 'IN THE NET';
}

export function computeScoreBreakdown(
  verdict: BoothVerdict,
  speedKmh: number,
  tAlongLine: number | null
): BoothScoreBreakdown {
  const outcomeRaw =
    verdict === 'GOAL'
      ? BOOTH_CONFIG.SCORE_OUTCOME_GOAL
      : verdict === 'WIDE'
        ? BOOTH_CONFIG.SCORE_OUTCOME_WIDE
        : BOOTH_CONFIG.SCORE_OUTCOME_MISS;

  const pMin = BOOTH_CONFIG.SCORE_POWER_MIN_KMH;
  const pMax = Math.max(pMin + 1, BOOTH_CONFIG.SCORE_POWER_MAX_KMH);
  const powerRaw = Math.max(
    0,
    Math.min(100, ((speedKmh - pMin) / (pMax - pMin)) * 100)
  );

  let accuracyRaw = 0;
  if (verdict === 'GOAL' && tAlongLine !== null) {
    const tClamped = Math.max(0, Math.min(1, tAlongLine));
    const cornerDist = Math.abs(tClamped - 0.5) * 2;
    accuracyRaw =
      BOOTH_CONFIG.SCORE_ACCURACY_CENTRE_MIN +
      (BOOTH_CONFIG.SCORE_ACCURACY_CORNER_MAX -
        BOOTH_CONFIG.SCORE_ACCURACY_CENTRE_MIN) *
        cornerDist;
  } else if (verdict === 'WIDE' && tAlongLine !== null) {
    const distPast = tAlongLine > 1 ? Math.max(0, tAlongLine - 1) : Math.max(0, -tAlongLine);
    accuracyRaw =
      BOOTH_CONFIG.SCORE_ACCURACY_CLOSE_MAX *
      Math.max(0, 1 - Math.min(1, distPast / 0.6));
  }

  let finalScore = Math.max(
    0,
    Math.min(100, Math.round((outcomeRaw + powerRaw + accuracyRaw) / 3))
  );
  if (verdict === 'MISS') {
    finalScore = Math.min(finalScore, BOOTH_CONFIG.SCORE_MISS_MAX_FINAL);
  }

  return {
    score: finalScore,
    outcome: Math.max(0, Math.min(100, Math.round(outcomeRaw))),
    power: Math.max(0, Math.min(100, Math.round(powerRaw))),
    accuracy: Math.max(0, Math.min(100, Math.round(accuracyRaw))),
  };
}

export function selectResultTip(
  verdict: BoothVerdict,
  powerScore: number,
  accuracyScore: number
): string {
  if (verdict === 'WIDE') return BOOTH_CONFIG.RESULT_TIPS.WIDE;
  if (verdict === 'MISS') return BOOTH_CONFIG.RESULT_TIPS.MISS;
  const highThresh = BOOTH_CONFIG.TIP_HIGH_SCORE_THRESHOLD;
  if (powerScore >= highThresh && accuracyScore >= highThresh) {
    return BOOTH_CONFIG.RESULT_TIPS.GOAL_HIGH;
  }
  if (powerScore <= accuracyScore) {
    return BOOTH_CONFIG.RESULT_TIPS.GOAL_POWER;
  }
  return BOOTH_CONFIG.RESULT_TIPS.GOAL_ACCURACY;
}

export function computeRankToday(
  score: number,
  todayScores: readonly number[]
): { rank: number; total: number; text: string } {
  if (!todayScores.length) {
    return { rank: 1, total: 1, text: '#1 of 1 today' };
  }
  const higher = todayScores.filter((s) => s > score).length;
  const rank = higher + 1;
  const total = todayScores.length;
  return { rank, total, text: `#${rank} of ${total} today` };
}

function getLocalDateStamp(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, '0');
  const d = String(now.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

export function loadTodayBoothScores(): number[] {
  try {
    const raw = window.localStorage.getItem(DAILY_SCORES_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as { date?: string; scores?: unknown };
    if (parsed.date !== getLocalDateStamp() || !Array.isArray(parsed.scores)) {
      return [];
    }
    return parsed.scores.filter(
      (n): n is number => typeof n === 'number' && Number.isFinite(n)
    );
  } catch {
    return [];
  }
}

export function appendTodayBoothScore(score: number): number[] {
  const current = loadTodayBoothScores();
  const updated = [...current, Math.max(0, Math.min(100, Math.round(score)))];
  try {
    window.localStorage.setItem(
      DAILY_SCORES_STORAGE_KEY,
      JSON.stringify({ date: getLocalDateStamp(), scores: updated })
    );
  } catch {
    // Ignore storage quota or sandbox restrictions
  }
  return updated;
}

export function getGoalLinePointsPx(
  goalLine: TwoPostGoalLine,
  frameWidth: number,
  frameHeight: number
): { leftPost: Point2D; rightPost: Point2D; lengthPx: number; pixelToMetreRatio: number } {
  const leftPost: Point2D = {
    x: goalLine.leftPostNorm.x * frameWidth,
    y: goalLine.leftPostNorm.y * frameHeight,
  };
  const rightPost: Point2D = {
    x: goalLine.rightPostNorm.x * frameWidth,
    y: goalLine.rightPostNorm.y * frameHeight,
  };
  const lengthPx = Math.max(1, Math.hypot(rightPost.x - leftPost.x, rightPost.y - leftPost.y));
  return {
    leftPost,
    rightPost,
    lengthPx,
    pixelToMetreRatio: goalLine.goalWidthM / lengthPx,
  };
}

/**
 * Evaluate a recorded ball trajectory against the two-post goal line
 * (left post -> right post, forced horizontal two-post mode).
 * Returns strictly GOAL, WIDE, or MISS — never OVER.
 */
export function evaluateTwoPostKick(options: {
  detections: readonly BallDetection[];
  goalLine: TwoPostGoalLine;
  frameWidth: number;
  frameHeight: number;
  ballSeedXY?: Point2D | null;
  ballSeedFrameSize?: [number, number] | null;
  peakSpeedKmh: number;
  todayScores?: readonly number[];
}): BoothResultAnalysis {
  const {
    detections,
    goalLine,
    frameWidth,
    frameHeight,
    ballSeedXY = null,
    ballSeedFrameSize = null,
    peakSpeedKmh,
    todayScores = [],
  } = options;

  const { leftPost: A, rightPost: B } = getGoalLinePointsPx(
    goalLine,
    frameWidth,
    frameHeight
  );
  const gx = B.x - A.x;
  const gy = B.y - A.y;

  const ordered = [...detections]
    .filter((d) => !d.rejectedOutlier)
    .sort((a, b) => a.frameIndex - b.frameIndex);

  let startPt: Point2D | null = null;
  if (ballSeedXY) {
    const sx =
      ballSeedFrameSize && ballSeedFrameSize[0] > 0
        ? frameWidth / ballSeedFrameSize[0]
        : 1;
    const sy =
      ballSeedFrameSize && ballSeedFrameSize[1] > 0
        ? frameHeight / ballSeedFrameSize[1]
        : 1;
    startPt = { x: ballSeedXY.x * sx, y: ballSeedXY.y * sy };
  } else if (ordered.length > 0) {
    startPt = ordered[0].center;
  }

  let kickerSideSign = 1;
  if (startPt) {
    const side = cross2d(gx, gy, startPt.x - A.x, startPt.y - A.y);
    kickerSideSign = side >= 0 ? 1 : -1;
  }

  let verdict: BoothVerdict = 'MISS';
  let detailLabel = 'No goal crossing';
  let tAlongLine: number | null = null;
  let crossingXY: Point2D | null = null;
  let crossingFrame: number | null = null;

  for (let i = 1; i < ordered.length; i++) {
    const p1 = ordered[i - 1].center;
    const p2 = ordered[i].center;
    const d1 = cross2d(gx, gy, p1.x - A.x, p1.y - A.y) * kickerSideSign;
    const d2 = cross2d(gx, gy, p2.x - A.x, p2.y - A.y) * kickerSideSign;

    // Require forward crossing from kicker side (>0) across/onto line (<=0)
    if (d1 > 0 && d2 <= 0) {
      const denom = cross2d(p2.x - p1.x, p2.y - p1.y, gx, gy);
      if (Math.abs(denom) < 1e-9) continue;
      const qpX = A.x - p1.x;
      const qpY = A.y - p1.y;
      const s = cross2d(qpX, qpY, gx, gy) / denom;
      const t = cross2d(qpX, qpY, p2.x - p1.x, p2.y - p1.y) / denom;
      if (s < -1e-6 || s > 1 + 1e-6) continue;

      const sClamped = Math.max(0, Math.min(1, s));
      crossingXY = {
        x: p1.x + sClamped * (p2.x - p1.x),
        y: p1.y + sClamped * (p2.y - p1.y),
      };
      crossingFrame = ordered[i].frameIndex;
      tAlongLine = t;

      if (t >= 0 && t <= 1) {
        verdict = 'GOAL';
        detailLabel = describeGoalSpot(t);
      } else {
        verdict = 'WIDE';
        detailLabel = 'Wide of post';
      }
      break;
    }
  }

  const speedKmh = Math.max(0, peakSpeedKmh);
  const breakdown = computeScoreBreakdown(verdict, speedKmh, tAlongLine);
  const speedWord = getSpeedWord(speedKmh);
  const rankTitle = getRankTitle(breakdown.score, verdict);
  const tipLine = selectResultTip(verdict, breakdown.power, breakdown.accuracy);
  const rankInfo =
    verdict === 'GOAL'
      ? computeRankToday(breakdown.score, [...todayScores, breakdown.score])
      : null;

  return {
    verdict,
    detailLabel,
    tAlongLine,
    crossingXY,
    crossingFrame,
    speedKmh,
    speedWord,
    breakdown,
    rankTitle,
    tipLine,
    rankTodayText: rankInfo ? rankInfo.text : null,
  };
}
