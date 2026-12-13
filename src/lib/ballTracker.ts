import type { BallDetection, BallSeed, Point2D } from '../types/analysis';

const H_BINS = 12;
const S_BINS = 8;
const V_BINS = 8;
const TOTAL_BINS = H_BINS * S_BINS * V_BINS;

function rgbToHsvOpenCV(r: number, g: number, b: number): [number, number, number] {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const delta = max - min;
  const v = max;
  const s = max === 0 ? 0 : Math.round((delta * 255) / max);

  let h = 0;
  if (s >= 40 && delta > 0) {
    let hueDeg = 0;
    if (max === r) {
      hueDeg = 60 * (((g - b) / delta) % 6);
    } else if (max === g) {
      hueDeg = 60 * ((b - r) / delta + 2);
    } else {
      hueDeg = 60 * ((r - g) / delta + 4);
    }
    if (hueDeg < 0) hueDeg += 360;
    h = Math.min(179, Math.floor(hueDeg / 2));
  }
  return [h, s, v];
}

function histIndex(h: number, s: number, v: number): number {
  const hb = Math.min(H_BINS - 1, Math.floor((h * H_BINS) / 180));
  const sb = s >> 5;
  const vb = v >> 5;
  return (hb * S_BINS + sb) * V_BINS + vb;
}

function smoothHist3D(raw: Float32Array): Float32Array {
  const step1 = new Float32Array(TOTAL_BINS);
  // Hue wrap smoothing
  for (let h = 0; h < H_BINS; h++) {
    const hPrev = (h + H_BINS - 1) % H_BINS;
    const hNext = (h + 1) % H_BINS;
    for (let s = 0; s < S_BINS; s++) {
      for (let v = 0; v < V_BINS; v++) {
        const idx = (h * S_BINS + s) * V_BINS + v;
        step1[idx] =
          0.25 * raw[(hPrev * S_BINS + s) * V_BINS + v] +
          0.5 * raw[idx] +
          0.25 * raw[(hNext * S_BINS + s) * V_BINS + v];
      }
    }
  }
  const step2 = new Float32Array(TOTAL_BINS);
  for (let h = 0; h < H_BINS; h++) {
    for (let s = 0; s < S_BINS; s++) {
      const sPrev = Math.max(0, s - 1);
      const sNext = Math.min(S_BINS - 1, s + 1);
      for (let v = 0; v < V_BINS; v++) {
        const idx = (h * S_BINS + s) * V_BINS + v;
        step2[idx] =
          0.25 * step1[(h * S_BINS + sPrev) * V_BINS + v] +
          0.5 * step1[idx] +
          0.25 * step1[(h * S_BINS + sNext) * V_BINS + v];
      }
    }
  }
  const out = new Float32Array(TOTAL_BINS);
  let maxVal = 0;
  for (let h = 0; h < H_BINS; h++) {
    for (let s = 0; s < S_BINS; s++) {
      for (let v = 0; v < V_BINS; v++) {
        const vPrev = Math.max(0, v - 1);
        const vNext = Math.min(V_BINS - 1, v + 1);
        const idx = (h * S_BINS + s) * V_BINS + v;
        const val =
          0.25 * step2[(h * S_BINS + s) * V_BINS + vPrev] +
          0.5 * step2[idx] +
          0.25 * step2[(h * S_BINS + s) * V_BINS + vNext];
        out[idx] = val;
        if (val > maxVal) maxVal = val;
      }
    }
  }
  if (maxVal > 0) {
    const scale = 255 / maxVal;
    for (let i = 0; i < TOTAL_BINS; i++) out[i] *= scale;
  }
  return out;
}

function estimateRadiusFromColour(
  img: ImageData,
  cx: number,
  cy: number
): number | null {
  const { width, height, data } = img;
  const win = 85;
  const x0 = Math.max(0, cx - win);
  const y0 = Math.max(0, cy - win);
  const x1 = Math.min(width - 1, cx + win);
  const y1 = Math.min(height - 1, cy + win);

  // Sample small 5x5 patch around the click for seed colour
  let sr = 0;
  let sg = 0;
  let sb = 0;
  let cnt = 0;
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      const px = cx + dx;
      const py = cy + dy;
      if (px >= 0 && px < width && py >= 0 && py < height) {
        const off = (py * width + px) * 4;
        sr += data[off];
        sg += data[off + 1];
        sb += data[off + 2];
        cnt++;
      }
    }
  }
  if (cnt === 0) return null;
  sr /= cnt;
  sg /= cnt;
  sb /= cnt;

  // BFS flood-fill similar pixels inside local window
  const rw = x1 - x0 + 1;
  const rh = y1 - y0 + 1;
  const visited = new Uint8Array(rw * rh);
  const queue: number[] = [(cy - y0) * rw + (cx - x0)];
  visited[queue[0]] = 1;
  let area = 0;
  const threshSq = 52 * 52;

  while (queue.length > 0 && area < 32000) {
    const cur = queue.pop()!;
    area++;
    const lx = cur % rw;
    const ly = (cur - lx) / rw;
    const neighbors = [
      [lx + 1, ly],
      [lx - 1, ly],
      [lx, ly + 1],
      [lx, ly - 1],
    ];
    for (const [nx, ny] of neighbors) {
      if (nx < 0 || nx >= rw || ny < 0 || ny >= rh) continue;
      const nIdx = ny * rw + nx;
      if (visited[nIdx]) continue;
      const off = ((y0 + ny) * width + (x0 + nx)) * 4;
      const dr = data[off] - sr;
      const dg = data[off + 1] - sg;
      const db = data[off + 2] - sb;
      if (dr * dr + dg * dg + db * db <= threshSq) {
        visited[nIdx] = 1;
        queue.push(nIdx);
      }
    }
  }

  const r = Math.sqrt(area / Math.PI);
  return r >= 4 && r <= 95 ? r : null;
}

export function createBallSeedFromImageData(
  imageData: ImageData,
  clickPt: Point2D
): { seed: BallSeed | null; message: string } {
  const { width, height, data } = imageData;
  const cx = Math.round(clickPt.x);
  const cy = Math.round(clickPt.y);

  if (cx < 0 || cx >= width || cy < 0 || cy >= height) {
    return { seed: null, message: 'Click was outside the camera frame.' };
  }

  let radius = estimateRadiusFromColour(imageData, cx, cy);
  let method = 'auto: colour';

  // Patterned/multi-panel footballs can under- or over-segment in raw colour fill;
  // fall back smoothly to an adaptive frame-scaled ball radius so one click always locks.
  if (radius === null || radius < 6 || radius > 75) {
    radius = Math.max(10, Math.min(28, Math.round(height * 0.025)));
    method = 'auto: adaptive';
  }

  const sampleR = Math.max(4, Math.floor(radius * 0.85));
  const sampleRSq = sampleR * sampleR;
  const rawHist = new Float32Array(TOTAL_BINS);
  let totalPixels = 0;

  for (let dy = -sampleR; dy <= sampleR; dy++) {
    const py = cy + dy;
    if (py < 0 || py >= height) continue;
    for (let dx = -sampleR; dx <= sampleR; dx++) {
      if (dx * dx + dy * dy > sampleRSq) continue;
      const px = cx + dx;
      if (px < 0 || px >= width) continue;
      const off = (py * width + px) * 4;
      const [h, s, v] = rgbToHsvOpenCV(data[off], data[off + 1], data[off + 2]);
      rawHist[histIndex(h, s, v)] += 1;
      totalPixels++;
    }
  }

  if (totalPixels < 15) {
    return {
      seed: null,
      message: 'Click closer to the centre of the football inside the camera frame.',
    };
  }

  const hist = smoothHist3D(rawHist);
  const seed: BallSeed = {
    hist,
    radiusPx: radius,
    point: { x: cx, y: cy },
    frameWidth: width,
    frameHeight: height,
    method,
  };

  return {
    seed,
    message: `Ball locked at (${cx}, ${cy}) px (${method}). Ready to record your penalty kick.`,
  };
}

interface CandidateBlob {
  cx: number;
  cy: number;
  bbox: { x1: number; y1: number; x2: number; y2: number };
  area: number;
  colour: number;
  motion: number;
}

/**
 * Mirrors Python `ClickedBallTracker` (`ball_tracker.py`) for a stationary camera:
 * - HSV colour backprojection from the operator's single click
 * - Running stationary background subtraction for motion gating
 * - State machine: seeking -> stationary -> flying -> lost
 */
export class BrowserClickedBallTracker {
  private readonly seed: BallSeed;
  private readonly scaleX: number;
  private readonly scaleY: number;
  private readonly workW: number;
  private readonly workH: number;
  private readonly workScale: number;
  private readonly rWork: number;
  private readonly seedWork: Point2D;
  private readonly diagWork: number;
  private readonly expectedArea: number;
  private readonly minArea: number;
  private readonly maxArea: number;
  private readonly colourThresh = 38;
  private readonly maxLostFrames = 12;

  private bgRgb: Float32Array | null = null;
  private state: 'seeking' | 'stationary' | 'flying' | 'lost' = 'seeking';
  private framesSeen = 0;
  private pending: CandidateBlob | null = null;
  private stableCount = 0;
  private lockPos: Point2D;
  private lastStillT = 0;
  private flyLast: { t: number; x: number; y: number; vx: number; vy: number } | null =
    null;
  private misses = 0;

  constructor(seed: BallSeed, frameWidth: number, frameHeight: number) {
    this.seed = seed;
    this.scaleX = seed.frameWidth ? frameWidth / seed.frameWidth : 1;
    this.scaleY = seed.frameHeight ? frameHeight / seed.frameHeight : 1;

    // Downsample working grid to ~320px wide for fast pure-JS CPU tracking
    this.workScale = frameWidth > 360 ? 320 / frameWidth : 1;
    this.workW = Math.max(32, Math.round(frameWidth * this.workScale));
    this.workH = Math.max(32, Math.round(frameHeight * this.workScale));

    this.rWork = Math.max(2.5, seed.radiusPx * this.scaleX * this.workScale);
    this.seedWork = {
      x: seed.point.x * this.scaleX * this.workScale,
      y: seed.point.y * this.scaleY * this.workScale,
    };
    this.lockPos = { ...this.seedWork };
    this.diagWork = Math.hypot(this.workW, this.workH);

    this.expectedArea = Math.PI * this.rWork * this.rWork;
    this.minArea = Math.max(4, 0.2 * this.expectedArea);
    this.maxArea = Math.max(24, 6.5 * this.expectedArea);
  }

  public update(
    imageData: ImageData,
    frameIndex: number,
    timestampSec: number
  ): BallDetection | null {
    const cands = this.extractCandidates(imageData);
    this.framesSeen++;

    if (this.state === 'lost') return null;
    if (this.state === 'seeking') {
      return this.stepSeek(cands, frameIndex, timestampSec);
    }
    if (this.state === 'stationary') {
      const det = this.stepStationary(cands, frameIndex, timestampSec);
      if (det) return det;
      this.state = 'flying';
      this.misses = 0;
    }
    return this.stepFly(cands, frameIndex, timestampSec);
  }

  private extractCandidates(imageData: ImageData): CandidateBlob[] {
    const { width, height, data } = imageData;
    const w = this.workW;
    const h = this.workH;
    const n = w * h;

    const bp = new Uint8Array(n);
    const mask = new Uint8Array(n);
    const fg = new Uint8Array(n);

    if (!this.bgRgb) {
      this.bgRgb = new Float32Array(n * 3);
    }
    const isFirst = this.framesSeen === 0;
    const alpha = 0.04;

    for (let wy = 0; wy < h; wy++) {
      const sy = Math.min(height - 1, Math.floor(wy / this.workScale));
      for (let wx = 0; wx < w; wx++) {
        const sx = Math.min(width - 1, Math.floor(wx / this.workScale));
        const srcOff = (sy * width + sx) * 4;
        const r = data[srcOff];
        const g = data[srcOff + 1];
        const b = data[srcOff + 2];

        const idx = wy * w + wx;
        const bgOff = idx * 3;
        if (isFirst) {
          this.bgRgb[bgOff] = r;
          this.bgRgb[bgOff + 1] = g;
          this.bgRgb[bgOff + 2] = b;
        } else {
          const diff =
            Math.abs(r - this.bgRgb[bgOff]) +
            Math.abs(g - this.bgRgb[bgOff + 1]) +
            Math.abs(b - this.bgRgb[bgOff + 2]);
          if (diff > 54) {
            fg[idx] = 1;
          }
          this.bgRgb[bgOff] += alpha * (r - this.bgRgb[bgOff]);
          this.bgRgb[bgOff + 1] += alpha * (g - this.bgRgb[bgOff + 1]);
          this.bgRgb[bgOff + 2] += alpha * (b - this.bgRgb[bgOff + 2]);
        }

        const [hue, sat, val] = rgbToHsvOpenCV(r, g, b);
        const prob = this.seed.hist[histIndex(hue, sat, val)];
        bp[idx] = prob > 255 ? 255 : prob | 0;
        if (prob >= this.colourThresh) {
          mask[idx] = 1;
        }
      }
    }

    // Connected components on colour mask
    const visited = new Uint8Array(n);
    const blobs: CandidateBlob[] = [];
    const stack: number[] = [];

    for (let i = 0; i < n; i++) {
      if (!mask[i] || visited[i]) continue;
      visited[i] = 1;
      stack.length = 0;
      stack.push(i);

      let area = 0;
      let minX = w;
      let minY = h;
      let maxX = 0;
      let maxY = 0;
      let bpSum = 0;

      while (stack.length > 0) {
        const cur = stack.pop()!;
        const cx = cur % w;
        const cy = (cur - cx) / w;
        area++;
        bpSum += bp[cur];
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        if (cx + 1 < w && mask[cur + 1] && !visited[cur + 1]) {
          visited[cur + 1] = 1;
          stack.push(cur + 1);
        }
        if (cx - 1 >= 0 && mask[cur - 1] && !visited[cur - 1]) {
          visited[cur - 1] = 1;
          stack.push(cur - 1);
        }
        if (cy + 1 < h && mask[cur + w] && !visited[cur + w]) {
          visited[cur + w] = 1;
          stack.push(cur + w);
        }
        if (cy - 1 >= 0 && mask[cur - w] && !visited[cur - w]) {
          visited[cur - w] = 1;
          stack.push(cur - w);
        }
      }

      if (area < this.minArea || area > this.maxArea) continue;
      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      if (Math.max(bw, bh) / Math.max(1, Math.min(bw, bh)) > 4.5) continue;

      let fgCount = 0;
      const pad = 2;
      const fx0 = Math.max(0, minX - pad);
      const fy0 = Math.max(0, minY - pad);
      const fx1 = Math.min(w - 1, maxX + pad);
      const fy1 = Math.min(h - 1, maxY + pad);
      for (let fy = fy0; fy <= fy1; fy++) {
        for (let fx = fx0; fx <= fx1; fx++) {
          if (fg[fy * w + fx]) fgCount++;
        }
      }
      const boxArea = (fx1 - fx0 + 1) * (fy1 - fy0 + 1);
      blobs.push({
        cx: minX + bw / 2,
        cy: minY + bh / 2,
        bbox: { x1: minX, y1: minY, x2: maxX + 1, y2: maxY + 1 },
        area,
        colour: bpSum / (area * 255),
        motion: fgCount / Math.max(1, boxArea),
      });
    }

    blobs.sort(
      (a, b) =>
        Math.abs(Math.log(Math.max(a.area, 1) / this.expectedArea)) -
        Math.abs(Math.log(Math.max(b.area, 1) / this.expectedArea))
    );
    return blobs.slice(0, 40);
  }

  private toDetection(
    c: CandidateBlob,
    frameIndex: number,
    tSec: number,
    inFlight: boolean
  ): BallDetection {
    const inv = 1 / this.workScale;
    const bw = Math.max(1, (c.bbox.x2 - c.bbox.x1) * inv);
    const bh = Math.max(1, (c.bbox.y2 - c.bbox.y1) * inv);
    const aspect = Math.max(bw, bh) / Math.max(1, Math.min(bw, bh));
    const apparentRadiusPx =
      aspect > 1.35
        ? 0.5 * Math.min(bw, bh)
        : Math.sqrt(Math.max(1, c.area) / Math.PI) * inv;

    return {
      frameIndex,
      timestampSec: tSec,
      bbox: {
        x1: c.bbox.x1 * inv,
        y1: c.bbox.y1 * inv,
        x2: c.bbox.x2 * inv,
        y2: c.bbox.y2 * inv,
      },
      center: { x: c.cx * inv, y: c.cy * inv },
      confidence: Math.min(1, c.colour),
      displacementPx: null,
      dtSec: null,
      speedPxS: null,
      rejectedOutlier: false,
      inFlight,
      apparentRadiusPx,
    };
  }

  private stepSeek(
    cands: CandidateBlob[],
    idx: number,
    t: number
  ): BallDetection | null {
    let best: CandidateBlob | null = null;
    let bestScore = -1;
    for (const c of cands) {
      const d = Math.hypot(c.cx - this.seedWork.x, c.cy - this.seedWork.y);
      const score = c.colour / (1 + d / (10 * this.rWork));
      if (score > bestScore) {
        best = c;
        bestScore = score;
      }
    }
    if (!best) {
      this.pending = null;
      this.stableCount = 0;
      return null;
    }
    if (
      this.pending &&
      Math.hypot(best.cx - this.pending.cx, best.cy - this.pending.cy) <=
        0.65 * this.rWork
    ) {
      this.stableCount++;
    } else {
      this.stableCount = 1;
    }
    this.pending = best;
    if (this.stableCount >= 2 || this.framesSeen >= 10) {
      this.state = 'stationary';
      this.lockPos = { x: best.cx, y: best.cy };
      this.lastStillT = t;
      return this.toDetection(best, idx, t, false);
    }
    return null;
  }

  private stepStationary(
    cands: CandidateBlob[],
    idx: number,
    t: number
  ): BallDetection | null {
    const near = cands.filter(
      (c) => Math.hypot(c.cx - this.lockPos.x, c.cy - this.lockPos.y) <= 1.7 * this.rWork
    );
    if (!near.length) return null;
    let best = near[0];
    for (const c of near) {
      if (c.colour > best.colour) best = c;
    }
    this.lastStillT = t;
    return this.toDetection(best, idx, t, false);
  }

  private stepFly(
    cands: CandidateBlob[],
    idx: number,
    t: number
  ): BallDetection | null {
    let ref = this.lockPos;
    let gate = 0.28 * this.diagWork;

    if (this.flyLast) {
      const dt = Math.max(0, t - this.flyLast.t);
      ref = {
        x: this.flyLast.x + this.flyLast.vx * dt,
        y: this.flyLast.y + this.flyLast.vy * dt,
      };
      gate =
        Math.max(5 * this.rWork, 0.75 * Math.hypot(this.flyLast.vx, this.flyLast.vy) * dt) +
        3 * this.rWork * this.misses;
    }

    let best: CandidateBlob | null = null;
    let bestScore = -1;

    for (const c of cands) {
      if (c.motion < 0.2) continue;
      if (
        !this.flyLast &&
        Math.hypot(c.cx - this.lockPos.x, c.cy - this.lockPos.y) < 1.2 * this.rWork
      ) {
        continue;
      }
      const d = Math.hypot(c.cx - ref.x, c.cy - ref.y);
      if (d > gate) continue;
      const score = 0.5 * c.colour + 0.5 * (1 - d / gate);
      if (score > bestScore) {
        best = c;
        bestScore = score;
      }
    }

    if (!best) {
      this.misses++;
      if (this.misses > this.maxLostFrames) this.state = 'lost';
      return null;
    }

    this.misses = 0;
    if (!this.flyLast) {
      const dt = t - this.lastStillT;
      this.flyLast = {
        t,
        x: best.cx,
        y: best.cy,
        vx: dt > 1e-4 ? (best.cx - this.lockPos.x) / dt : 0,
        vy: dt > 1e-4 ? (best.cy - this.lockPos.y) / dt : 0,
      };
    } else {
      const dt = t - this.flyLast.t;
      this.flyLast = {
        t,
        x: best.cx,
        y: best.cy,
        vx: dt > 1e-4 ? (best.cx - this.flyLast.x) / dt : 0,
        vy: dt > 1e-4 ? (best.cy - this.flyLast.y) / dt : 0,
      };
    }

    return this.toDetection(best, idx, t, true);
  }
}
