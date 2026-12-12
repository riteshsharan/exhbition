import React, { useMemo, useState } from 'react';
import type { CalibrationData, FrameRecord } from '../types/analysis';
import { pxPerSecToKmPerH } from '../lib/kinematics';

interface KinematicsChartProps {
  frames: FrameRecord[];
  calibration: CalibrationData | null;
  kickingLeg: 'left' | 'right' | null;
  activeTimeSec: number;
  onSelectTime: (timeSec: number) => void;
}

type ChartMode = 'speeds' | 'angles';

export const KinematicsChart: React.FC<KinematicsChartProps> = ({
  frames,
  calibration,
  kickingLeg,
  activeTimeSec,
  onSelectTime,
}) => {
  const [mode, setMode] = useState<ChartMode>('speeds');
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 760;
  const height = 210;
  const pad = { top: 18, right: 20, bottom: 32, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const seriesData = useMemo(() => {
    const maxTime = frames.length ? Math.max(frames[frames.length - 1].timestampSec, 0.1) : 1;

    const points = frames.map((f) => {
      const ballPxS =
        f.ball && !f.ball.rejectedOutlier && f.ball.speedPxS !== null
          ? f.ball.speedPxS
          : null;
      const ballDisplay =
        calibration && ballPxS !== null
          ? pxPerSecToKmPerH(ballPxS, calibration)
          : ballPxS;

      const footPxS =
        f.pose === null
          ? null
          : kickingLeg === 'left'
            ? f.pose.leftAnkleSpeedPxS
            : kickingLeg === 'right'
              ? f.pose.rightAnkleSpeedPxS
              : f.pose.rightAnkleSpeedPxS ?? f.pose.leftAnkleSpeedPxS;

      return {
        t: f.timestampSec,
        ballVal: ballDisplay,
        ballPxS,
        footPxS,
        leftKnee: f.pose?.leftKneeAngleDeg ?? null,
        rightKnee: f.pose?.rightKneeAngleDeg ?? null,
        torso: f.pose?.torsoInclinationDeg ?? null,
      };
    });

    const speedVals = points.flatMap((p) => [
      p.ballVal ?? 0,
      calibration ? 0 : p.footPxS ?? 0,
    ]);
    const maxSpeed = Math.max(10, ...speedVals) * 1.12;
    const maxFootPxS = Math.max(10, ...points.map((p) => p.footPxS ?? 0)) * 1.12;

    return { points, maxTime, maxSpeed, maxFootPxS };
  }, [frames, calibration, kickingLeg]);

  const toX = (t: number) => pad.left + (t / seriesData.maxTime) * plotW;

  const buildPath = (
    extractor: (p: (typeof seriesData.points)[number]) => number | null,
    maxY: number
  ) => {
    let d = '';
    let drawing = false;
    for (const pt of seriesData.points) {
      const val = extractor(pt);
      if (val === null || !Number.isFinite(val)) {
        drawing = false;
        continue;
      }
      const x = toX(pt.t);
      const y = pad.top + plotH - (Math.max(0, Math.min(val, maxY)) / maxY) * plotH;
      d += `${drawing ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)} `;
      drawing = true;
    }
    return d.trim();
  };

  const activePoint =
    hoverIdx !== null && seriesData.points[hoverIdx]
      ? seriesData.points[hoverIdx]
      : null;

  const yMax = mode === 'speeds' ? seriesData.maxSpeed : 180;
  const yTicks = [0, 0.25, 0.5, 0.75, 1];
  const speedUnit = calibration ? 'km/h' : 'px/s';

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!seriesData.points.length) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const norm = Math.max(0, Math.min(1, (relX - pad.left) / plotW));
    const targetT = norm * seriesData.maxTime;
    let bestIdx = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < seriesData.points.length; i++) {
      const diff = Math.abs(seriesData.points[i].t - targetT);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = i;
      }
    }
    setHoverIdx(bestIdx);
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Frame-by-Frame Kinematics
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Click anywhere on the timeline to seek the annotated video frame
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
          <button
            type="button"
            onClick={() => setMode('speeds')}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              mode === 'speeds'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Ball &amp; Foot Speed
          </button>
          <button
            type="button"
            onClick={() => setMode('angles')}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              mode === 'angles'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Joint Angles (2D)
          </button>
        </div>
      </div>

      {/* Legend & Live Readout */}
      <div className="flex flex-wrap items-center justify-between gap-4 text-xs text-slate-600 mb-3 pb-3 border-b border-slate-100">
        {mode === 'speeds' ? (
          <div className="flex flex-wrap items-center gap-5">
            <span className="inline-flex items-center gap-2">
              <span className="w-3 h-0.5 bg-emerald-600 inline-block" />
              Ball Speed ({speedUnit})
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="w-3 h-0.5 border-t-2 border-dashed border-amber-600 inline-block" />
              Kicking Ankle ({calibration ? 'scaled px/s' : 'px/s'})
            </span>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-5">
            <span className="inline-flex items-center gap-2">
              <span className="w-3 h-0.5 bg-amber-600 inline-block" />
              Left Knee (°)
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="w-3 h-0.5 bg-blue-600 inline-block" />
              Right Knee (°)
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="w-3 h-0.5 border-t-2 border-dashed border-slate-500 inline-block" />
              Torso Lean (°)
            </span>
          </div>
        )}

        <div className="font-mono tabular-nums text-slate-700">
          {activePoint ? (
            mode === 'speeds' ? (
              <span>
                t={activePoint.t.toFixed(2)}s · Ball:{' '}
                {activePoint.ballVal !== null
                  ? `${activePoint.ballVal.toFixed(1)} ${speedUnit}`
                  : '—'}{' '}
                · Foot:{' '}
                {activePoint.footPxS !== null
                  ? `${activePoint.footPxS.toFixed(0)} px/s`
                  : '—'}
              </span>
            ) : (
              <span>
                t={activePoint.t.toFixed(2)}s · LK:{' '}
                {activePoint.leftKnee !== null ? `${activePoint.leftKnee.toFixed(0)}°` : '—'} ·
                RK: {activePoint.rightKnee !== null ? `${activePoint.rightKnee.toFixed(0)}°` : '—'}{' '}
                · Torso: {activePoint.torso !== null ? `${activePoint.torso.toFixed(1)}°` : '—'}
              </span>
            )
          ) : (
            <span className="text-slate-400">Hover chart to inspect frame metrics</span>
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto cursor-crosshair select-none"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
        onClick={() => {
          if (activePoint) onSelectTime(activePoint.t);
        }}
      >
        {/* Horizontal grid lines */}
        {yTicks.map((ratio) => {
          const y = pad.top + plotH * (1 - ratio);
          const labelVal = ratio * yMax;
          return (
            <g key={ratio}>
              <line
                x1={pad.left}
                y1={y}
                x2={width - pad.right}
                y2={y}
                stroke="#E2E8F0"
                strokeWidth="1"
              />
              <text
                x={pad.left - 8}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-400 text-[10px] font-mono"
              >
                {mode === 'angles'
                  ? `${Math.round(labelVal)}°`
                  : labelVal >= 100
                    ? Math.round(labelVal)
                    : labelVal.toFixed(0)}
              </text>
            </g>
          );
        })}

        {/* Active playback time vertical cursor */}
        <line
          x1={toX(Math.min(activeTimeSec, seriesData.maxTime))}
          y1={pad.top}
          x2={toX(Math.min(activeTimeSec, seriesData.maxTime))}
          y2={pad.top + plotH}
          stroke="#0F172A"
          strokeWidth="1.25"
          strokeDasharray="3 3"
          opacity="0.5"
        />

        {/* Hover crosshair */}
        {activePoint && (
          <line
            x1={toX(activePoint.t)}
            y1={pad.top}
            x2={toX(activePoint.t)}
            y2={pad.top + plotH}
            stroke="#059669"
            strokeWidth="1"
            opacity="0.65"
          />
        )}

        {/* Data curves */}
        {mode === 'speeds' ? (
          <>
            <path
              d={buildPath((p) => p.ballVal, seriesData.maxSpeed)}
              fill="none"
              stroke="#059669"
              strokeWidth="2"
              strokeLinejoin="round"
            />
            <path
              d={buildPath(
                (p) => p.footPxS,
                calibration ? seriesData.maxFootPxS : seriesData.maxSpeed
              )}
              fill="none"
              stroke="#D97706"
              strokeWidth="1.75"
              strokeDasharray="5 3"
              strokeLinejoin="round"
            />
          </>
        ) : (
          <>
            <path
              d={buildPath((p) => p.leftKnee, 180)}
              fill="none"
              stroke="#D97706"
              strokeWidth="1.8"
              strokeLinejoin="round"
            />
            <path
              d={buildPath((p) => p.rightKnee, 180)}
              fill="none"
              stroke="#2563EB"
              strokeWidth="1.8"
              strokeLinejoin="round"
            />
            <path
              d={buildPath((p) => p.torso, 180)}
              fill="none"
              stroke="#64748B"
              strokeWidth="1.5"
              strokeDasharray="4 3"
              strokeLinejoin="round"
            />
          </>
        )}

        {/* X-axis timestamps */}
        {[0, 0.25, 0.5, 0.75, 1].map((r) => {
          const t = r * seriesData.maxTime;
          const x = toX(t);
          return (
            <text
              key={r}
              x={x}
              y={height - 10}
              textAnchor="middle"
              className="fill-slate-400 text-[10px] font-mono"
            >
              {t.toFixed(2)}s
            </text>
          );
        })}
      </svg>
    </div>
  );
};
