import React from 'react';
import {
  AUDIT_FINDINGS,
  CV_RECOMMENDATIONS,
  STAGE_ROADMAP,
  UNRESOLVED_DECISIONS,
  V2_SCOPE_SUMMARY,
} from '../data/auditContent';

interface AuditAndPlanViewProps {
  onOpenPythonFile: (filename: string) => void;
}

export const AuditAndPlanView: React.FC<AuditAndPlanViewProps> = ({
  onOpenPythonFile,
}) => {
  return (
    <div className="space-y-8">
      {/* Scope & V2 Direction Summary */}
      <section className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-wrap items-baseline justify-between gap-4 mb-3">
          <h2 className="text-lg font-semibold text-slate-900">
            01. Beta v2 Scope &amp; Stationary-Camera Architecture
          </h2>
          <span className="text-xs text-slate-500 font-mono">
            Football Only · Stationary Live Camera · Intel Core i3-1215U · 8 GB RAM
          </span>
        </div>
        <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">
          {V2_SCOPE_SUMMARY}
        </p>
      </section>

      {/* Recommended CV Programs Best Suited for This Setup */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 className="text-lg font-semibold text-slate-900">
            02. Best-Suited CV Programs &amp; Libraries for a Stationary Penalty Booth
          </h2>
          <p className="text-xs text-slate-500 mt-1">
            Practical CPU-only options compared specifically for Windows 11 on an Intel Core i3-1215U (8 GB RAM, no dedicated GPU).
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <th className="py-3 px-6 font-semibold w-52">Task &amp; Fit</th>
                <th className="py-3 px-4 font-semibold w-64">CV Program / Library</th>
                <th className="py-3 px-4 font-semibold">Why It Suits This Booth</th>
                <th className="py-3 px-6 font-semibold w-64">Trade-Off</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {CV_RECOMMENDATIONS.map((rec) => (
                <tr key={rec.option} className="align-top">
                  <td className="py-4 px-6">
                    <div className="font-semibold text-slate-900">
                      {rec.component}
                    </div>
                    <div
                      className={`text-[11px] font-medium mt-1 ${
                        rec.fit === 'Best CPU Fit'
                          ? 'text-emerald-700'
                          : rec.fit === 'Strong Alternative'
                            ? 'text-blue-700'
                            : 'text-slate-500'
                      }`}
                    >
                      {rec.fit}
                    </div>
                  </td>
                  <td className="py-4 px-4 font-semibold text-slate-900">
                    {rec.option}
                  </td>
                  <td className="py-4 px-4 text-slate-700 leading-relaxed">
                    {rec.whyItFits}
                  </td>
                  <td className="py-4 px-6 text-slate-600 leading-relaxed">
                    {rec.tradeOff}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Architecture Flow Diagram */}
      <section className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="mb-4">
          <h2 className="text-lg font-semibold text-slate-900">
            03. Beta v2 Processing Pipeline (Single Neural Model in RAM)
          </h2>
          <p className="text-xs text-slate-500 mt-1">
            Replacing YOLOv8n ball detection with OpenCV click-to-select tracking cuts model memory in half and guarantees only the clicked ball is tracked.
          </p>
        </div>

        <div className="overflow-x-auto pb-2">
          <svg
            viewBox="0 0 1080 215"
            className="w-full min-w-[820px] h-auto"
            role="img"
            aria-label="Beta v2 click-to-select stationary camera penalty processing architecture"
          >
            <defs>
              <marker
                id="arrowV2"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />
              </marker>
            </defs>

            {/* Stage 1 */}
            <rect x="10" y="24" width="195" height="108" rx="6" fill="#F8FAFC" stroke="#CBD5E1" />
            <text x="24" y="48" className="fill-emerald-700 text-[11px] font-mono font-semibold">
              STAGE 1 · LIVE CAMERA
            </text>
            <text x="24" y="70" className="fill-slate-900 text-[13px] font-semibold">
              camera_capture.py
            </text>
            <text x="24" y="90" className="fill-slate-600 text-[11px]">
              Stationary USB / IP stream
            </text>
            <text x="24" y="108" className="fill-slate-600 text-[11px]">
              Sync open check + timestamps
            </text>

            <line x1="205" y1="78" x2="240" y2="78" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrowV2)" />

            {/* Pass 1 */}
            <rect x="244" y="14" width="205" height="84" rx="6" fill="#ECFDF5" stroke="#059669" />
            <text x="258" y="36" className="fill-emerald-800 text-[11px] font-mono font-semibold">
              PASS 1 · PURE OPENCV
            </text>
            <text x="258" y="56" className="fill-slate-900 text-[13px] font-semibold">
              ball_tracker.py
            </text>
            <text x="258" y="76" className="fill-slate-700 text-[11px]">
              Click HSV + MOG2 (every frame)
            </text>

            {/* Pass 2 */}
            <rect x="244" y="116" width="205" height="84" rx="6" fill="#FFFFFF" stroke="#CBD5E1" />
            <text x="258" y="138" className="fill-slate-600 text-[11px] font-mono font-semibold">
              PASS 2 · POSE (CPU)
            </text>
            <text x="258" y="158" className="fill-slate-900 text-[13px] font-semibold">
              pose_analyser.py
            </text>
            <text x="258" y="178" className="fill-slate-600 text-[11px]">
              YOLOv8n-Pose · 2D joints &amp; leg
            </text>

            <line x1="449" y1="56" x2="486" y2="90" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrowV2)" />
            <line x1="449" y1="158" x2="486" y2="118" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrowV2)" />

            {/* Calibration */}
            <rect x="490" y="42" width="175" height="122" rx="6" fill="#F8FAFC" stroke="#CBD5E1" />
            <text x="504" y="66" className="fill-emerald-700 text-[11px] font-mono font-semibold">
              STAGE 5 · CALIBRATION
            </text>
            <text x="504" y="88" className="fill-slate-900 text-[13px] font-semibold">
              calibration.py
            </text>
            <text x="504" y="108" className="fill-slate-600 text-[11px]">
              Known m / Ref px = m/px
            </text>
            <text x="504" y="126" className="fill-slate-600 text-[11px]">
              Uncalibrated -&gt; px/s only
            </text>
            <text x="504" y="144" className="fill-slate-600 text-[11px]">
              Calibrated -&gt; m/s &amp; km/h
            </text>

            <line x1="665" y1="103" x2="698" y2="103" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrowV2)" />

            {/* Scoring */}
            <rect x="702" y="42" width="168" height="122" rx="6" fill="#FFFFFF" stroke="#CBD5E1" />
            <text x="716" y="66" className="fill-emerald-700 text-[11px] font-mono font-semibold">
              STAGE 6 · SCORING
            </text>
            <text x="716" y="88" className="fill-slate-900 text-[13px] font-semibold">
              scoring.py
            </text>
            <text x="716" y="108" className="fill-slate-600 text-[11px]">
              Form · Technique · Power
            </text>
            <text x="716" y="126" className="fill-slate-600 text-[11px]">
              int((F + T + P) / 3)
            </text>
            <text x="716" y="144" className="fill-slate-500 text-[11px]">
              Provisional Index
            </text>

            <line x1="870" y1="103" x2="902" y2="103" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrowV2)" />

            {/* Gradio UI */}
            <rect x="906" y="42" width="164" height="122" rx="6" fill="#F8FAFC" stroke="#059669" />
            <text x="920" y="66" className="fill-emerald-700 text-[11px] font-mono font-semibold">
              STAGE 7 · BOOTH UI
            </text>
            <text x="920" y="88" className="fill-slate-900 text-[13px] font-semibold">
              app.py (Gradio)
            </text>
            <text x="920" y="108" className="fill-slate-600 text-[11px]">
              Click ball + Record live
            </text>
            <text x="920" y="126" className="fill-slate-600 text-[11px]">
              Replay + Scorecard
            </text>
            <text x="920" y="144" className="fill-slate-600 text-[11px]">
              Reset for next visitor
            </text>
          </svg>
        </div>
      </section>

      {/* Audit & Changes */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 className="text-lg font-semibold text-slate-900">
            04. Beta v2 Engineering Audit &amp; Remaining Limits
          </h2>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <th className="py-3 px-6 font-semibold w-28">ID</th>
                <th className="py-3 px-4 font-semibold w-64">Area</th>
                <th className="py-3 px-4 font-semibold">Observation</th>
                <th className="py-3 px-6 font-semibold">Current Beta Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {AUDIT_FINDINGS.map((item) => (
                <tr key={item.id} className="align-top">
                  <td className="py-4 px-6 font-mono font-semibold text-slate-900">
                    {item.id}
                    <div
                      className={`text-[11px] font-sans font-medium mt-1 ${
                        item.severity === 'Implemented'
                          ? 'text-emerald-700'
                          : item.severity === 'Limitation'
                            ? 'text-amber-700'
                            : 'text-blue-700'
                      }`}
                    >
                      {item.severity}
                    </div>
                  </td>
                  <td className="py-4 px-4">
                    <div className="font-semibold text-slate-900">
                      {item.title}
                    </div>
                    <div className="text-slate-500 mt-1 font-mono text-[11px]">
                      {item.area}
                    </div>
                  </td>
                  <td className="py-4 px-4 text-slate-700 leading-relaxed">
                    {item.finding}
                  </td>
                  <td className="py-4 px-6 text-slate-700 leading-relaxed">
                    {item.remediation}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Open Decisions */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 className="text-lg font-semibold text-slate-900">
            05. Open Decisions (You Retain Control)
          </h2>
        </div>

        <div className="divide-y divide-slate-200">
          {UNRESOLVED_DECISIONS.map((dec) => (
            <div
              key={dec.topic}
              className="p-6 grid grid-cols-1 lg:grid-cols-[260px_1fr_260px] gap-5 items-start"
            >
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  {dec.topic}
                </h3>
                <p className="text-xs text-slate-500 mt-1.5">
                  Beta v2 default:{' '}
                  <span className="font-mono text-slate-700">
                    {dec.currentBetaDefault}
                  </span>
                </p>
              </div>
              <div>
                <p className="text-xs font-medium text-slate-500 mb-1.5">
                  Alternatives
                </p>
                <ul className="space-y-1 text-xs text-slate-700 list-disc pl-4">
                  {dec.alternatives.map((alt) => (
                    <li key={alt}>{alt}</li>
                  ))}
                </ul>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-md p-3">
                <p className="text-[11px] font-semibold text-slate-600">
                  Recommended Check
                </p>
                <p className="text-xs text-slate-700 mt-1 leading-relaxed">
                  {dec.developerAction}
                </p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Stage Roadmap */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h2 className="text-lg font-semibold text-slate-900">
            06. Module Map (Stages 1–8)
          </h2>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <th className="py-3 px-6 font-semibold w-28">Stage</th>
                <th className="py-3 px-4 font-semibold w-64">Milestone</th>
                <th className="py-3 px-4 font-semibold w-48">Python Module</th>
                <th className="py-3 px-6 font-semibold">Verification Gate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {STAGE_ROADMAP.map((row) => (
                <tr key={row.stage}>
                  <td className="py-3.5 px-6 font-mono font-semibold text-emerald-700 whitespace-nowrap">
                    {row.stage}
                  </td>
                  <td className="py-3.5 px-4 font-medium text-slate-900">
                    {row.title}
                  </td>
                  <td className="py-3.5 px-4">
                    <button
                      type="button"
                      onClick={() => onOpenPythonFile(row.moduleFile)}
                      className="font-mono text-emerald-700 hover:underline text-left"
                    >
                      {row.moduleFile}
                    </button>
                  </td>
                  <td className="py-3.5 px-6 text-slate-600 leading-relaxed">
                    {row.verificationGate}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
