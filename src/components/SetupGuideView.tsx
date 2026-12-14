import React, { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import { downloadPythonProjectZip } from '../lib/pythonProjectBundle';

interface CommandBlockProps {
  title: string;
  command: string;
  note?: string;
}

const CommandBlock: React.FC<CommandBlockProps> = ({ title, command, note }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(command);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore if clipboard blocked
    }
  };

  return (
    <div className="border border-slate-200 rounded-lg overflow-hidden bg-white">
      <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 flex items-center justify-between gap-3">
        <span className="text-xs font-semibold text-slate-800">{title}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 text-xs text-slate-600 hover:text-slate-900 whitespace-nowrap"
        >
          {copied ? (
            <>
              <Check className="w-3.5 h-3.5 text-emerald-600" />
              Copied
            </>
          ) : (
            <>
              <Copy className="w-3.5 h-3.5" />
              Copy
            </>
          )}
        </button>
      </div>
      <pre className="p-4 bg-[#0F172A] text-slate-100 text-xs font-mono overflow-x-auto leading-relaxed">
        <code>{command}</code>
      </pre>
      {note && (
        <p className="px-4 py-2.5 text-xs text-slate-600 bg-white border-t border-slate-100">
          {note}
        </p>
      )}
    </div>
  );
};

export const SetupGuideView: React.FC = () => {
  return (
    <div className="space-y-8 max-w-5xl">
      <section className="bg-white border border-slate-200 rounded-lg p-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Windows 11 Penalty Booth Setup (`penalty_booth.py`)
          </h2>
          <p className="text-xs text-slate-600 mt-1">
            Intel Core i3-1215U · 8 GB RAM · CPU-only · Single-file OpenCV + NumPy · Two-post goal line (left post, then right post).
          </p>
        </div>
        <button
          type="button"
          onClick={() => downloadPythonProjectZip()}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-emerald-600 rounded-md hover:bg-emerald-700 transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="w-3.5 h-3.5" />
          Download Python Booth (.zip)
        </button>
      </section>

      <section className="space-y-4">
        <h3 className="text-base font-semibold text-slate-900">
          01. Install &amp; Run Self-Tests
        </h3>
        <CommandBlock
          title="Step 1 — Create virtual environment and install OpenCV + NumPy"
          command={`python -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npip install opencv-contrib-python numpy`}
          note="Only OpenCV and NumPy are needed for penalty_booth.py (no GPU or PyTorch required)."
        />
        <CommandBlock
          title="Step 2 — Run built-in self-tests (19/19 checks)"
          command={`python penalty_booth.py --selftest`}
          note="Verifies two-post crossing (no OVER), unchanged reference scores (47, 73, 87, 40, 19), Result/Power/Placement breakdown, speed bands, outcome titles, all 5 coaching tips, and daily rank."
        />
        <CommandBlock
          title="Step 3 — Launch the live penalty booth"
          command={`python penalty_booth.py --camera 0 --goal-width 2.0`}
          note="--goal-width is the real distance in metres between the two posts (left post to right post). Use --list-cameras to inspect available indices."
        />
      </section>

      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h3 className="text-base font-semibold text-slate-900">
            02. Operator Workflow &amp; Keyboard Controls
          </h3>
          <p className="text-xs text-slate-500 mt-1">
            Keep one stationary camera at the side of the goal. Set the goal once by clicking left post, then right post (at the same height).
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <th className="py-3 px-6 font-semibold w-44">Step / Key</th>
                <th className="py-3 px-4 font-semibold">Action</th>
                <th className="py-3 px-6 font-semibold">Booth Behaviour</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              <tr className="align-top">
                <td className="py-3.5 px-6 font-mono font-semibold text-slate-900">
                  2 Goal Clicks
                </td>
                <td className="py-3.5 px-4 text-slate-800">
                  Click left post, then right post (at the same height)
                </td>
                <td className="py-3.5 px-6 text-slate-600">
                  Locks two-post horizontal mode (`FORCE_TWO_POST_MODE = True`). Placement labels are strictly Left corner, Centre, or Right corner.
                </td>
              </tr>
              <tr className="align-top">
                <td className="py-3.5 px-6 font-mono font-semibold text-slate-900">
                  Click / Drag Ball
                </td>
                <td className="py-3.5 px-4 text-slate-800">
                  Click once on the ball or drag a tight box around it
                </td>
                <td className="py-3.5 px-6 text-slate-600">
                  Learns the ball colour model and tracks only that ball at downscaled resolution with flight-path recovery.
                </td>
              </tr>
              <tr className="align-top">
                <td className="py-3.5 px-6 font-mono font-semibold text-slate-900">
                  SPACE
                </td>
                <td className="py-3.5 px-4 text-slate-800">
                  Arm for kick
                </td>
                <td className="py-3.5 px-6 text-slate-600">
                  Waits for the ball to settle and launches tracking on kick impact, latching the first GOAL, WIDE, or MISS verdict.
                </td>
              </tr>
              <tr className="align-top">
                <td className="py-3.5 px-6 font-mono font-semibold text-slate-900">
                  N · B · G · D · Q
                </td>
                <td className="py-3.5 px-4 text-slate-800">
                  Next visitor · Redo ball · Redo goal · Debug overlay · Quit
                </td>
                <td className="py-3.5 px-6 text-slate-600">
                  Saves every attempt to `results.csv` (`time, result, speed_kmh, score`) and optional daily rank (`SHOW_RANK_TODAY = False` by default in `CONFIG`).
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h3 className="text-base font-semibold text-slate-900">
            03. Stationary Live Camera Connection Options
          </h3>
          <p className="text-xs text-slate-500 mt-1">
            If the camera cannot connect, the booth displays &quot;Camera failed to open&quot; cleanly instead of crashing.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <th className="py-3 px-6 font-semibold">Live Connection</th>
                <th className="py-3 px-4 font-semibold">--camera Value</th>
                <th className="py-3 px-4 font-semibold">Advantages</th>
                <th className="py-3 px-6 font-semibold">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              <tr className="align-top">
                <td className="py-4 px-6 font-semibold text-slate-900">
                  DroidCam / Iriun Webcam (USB)
                  <div className="text-[11px] font-normal text-emerald-700 mt-0.5">
                    Recommended for crowded exhibition
                  </div>
                </td>
                <td className="py-4 px-4 font-mono text-slate-800">1 (or 0)</td>
                <td className="py-4 px-4 text-slate-700 leading-relaxed">
                  Zero Wi-Fi drop-outs; steady frame timing; opens cleanly via DirectShow on Windows 11.
                </td>
                <td className="py-4 px-6 text-slate-600 leading-relaxed">
                  Use a USB cable from smartphone tripod to laptop and keep the screen awake.
                </td>
              </tr>
              <tr className="align-top">
                <td className="py-4 px-6 font-semibold text-slate-900">
                  IP Webcam (Android) / RTSP Stream
                </td>
                <td className="py-4 px-4 font-mono text-slate-800">
                  http://192.168.x.x:8080/video
                </td>
                <td className="py-4 px-4 text-slate-700 leading-relaxed">
                  Flexible wireless camera placement at the side of the tent.
                </td>
                <td className="py-4 px-6 text-slate-600 leading-relaxed">
                  Use a dedicated mobile hotspot instead of shared hall Wi-Fi.
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
