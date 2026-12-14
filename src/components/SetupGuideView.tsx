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
            Windows 11 Booth Setup (Beta v2 — Live Stationary Camera)
          </h2>
          <p className="text-xs text-slate-600 mt-1">
            Intel Core i3-1215U (6C/8T) · 8 GB RAM · CPU-only · Pure OpenCV click-to-select ball tracker + YOLOv8n-Pose.
          </p>
        </div>
        <button
          type="button"
          onClick={() => downloadPythonProjectZip()}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-emerald-600 rounded-md hover:bg-emerald-700 transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="w-3.5 h-3.5" />
          Download Python v2 (.zip)
        </button>
      </section>

      <section className="space-y-4">
        <h3 className="text-base font-semibold text-slate-900">
          01. Python Environment &amp; Single-Model Setup
        </h3>
        <CommandBlock
          title="Step 1 — Create virtual environment and install CPU-only PyTorch"
          command={`python -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npython -m pip install --upgrade pip\npip install torch torchvision --index-url https://download.pytorch.org/whl/cpu\npip install -r requirements.txt`}
          note="CPU-only PyTorch avoids ~2.5 GB of unused CUDA packages on your 8 GB RAM Windows 11 laptop."
        />
        <CommandBlock
          title="Step 2 — Pre-download YOLOv8n-Pose for 100% offline exhibition use"
          command={`python -c "from ultralytics import YOLO; YOLO('yolov8n-pose.pt'); print('Pose model cached locally')"`}
          note="Ball tracking runs in pure OpenCV (ball_tracker.py), so yolov8n.pt is no longer required."
        />
      </section>

      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h3 className="text-base font-semibold text-slate-900">
            02. Stationary Live Camera Connection Options
          </h3>
          <p className="text-xs text-slate-500 mt-1">
            Keep the camera firmly mounted on a tripod so MOG2 background subtraction isolates only moving objects. If the camera cannot connect, the app prints &quot;Camera failed to open&quot;.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <th className="py-3 px-6 font-semibold">Live Connection</th>
                <th className="py-3 px-4 font-semibold">Camera Source Field</th>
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
                <td className="py-4 px-4 font-mono text-slate-800">
                  1 (or 0)
                </td>
                <td className="py-4 px-4 text-slate-700 leading-relaxed">
                  Zero Wi-Fi drop-outs; low latency; opens cleanly through DirectShow on Windows 11.
                </td>
                <td className="py-4 px-6 text-slate-600 leading-relaxed">
                  Requires USB cable from smartphone tripod to laptop.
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
                  Wireless placement anywhere along the penalty area.
                </td>
                <td className="py-4 px-6 text-slate-600 leading-relaxed">
                  Use a dedicated mobile hotspot instead of shared school Wi-Fi to keep frame intervals steady.
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="space-y-4">
        <h3 className="text-base font-semibold text-slate-900">
          03. Tests, Launch &amp; OpenVINO Benchmark
        </h3>
        <CommandBlock
          title="Run unit tests for tracker, kinematics, goal detection, and session calibration"
          command={`python -m unittest test_pipeline.py test_ball_tracker.py test_goal_detection.py test_session_state.py -v`}
        />
        <CommandBlock
          title="Launch the live Gradio exhibition booth app"
          command={`python app.py`}
          note="Opens at http://127.0.0.1:7860. Workflow: Test Camera & Grab Frame -> Configure Reference Object, Known Length, Post 1 & Post 2 lengths -> Start Session -> Select Person & Ball -> Start/Stop Recording -> Analyse -> Next Person (keeps session calibration locked)."
        />
        <CommandBlock
          title="Benchmark ball_tracker.py + YOLOv8n-Pose (PyTorch CPU vs OpenVINO)"
          command={`pip install openvino\npython benchmark_openvino.py --video session_outputs/your_recorded_clip.mp4 --frames 45 --export-openvino`}
          note="Measures real ms/frame, FPS, and process RAM (RSS MB) on your i3-1215U."
        />
      </section>
    </div>
  );
};
