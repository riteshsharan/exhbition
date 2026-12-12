import React, { useMemo, useState } from 'react';
import { Check, Copy, Download, FileCode2 } from 'lucide-react';
import {
  PYTHON_PROJECT_FILES,
  downloadPythonProjectZip,
} from '../lib/pythonProjectBundle';

interface PythonCodeViewProps {
  selectedFilename: string;
  onSelectFilename: (name: string) => void;
}

export const PythonCodeView: React.FC<PythonCodeViewProps> = ({
  selectedFilename,
  onSelectFilename,
}) => {
  const [copied, setCopied] = useState(false);

  const activeFile = useMemo(
    () =>
      PYTHON_PROJECT_FILES.find((f) => f.filename === selectedFilename) ??
      PYTHON_PROJECT_FILES[0],
    [selectedFilename]
  );

  const lines = useMemo(() => activeFile.content.split('\n'), [activeFile]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard blocked in iframe; ignore silently
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[290px_minmax(0,1fr)] gap-6 items-start">
      {/* File Explorer Sidebar */}
      <aside className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-4 py-3.5 border-b border-slate-200 flex items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Python Beta Files
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {PYTHON_PROJECT_FILES.length} executable modules &amp; docs
            </p>
          </div>
        </div>

        <nav className="divide-y divide-slate-100">
          {PYTHON_PROJECT_FILES.map((file) => {
            const isActive = file.filename === activeFile.filename;
            return (
              <button
                key={file.filename}
                type="button"
                onClick={() => onSelectFilename(file.filename)}
                className={`w-full text-left px-4 py-3 transition-colors flex items-start gap-2.5 ${
                  isActive
                    ? 'bg-emerald-50/80 text-emerald-950'
                    : 'bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                <FileCode2
                  className={`w-4 h-4 mt-0.5 shrink-0 ${
                    isActive ? 'text-emerald-700' : 'text-slate-400'
                  }`}
                />
                <div className="min-w-0">
                  <div className="font-mono text-xs font-medium truncate">
                    {file.filename}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    {file.stage}
                  </div>
                </div>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 bg-slate-50/70">
          <button
            type="button"
            onClick={() => downloadPythonProjectZip()}
            className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            Download All (.zip)
          </button>
        </div>
      </aside>

      {/* Code Viewer Stage */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden min-w-0">
        <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4 bg-slate-50/70">
          <div className="min-w-0">
            <div className="flex items-center gap-2.5 text-sm">
              <span className="font-mono font-semibold text-slate-900">
                {activeFile.filename}
              </span>
              <span className="text-slate-300" aria-hidden="true">
                ·
              </span>
              <span className="text-xs text-slate-500">
                {activeFile.stage}
              </span>
              <span className="text-slate-300" aria-hidden="true">
                ·
              </span>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                {lines.length} lines
              </span>
            </div>
            <p className="text-xs text-slate-600 mt-0.5">{activeFile.summary}</p>
          </div>

          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-600" />
                Copied
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                Copy File
              </>
            )}
          </button>
        </div>

        <div className="overflow-x-auto max-h-[700px] overflow-y-auto bg-[#0F172A] text-slate-100">
          <pre className="p-4 text-xs font-mono leading-relaxed">
            <code>
              {lines.map((line, i) => (
                <div key={i} className="table-row">
                  <span className="table-cell pr-4 text-right select-none text-slate-500 tabular-nums w-10">
                    {i + 1}
                  </span>
                  <span className="table-cell whitespace-pre">{line}</span>
                </div>
              ))}
            </code>
          </pre>
        </div>
      </section>
    </div>
  );
};
