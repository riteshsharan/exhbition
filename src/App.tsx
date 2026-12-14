import { useState } from 'react';
import { Download } from 'lucide-react';
import { AnalyserWorkspace } from './components/AnalyserWorkspace';
import { AuditAndPlanView } from './components/AuditAndPlanView';
import { PythonCodeView } from './components/PythonCodeView';
import { SetupGuideView } from './components/SetupGuideView';
import { downloadPythonProjectZip } from './lib/pythonProjectBundle';

type ActiveTab = 'analyser' | 'audit' | 'code' | 'setup';

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('analyser');
  const [selectedPythonFile, setSelectedPythonFile] =
    useState<string>('penalty_booth.py');

  const handleOpenPythonFile = (filename: string) => {
    setSelectedPythonFile(filename);
    setActiveTab('code');
  };

  const navItems: Array<{ id: ActiveTab; label: string }> = [
    { id: 'analyser', label: 'Analyser' },
    { id: 'audit', label: 'Audit & Plan' },
    { id: 'code', label: 'Python Code' },
    { id: 'setup', label: 'Setup Guide' },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-[#0F172A]">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-xs border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          {/* Zone 1: Single text wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('analyser')}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Penalty Kick Analyser
          </button>

          {/* Zone 2: 4 concise single-line text nav links */}
          <nav
            aria-label="Primary navigation"
            className="flex items-center gap-6 overflow-x-auto"
          >
            {navItems.map((item) => {
              const isCurrent = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`text-sm font-medium whitespace-nowrap shrink-0 py-1 border-b-2 transition-colors ${
                    isCurrent
                      ? 'border-emerald-600 text-slate-900'
                      : 'border-transparent text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 primary action */}
          <div className="shrink-0">
            <button
              type="button"
              onClick={() => downloadPythonProjectZip()}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Download Python Booth
            </button>
          </div>
        </div>
      </header>

      {/* Main Workspace Container */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-6">
        {/* Clean unboxed context strip */}
        <div className="flex flex-wrap items-baseline justify-between gap-3 mb-6 pb-4 border-b border-slate-200">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-slate-900">
              {activeTab === 'analyser' && 'Live Two-Post Penalty Kick Booth'}
              {activeTab === 'audit' && 'Code Audit, Architecture & Phased Plan'}
              {activeTab === 'code' && 'Python Booth & Prototype Source Files'}
              {activeTab === 'setup' && 'Windows 11 & Stationary Camera Setup'}
            </h1>
            <p className="text-xs text-slate-500 mt-1">
              Football penalties only · Two-post goal line (left post, then right post) · GOAL / WIDE / MISS · Result, Power &amp; Placement breakdown
            </p>
          </div>

          <div className="text-xs text-slate-500 font-mono">
            penalty_booth.py · Two-Post Goal Line · Speed Bands · Coaching Tips · Intel i3-1215U CPU
          </div>
        </div>

        {activeTab === 'analyser' && <AnalyserWorkspace />}
        {activeTab === 'audit' && (
          <AuditAndPlanView onOpenPythonFile={handleOpenPythonFile} />
        )}
        {activeTab === 'code' && (
          <PythonCodeView
            selectedFilename={selectedPythonFile}
            onSelectFilename={setSelectedPythonFile}
          />
        )}
        {activeTab === 'setup' && <SetupGuideView />}
      </main>

      {/* Quiet minimal footer */}
      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="max-w-[1440px] mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>
            Football Penalty Kick Analyser — School Exhibition Beta Prototype
          </span>
          <span>
            2D single-camera measurements · Calibrate reference length before interpreting physical km/h
          </span>
        </div>
      </footer>
    </div>
  );
}
