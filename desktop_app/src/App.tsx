import { useState, useRef, useEffect } from 'react';
import { UploadCloud, Play, StopCircle, CheckCircle, Database, LayoutTemplate, HelpCircle } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

export default function App() {
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string>('');
  const [videoOsPath, setVideoOsPath] = useState<string>('');
  const [videoContext, setVideoContext] = useState<string>('Industrial kitchen; Subway sandwich preparation');

  // Live detections overlay
  type Detection = { label: string; conf: number; bbox: number[] };
  const [detections, setDetections] = useState<Detection[]>([]);
  const [editingDet, setEditingDet] = useState<{ idx: number; value: string } | null>(null);
  const [editedLabels, setEditedLabels] = useState<Record<number, string>>({});

  // Pipeline status
  const [isProcessing, setIsProcessing] = useState(false);
  const [progress, setProgress] = useState({ stage: '', percentage: 0 });
  const [sopContent, setSopContent] = useState<string | null>(null);
  const [analysisLogs, setAnalysisLogs] = useState<{ Timestamp: string, Action: string, Context: string }[]>([]);

  // Verification Modal
  const [verificationRequest, setVerificationRequest] = useState<{
    id: number,
    timestamp: number,
    bbox: number[],
    predictions: string[],
    image?: string
  } | null>(null);

  const [manualInput, setManualInput] = useState('');

  // Logs
  const [logs, setLogs] = useState<{ time: string, msg: string, image?: string }[]>([]);
  const logsEndRef = useRef<HTMLDivElement>(null);

  const videoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    // Scroll to bottom of logs
    if (logsEndRef.current) {
      logsEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [logs]);

  const BACKEND = 'http://localhost:3001';
  const sseRef = useRef<EventSource | null>(null);

  useEffect(() => {
    // Connect to SSE stream from Express backend
    const es = new EventSource(`${BACKEND}/events`);
    sseRef.current = es;

    es.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data);
        if (data.type === 'PROGRESS') {
          setProgress({ stage: data.stage || 'Analyzing...', percentage: data.percentage || 0 });
          // Sync video to the frame being analyzed
          if (data.timestamp != null && videoRef.current) {
            videoRef.current.currentTime = data.timestamp;
          }
        } else if (data.type === 'DETECTIONS') {
          setDetections(data.objects || []);
          if (data.timestamp != null && videoRef.current) {
            videoRef.current.currentTime = data.timestamp;
          }
        } else if (data.type === 'LOW_CONFIDENCE') {
          if (videoRef.current) {
            videoRef.current.currentTime = data.timestamp || 0;
            videoRef.current.pause();
          }
          setIsProcessing(false);
          setVerificationRequest(data);
        } else if (data.type === 'LOG') {
          const time = new Date().toTimeString().split(' ')[0];
          setLogs(prev => [...prev, { time, msg: data.msg, image: data.image }]);
        } else if (data.type === 'COMPLETE') {
          setIsProcessing(false);
          setDetections([]);
          setProgress({ stage: 'Analysis Complete!', percentage: 100 });
          // 1. Fetch Refined SOP Text
          fetch(`${BACKEND}/sop`)
            .then(r => r.text())
            .then(txt => {
              const parts = txt.split('=== RAW DATA LOG ===');
              setSopContent(parts[0].replace('=== GENERATED STANDARD OPERATING PROCEDURE (SOP) ===', '').trim());
            })
            .catch(() => setLogs(prev => [...prev, { time: new Date().toTimeString().split(' ')[0], msg: 'Could not fetch SOP text' }]));

          // 2. Fetch Structured Excel-Ready Logs
          fetch(`${BACKEND}/sop-log`)
            .then(r => r.json())
            .then(parsed => {
              setAnalysisLogs(parsed);
            })
            .catch(() => setLogs(prev => [...prev, { time: new Date().toTimeString().split(' ')[0], msg: 'Could not fetch Excel logs' }]));

          setLogs(prev => [...prev, { time: new Date().toTimeString().split(' ')[0], msg: `Pipeline finished (code ${data.code})` }]);
        }
      } catch (_) { }
    };

    es.onerror = () => {
      setLogs(prev => [...prev, { time: new Date().toTimeString().split(' ')[0], msg: 'Backend connection lost. Is the server running?' }]);
    };

    return () => { es.close(); };
  }, []);

  const handleVideoSelectClick = async () => {
    // Use Electron native dialog if available, else fall back
    if (window.api && window.api.selectVideoFile) {
      const p = await window.api.selectVideoFile();
      if (p) {
        setVideoOsPath(p);
        setVideoUrl(`file://${p}`);
        setVideoFile(new File([], p.split('\\').pop() || 'video.mp4', { type: 'video/mp4' }));
      }
    }
  };

  const handleStart = async () => {
    if (!videoFile) return;
    if (!videoContext || videoContext.length < 10) {
      alert("Please provide a brief description (at least 10 chars) for the AI Supervisor before starting.");
      return;
    }
    setIsProcessing(true);
    setSopContent(null);
    setLogs([]);
    setProgress({ stage: 'Sending briefing to Ollama...', percentage: 0 });

    try {
      await fetch(`${BACKEND}/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          videoPath: videoOsPath,
          context: videoContext
        }),
      });
    } catch (err) {
      setLogs(prev => [...prev, { time: new Date().toTimeString().split(' ')[0], msg: 'Could not reach backend server on port 3001' }]);
      setIsProcessing(false);
    }
  };

  const handleSaveLabel = async (idx: number, newLabel: string) => {
    setEditedLabels(prev => ({ ...prev, [idx]: newLabel }));
    setEditingDet(null);
    await fetch(`${BACKEND}/resume`, { method: 'POST' });
    if (videoRef.current) videoRef.current.play();
  };

  const submitVerification = async (answer: string) => {
    setVerificationRequest(null);
    setManualInput('');
    setIsProcessing(true);
    if (videoRef.current) videoRef.current.play();

    await fetch(`${BACKEND}/verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ answer }),
    });
  };

  return (
    <div className="h-screen w-screen bg-[#f4f5f7] flex flex-col font-sans text-[#172b4d]">

      {/* Header */}
      <header className="bg-white shadow border-b border-gray-200 px-6 py-4 flex items-center justify-between z-10">
        <div className="flex items-center gap-3">
          <div className="bg-[#0052cc] p-2 rounded-lg">
            <LayoutTemplate color="white" size={24} />
          </div>
          <div>
            <h1 className="text-xl font-bold m-0 tracking-tight text-[#0052cc]">Standard Operations System</h1>
            <p className="text-sm text-[#5e6c84] m-0">AI Model Vision Trainer</p>
          </div>
        </div>

        <div className="flex gap-4 items-center">
          {videoFile && (
            <button
              onClick={async () => {
                if (window.confirm("Stop current analysis and RESET?")) {
                  await fetch(`${BACKEND}/stop`, { method: 'POST' });
                  setIsProcessing(false);
                  setDetections([]);
                  setSopContent('');
                  setAnalysisLogs([]);
                  setProgress({ stage: 'Process Idle', percentage: 0 });
                  setLogs(prev => [...prev, { time: new Date().toLocaleTimeString(), msg: '🛑 RESET: System ready for new task.' }]);
                }
              }}
              className="bg-red-50 text-red-600 px-4 py-1.5 rounded-lg font-bold text-sm border border-red-200 hover:bg-red-100 transition-colors flex items-center gap-2"
            >
              <StopCircle size={18} /> RESET SYSTEM
            </button>
          )}

          {isProcessing ? (
            <span className="bg-blue-100 text-[#0052cc] px-4 py-1.5 rounded-full font-semibold text-sm animate-pulse border border-blue-200">
              Engine Active
            </span>
          ) : progress.percentage === 100 ? (
            <span className="bg-green-100 text-green-700 px-4 py-1.5 rounded-full font-semibold text-sm border border-green-200 flex items-center gap-2">
              <CheckCircle size={16} /> Extraction Complete
            </span>
          ) : (
            <span className="bg-gray-100 text-[#5e6c84] px-4 py-1.5 rounded-full font-semibold text-sm border border-gray-200">
              System Idle
            </span>
          )}
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 overflow-hidden grid grid-cols-1 md:grid-cols-3 gap-6 p-6">

        {/* Left Column: Video & Controls */}
        <div className="col-span-2 flex flex-col gap-6 overflow-y-auto">
          {/* Upload Zone */}
          {!videoFile && (
            <div onClick={handleVideoSelectClick} className="border-2 border-dashed border-[#4c9aff] bg-[#f4fbff] hover:bg-[#e6f4ff] transition-colors rounded-xl flex flex-col items-center justify-center h-[300px] cursor-pointer shadow-sm">
              <UploadCloud size={48} className="text-[#0052cc] mb-4" />
              <h2 className="text-lg font-bold text-[#0052cc] mb-2">Upload Video Source</h2>
              <p className="text-[#5e6c84] text-sm mb-4">Click to securely browse your local file system</p>
              <span className="bg-[#0052cc] text-white px-6 py-2 rounded-lg font-medium hover:bg-[#0747a6]">Select File</span>
            </div>
          )}

          {/* Video Player */}
          {videoFile && (
            <div className="relative bg-black rounded-xl overflow-hidden shadow-lg border border-gray-200 w-full" style={{ minHeight: '360px' }}>
              <video
                ref={videoRef}
                src={videoUrl}
                className="w-full h-auto max-h-[500px] object-contain"
                controls={!isProcessing}
              />

              {/* Live Detection Overlay */}
              {detections.length > 0 && (
                <div className="absolute top-0 left-0 w-full h-full pointer-events-none">
                  <svg width="100%" height="100%" style={{ position: 'absolute', top: 0, left: 0 }}>
                    {detections.map((det, i) => {
                      const [x1, y1, x2, y2] = det.bbox;
                      const color = det.conf < 0.45 ? '#ff4444' : '#00cc66';
                      return (
                        <rect key={i}
                          x={x1 + '%'} y={y1 + '%'}
                          width={(x2 - x1) + '%'} height={(y2 - y1) + '%'}
                          fill="none" stroke={color} strokeWidth="2"
                          strokeDasharray={det.conf < 0.45 ? '6,3' : 'none'}
                        />
                      );
                    })}
                  </svg>
                  <div className="absolute top-0 left-0 w-full h-full" style={{ pointerEvents: 'auto' }}>
                    {detections.map((det, i) => {
                      const [x1, y1, _x2] = det.bbox;
                      const displayLabel = editedLabels[i] || det.label;
                      const color = det.conf < 0.45 ? '#ff4444' : '#00cc66';
                      // Flip label to bottom if too close to top
                      const isTop = y1 < 5;
                      const labelTop = isTop ? (det.bbox[3] + '%') : `calc(${y1}% - 22px)`;
                      return (
                        <div key={i} style={{
                          position: 'absolute',
                          left: Math.max(0, Math.min(90, x1)) + '%',
                          top: labelTop,
                          zIndex: editingDet?.idx === i ? 50 : 10
                        }}>
                          {editingDet?.idx === i ? (
                            <div className="flex gap-1 bg-white border-2 border-blue-400 rounded shadow-2xl p-1 animate-in zoom-in-95">
                              <input
                                autoFocus
                                value={editingDet.value}
                                onChange={e => setEditingDet({ idx: i, value: e.target.value })}
                                className="text-xs px-2 py-1 border border-gray-300 rounded w-28 focus:outline-none focus:ring-1 focus:ring-blue-500"
                                onKeyDown={e => {
                                  if (e.key === 'Enter') handleSaveLabel(i, editingDet.value);
                                  if (e.key === 'Escape') {
                                    setEditingDet(null);
                                    fetch(`${BACKEND}/resume`, { method: 'POST' });
                                    if (videoRef.current) videoRef.current.play();
                                  }
                                }}
                              />
                              <button onClick={() => handleSaveLabel(i, editingDet.value)}
                                className="text-xs bg-[#0052cc] text-white px-2 rounded font-bold">OK</button>
                            </div>
                          ) : (
                            <span
                              onClick={() => {
                                setEditingDet({ idx: i, value: displayLabel });
                                fetch(`${BACKEND}/pause`, { method: 'POST' });
                                if (videoRef.current) videoRef.current.pause();
                              }}
                              title="Click to edit label"
                              className="text-white text-[10px] font-black px-1.5 py-0.5 rounded cursor-pointer select-none shadow-md ring-1 ring-black/20"
                              style={{ backgroundColor: color, opacity: 0.95 }}
                            >
                              {displayLabel.toUpperCase()} {Math.round(det.conf * 100)}%
                            </span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Verification highlight */}
              {verificationRequest && (
                <div className="absolute top-0 left-0 w-full h-full pointer-events-none">
                  <svg width="100%" height="100%">
                    <rect
                      x={verificationRequest.bbox[0] + '%'} y={verificationRequest.bbox[1] + '%'}
                      width={(verificationRequest.bbox[2] - verificationRequest.bbox[0]) + '%'}
                      height={(verificationRequest.bbox[3] - verificationRequest.bbox[1]) + '%'}
                      fill="rgba(0,82,204,0.1)" stroke="#0052cc" strokeWidth="3"
                    />
                  </svg>
                </div>
              )}
            </div>
          )}

          {/* Controls Card */}
          <div className="bg-white p-5 rounded-xl border border-gray-200 shadow-sm flex flex-col gap-4">
            <div className="flex justify-between items-center">
              <h2 className="font-bold text-lg text-[#172b4d] flex items-center gap-2">
                <Database size={20} className="text-[#4c9aff]" /> Pipeline Control
              </h2>
            </div>

            {/* MANDATORY AI Briefing — must fill before Execute */}
            <div className="bg-amber-50 border-2 border-amber-400 rounded-xl p-4">
              <label className="block text-[11px] font-black uppercase text-amber-700 mb-2 tracking-widest flex items-center gap-2">
                <HelpCircle size={14} /> Step 1: Brief the AI Supervisor (Required)
              </label>
              <textarea
                value={videoContext}
                onChange={(e) => setVideoContext(e.target.value)}
                placeholder="Describe what's happening: e.g. 'Subway sandwich prep. Worker placing cheese on patty. White slip 1480 is the order bill. Ignore shelves in background.'"
                className="w-full bg-white border border-amber-200 rounded-lg p-3 text-sm text-[#172b4d] focus:ring-2 focus:ring-amber-400 outline-none min-h-[90px] font-medium shadow-inner resize-none"
                disabled={isProcessing}
              />
              {videoContext.length > 0 && videoContext.length < 10 && (
                <p className="text-[10px] text-red-500 font-bold mt-1">Please write at least 10 characters.</p>
              )}
              {videoContext.length >= 10 && (
                <p className="text-[10px] text-green-600 font-bold mt-1">✓ AI Supervisor briefed. Ready to execute.</p>
              )}
            </div>

            {videoFile && !isProcessing && (
              <button
                onClick={handleStart}
                disabled={videoContext.length < 10}
                className="bg-[#0052cc] disabled:bg-gray-300 disabled:cursor-not-allowed hover:bg-[#0747a6] text-white font-bold py-2.5 px-6 rounded-lg transition-colors flex items-center gap-2 justify-center"
              >
                <Play size={18} /> Execute Analysis
              </button>
            )}
            {isProcessing && (
              <button disabled className="bg-gray-200 text-[#5e6c84] font-medium py-2 px-6 rounded-lg flex items-center gap-2 justify-center">
                <StopCircle size={18} /> Processing...
              </button>
            )}

            <div className="bg-[#f4f5f7] rounded-lg p-4">
              <div className="flex justify-between text-sm font-medium mb-2">
                <span className="text-[#0052cc]">{progress.stage || 'Idle'}</span>
                <span className="text-[#172b4d]">{Math.round(progress.percentage)}%</span>
              </div>
              <div className="h-2.5 bg-white rounded-full overflow-hidden border border-gray-200">
                <div
                  className="h-full bg-[#0052cc] transition-all duration-500"
                  style={{ width: `${progress.percentage}%` }}
                />
              </div>
            </div>

            {/* Inline Verification Panel — appears below progress, never covers video */}
            <AnimatePresence>
              {verificationRequest && (
                <motion.div
                  initial={{ opacity: 0, y: -10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  className="border-2 border-[#0052cc] rounded-xl p-3 bg-[#f0f6ff] shadow-xl"
                >
                  <div className="flex items-center justify-between mb-2">
                    <h3 className="font-bold text-[#0052cc] text-xs uppercase tracking-tighter flex items-center gap-1">
                      <HelpCircle size={14} /> Verification Hook
                    </h3>
                    <span className="text-[10px] bg-[#0052cc] text-white px-2 py-0.5 rounded font-black">PAUSED</span>
                  </div>

                  <div className="flex gap-3 items-center mb-3">
                    {verificationRequest.image && (
                      <div className="w-20 h-20 bg-white rounded-lg border-2 border-blue-200 overflow-hidden shadow-inner flex-shrink-0">
                        <img src={verificationRequest.image} className="w-full h-full object-cover" alt="Target" />
                      </div>
                    )}
                    <div className="flex-1">
                      <div className="grid grid-cols-2 gap-1.5 mb-2">
                        {verificationRequest.predictions.map((pred, i) => (
                          <button
                            key={i}
                            onClick={() => submitVerification(pred)}
                            className="bg-white hover:bg-[#0052cc] text-[#0052cc] hover:text-white border border-[#4c9aff] py-1 rounded text-[10px] font-black transition-all shadow-sm active:scale-95 uppercase"
                          >
                            {pred}
                          </button>
                        ))}
                        <button
                          onClick={() => submitVerification('IGNORE')}
                          className="bg-red-50 text-red-600 border border-red-200 hover:bg-red-600 hover:text-white font-black py-1 rounded text-[10px] transition-all uppercase col-span-2"
                        >
                          Ignore This Object
                        </button>
                      </div>
                    </div>
                  </div>

                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={manualInput}
                      onChange={e => setManualInput(e.target.value)}
                      placeholder="Custom label..."
                      className="flex-1 border border-gray-300 rounded py-1 px-2 text-[10px] focus:outline-none focus:ring-1 focus:ring-[#0052cc] text-[#172b4d] bg-white font-bold"
                      onKeyDown={e => { if (e.key === 'Enter' && manualInput) submitVerification(manualInput); }}
                    />
                    <button
                      onClick={() => { if (manualInput) submitVerification(manualInput); }}
                      disabled={!manualInput}
                      className="bg-[#0052cc] disabled:bg-gray-300 hover:bg-[#0747a6] text-white font-black py-1 px-3 rounded text-[10px] transition-colors uppercase"
                    >
                      Confirm
                    </button>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            {/* SOP Result View */}
            {sopContent && (
              <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-4 border-t border-gray-200 pt-6">
                <div className="flex items-center justify-between mb-4">
                  <h2 className="text-xl font-black text-[#172b4d] flex items-center gap-2 uppercase tracking-tighter">
                    <LayoutTemplate className="text-[#0052cc]" /> Refined SOP Instructions
                  </h2>
                  <button onClick={() => { setSopContent(null); setAnalysisLogs([]); }} className="text-xs text-[#5e6c84] hover:underline uppercase font-bold">Clear All</button>
                </div>
                <div className="bg-white border-2 border-[#0052cc]/20 rounded-xl p-6 font-sans text-sm shadow-sm leading-relaxed text-[#172b4d] mb-6">
                  {sopContent.split('\n').map((line, i) => (
                    <p key={i} className="mb-2 border-b border-gray-50 pb-1">
                      {line.startsWith('Step') ? <strong className="text-[#0052cc]">{line}</strong> : line}
                    </p>
                  ))}
                </div>

                {/* Built-in Log Sheet (Excel View) */}
                <div className="mt-8">
                  <h3 className="text-sm font-bold text-[#5e6c84] mb-3 uppercase tracking-widest flex items-center gap-2">
                    <Database size={16} /> Analysis Log Sheet (Excel Export Ready)
                  </h3>
                  <div className="bg-white rounded-xl border border-gray-200 overflow-hidden shadow-sm">
                    <table className="w-full text-left text-xs border-collapse">
                      <thead>
                        <tr className="bg-[#f4f5f7] border-b border-gray-200">
                          <th className="p-3 font-bold text-[#172b4d] border-r border-gray-200 w-24">TIMESTAMP</th>
                          <th className="p-3 font-bold text-[#172b4d]">ACTION IDENTIFIED</th>
                        </tr>
                      </thead>
                      <tbody>
                        {analysisLogs.map((log, i) => (
                          <tr key={i} className="border-b border-gray-100 hover:bg-blue-50 transition-colors">
                            <td className="p-3 font-mono text-[#0052cc] border-r border-gray-200">{log.Timestamp}</td>
                            <td className="p-3 text-[#172b4d] font-medium">{log.Action}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p className="text-[10px] text-[#5e6c84] mt-2 italic px-1">
                    Complete report saved locally at: D:\ashok\gen\sop_report.xlsx
                  </p>
                </div>
              </motion.div>
            )}
          </div>
        </div>

        {/* Right Column: Logs */}
        <div className="bg-[#172b4d] text-[#e0e6ed] rounded-xl flex flex-col shadow-lg border border-gray-300 overflow-hidden font-mono">
          <div className="bg-[#091e42] px-4 py-3 border-b border-gray-800 text-sm font-bold text-white tracking-widest">
            SYSTEM LOGS
          </div>
          <div className="p-4 flex-1 overflow-y-auto text-xs leading-relaxed">
            {logs.length === 0 ? (
              <div className="text-gray-500 italic">Waiting for pipeline execution...</div>
            ) : (
              logs.map((L, idx) => (
                <div key={idx} className={`mb-3 p-2 rounded border-l-2 ${L.msg.includes('✨') ? 'bg-[#253858] border-blue-400' : 'hover:bg-[#253858] border-transparent'}`}>
                  <div className="flex items-start gap-3">
                    {L.image && (
                      <div
                        className="w-16 h-16 rounded overflow-hidden border border-gray-600 bg-black cursor-zoom-in flex-shrink-0"
                        onClick={() => window.open(`data:image/jpeg;base64,${L.image}`)}
                      >
                        <img src={`data:image/jpeg;base64,${L.image}`} className="w-full h-full object-contain" alt="Discovery" />
                      </div>
                    )}
                    <div className="flex-1">
                      <span className="text-[#4c9aff] mr-3 font-bold">[{L.time}]</span>
                      <span className={L.msg.includes('✨') ? 'text-white font-bold' : ''}>{L.msg}</span>
                    </div>
                  </div>
                </div>
              ))
            )}
            <div ref={logsEndRef} />
          </div>
        </div>
      </main>



    </div>
  )
}
