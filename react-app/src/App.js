import React, { useEffect, useMemo, useRef, useState } from 'react';
import './App.css';

const API_BASE = 'http://localhost:5000';

// ─────────────────────────────────────────────────────────────────────────────
// WaveIcon (inline SVG)
// ─────────────────────────────────────────────────────────────────────────────
function WaveIcon({ className = 'w-6 h-6' }) {
  return (
    <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
      <path d="M2 12 Q6 4 10 12 Q14 20 18 12 Q20 8 22 12" />
    </svg>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Navbar
// ─────────────────────────────────────────────────────────────────────────────
function Navbar() {
  const scrollTo = (id) => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
  return (
    <nav className="fixed top-0 w-full z-50 bg-white/90 backdrop-blur-sm border-b border-gray-100 shadow-sm">
      <div className="max-w-6xl mx-auto px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="w-9 h-9 bg-blue-600 rounded-lg flex items-center justify-center">
            <WaveIcon className="w-5 h-5 text-white" />
          </div>
          <span className="text-xl font-bold text-gray-900">ARNN</span>
        </div>
        <div className="hidden md:flex items-center gap-6 text-sm font-medium text-gray-600">
          <button onClick={() => scrollTo('how-it-works')} className="hover:text-blue-600 transition-colors">How it works</button>
          <button onClick={() => scrollTo('features')} className="hover:text-blue-600 transition-colors">Features</button>
          <button onClick={() => scrollTo('demo')} className="hover:text-blue-600 transition-colors">Try it</button>
          <button onClick={() => scrollTo('studio')} className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors">
            Studio
          </button>
        </div>
      </div>
    </nav>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Hero Section
// ─────────────────────────────────────────────────────────────────────────────
function HeroSection() {
  const scrollTo = (id) => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
  return (
    <section className="relative min-h-screen flex flex-col items-center justify-center px-4 py-24 pt-28 overflow-hidden">
      <div className="absolute inset-0 bg-gradient-to-b from-blue-50 via-white to-white -z-10" />
      <div className="absolute inset-0 -z-10 opacity-40">
        <svg className="w-full h-full" viewBox="0 0 1200 400" preserveAspectRatio="none">
          <defs>
            <linearGradient id="wg" x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor="#3b82f6" stopOpacity="0.15" />
              <stop offset="100%" stopColor="#3b82f6" stopOpacity="0" />
            </linearGradient>
          </defs>
          <path d="M0,200 Q300,100 600,200 T1200,200 L1200,400 L0,400 Z" fill="url(#wg)" />
          <path d="M0,250 Q300,150 600,250 T1200,250 L1200,400 L0,400 Z" fill="url(#wg)" opacity="0.5" />
        </svg>
      </div>

      <div className="max-w-4xl mx-auto text-center space-y-8">
        <div className="flex justify-center">
          <div className="w-20 h-20 bg-blue-600 rounded-2xl flex items-center justify-center shadow-lg">
            <WaveIcon className="w-10 h-10 text-white" />
          </div>
        </div>

        <div className="space-y-4">
          <h1 className="text-5xl md:text-7xl font-bold text-gray-900 leading-tight tracking-tight">
            Audio Intelligence
            <br />
            <span className="text-blue-600">Powered by Wave Physics</span>
          </h1>
          <p className="text-xl md:text-2xl text-gray-500 max-w-3xl mx-auto leading-relaxed">
            ARNN combines acoustic resonance principles with neural processing to classify
            audio with unprecedented accuracy — no traditional deep learning required.
          </p>
        </div>

        <div className="flex flex-col sm:flex-row items-center justify-center gap-4 pt-4">
          <button
            onClick={() => scrollTo('demo')}
            className="inline-flex items-center gap-2 px-8 py-4 bg-blue-600 text-white rounded-xl font-semibold hover:bg-blue-700 transition-colors shadow-lg"
          >
            Try the Model →
          </button>
          <button
            onClick={() => scrollTo('how-it-works')}
            className="inline-flex items-center gap-2 px-8 py-4 bg-gray-100 text-gray-900 rounded-xl font-semibold hover:bg-gray-200 transition-colors border border-gray-200"
          >
            Learn More
          </button>
        </div>

        <div className="pt-8 text-sm text-gray-500 space-y-2">
          <p className="font-semibold text-gray-600">Built for researchers and developers</p>
          <div className="flex items-center justify-center gap-3 text-xs">
            <span>✓ Physics-based</span>
            <span className="text-gray-300">|</span>
            <span>✓ Lightweight</span>
            <span className="text-gray-300">|</span>
            <span>✓ Accurate</span>
            <span className="text-gray-300">|</span>
            <span>✓ Open Source</span>
          </div>
        </div>
      </div>

      <div className="absolute bottom-8 left-1/2 -translate-x-1/2 animate-bounce">
        <svg className="w-6 h-6 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 14l-7 7m0 0l-7-7m7 7V3" />
        </svg>
      </div>
    </section>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// How It Works
// ─────────────────────────────────────────────────────────────────────────────
function HowItWorks() {
  const steps = [
    { n: 1, icon: '📡', title: 'Audio Capture', desc: 'Acoustic signals are captured and decomposed into spectral excitation patterns using learnable wave operators.' },
    { n: 2, icon: '〰️', title: 'Wave Analysis', desc: 'The ARNN wave equation propagates signals through resonant cavities, extracting harmonic and interference patterns.' },
    { n: 3, icon: '🧠', title: 'Multi-Scale Processing', desc: 'Three hierarchical ARNNv2 blocks process features at different temporal scales via 4× pooling stages.' },
    { n: 4, icon: '✅', title: 'Classification', desc: 'Global pooling collapses temporal features into a class prediction with confidence scores.' },
  ];

  return (
    <section id="how-it-works" className="py-20 px-4 bg-gray-50">
      <div className="max-w-6xl mx-auto">
        <div className="text-center mb-16">
          <h2 className="text-4xl md:text-5xl font-bold text-gray-900 mb-4">How ARNN Works</h2>
          <p className="text-lg text-gray-500 max-w-2xl mx-auto">
            A physics-inspired pipeline processes audio step by step with transparent, interpretable stages.
          </p>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          {steps.map((step, i) => (
            <div key={i} className="relative">
              {i < steps.length - 1 && (
                <div className="hidden lg:block absolute top-14 -right-3 w-6 h-0.5 bg-blue-300 z-10" />
              )}
              <div className="bg-white rounded-2xl p-8 h-full border border-gray-100 hover:border-blue-300 transition-colors hover:shadow-md">
                <div className="w-12 h-12 rounded-full bg-blue-600 text-white font-bold text-lg flex items-center justify-center mb-4">
                  {step.n}
                </div>
                <div className="text-3xl mb-4">{step.icon}</div>
                <h3 className="text-xl font-bold text-gray-900 mb-3">{step.title}</h3>
                <p className="text-gray-500 leading-relaxed text-sm">{step.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Features Section
// ─────────────────────────────────────────────────────────────────────────────
function FeaturesSection() {
  const features = [
    { icon: '🎤', title: 'Speech Recognition', desc: 'Detect and classify speech, voice commands, and vocal characteristics using wave-based resonance analysis.', tag: 'Speech & Audio', tagColor: 'bg-blue-100 text-blue-700 border-blue-200' },
    { icon: '🌿', title: 'Environmental Sounds', desc: 'Identify traffic, rain, wind and urban noise with high precision — perfect for acoustic monitoring systems.', tag: 'Environmental', tagColor: 'bg-green-100 text-green-700 border-green-200' },
    { icon: '🎵', title: 'Music & Instruments', desc: 'Classify musical instruments, detect melodies, and analyze harmonic content with acoustic resonance.', tag: 'Music Detection', tagColor: 'bg-purple-100 text-purple-700 border-purple-200' },
    { icon: '⚠️', title: 'Anomaly Detection', desc: 'Detect unusual audio patterns in acoustic environments for real-time safety monitoring.', tag: 'Safety', tagColor: 'bg-orange-100 text-orange-700 border-orange-200' },
    { icon: '⚡', title: 'Lightweight & Fast', desc: 'Physics-based approach means smaller models, faster inference, and lower computational requirements.', tag: 'Performance', tagColor: 'bg-amber-100 text-amber-700 border-amber-200' },
    { icon: '🏆', title: 'Custom Training', desc: 'Train your own ARNN model on any custom dataset — right from the browser with live progress tracking.', tag: 'Customizable', tagColor: 'bg-indigo-100 text-indigo-700 border-indigo-200' },
  ];

  return (
    <section id="features" className="py-20 px-4 bg-white">
      <div className="max-w-6xl mx-auto">
        <div className="text-center mb-16">
          <h2 className="text-4xl md:text-5xl font-bold text-gray-900 mb-4">Features & Benefits</h2>
          <p className="text-lg text-gray-500 max-w-2xl mx-auto">
            ARNN delivers powerful audio classification across diverse use cases with physics-based accuracy.
          </p>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {features.map((f, i) => (
            <div key={i} className="group bg-white rounded-2xl p-8 border border-gray-100 hover:border-blue-300 transition-all hover:shadow-lg">
              <div className={`inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-semibold border mb-4 ${f.tagColor}`}>
                <div className="w-1.5 h-1.5 rounded-full bg-current opacity-60 inline-block" />
                {f.tag}
              </div>
              <div className="text-4xl mb-4">{f.icon}</div>
              <h3 className="text-xl font-bold text-gray-900 mb-3">{f.title}</h3>
              <p className="text-gray-500 leading-relaxed">{f.desc}</p>
            </div>
          ))}
        </div>
        <div className="mt-16 bg-gradient-to-r from-blue-50 to-blue-100 rounded-2xl p-12 border border-blue-200 text-center">
          <h3 className="text-2xl font-bold text-gray-900 mb-3">Why Choose ARNN?</h3>
          <p className="text-gray-500 max-w-2xl mx-auto mb-6">
            Traditional deep learning requires massive datasets and compute. ARNN uses wave physics
            to achieve superior results with less data and faster inference.
          </p>
          <div className="flex flex-wrap items-center justify-center gap-4 text-sm text-gray-700">
            <span className="flex items-center gap-2"><span className="w-2 h-2 rounded-full bg-blue-600 inline-block" />Physics-based accuracy</span>
            <span className="text-gray-300">•</span>
            <span className="flex items-center gap-2"><span className="w-2 h-2 rounded-full bg-blue-600 inline-block" />Minimal training data</span>
            <span className="text-gray-300">•</span>
            <span className="flex items-center gap-2"><span className="w-2 h-2 rounded-full bg-blue-600 inline-block" />Edge-ready deployment</span>
          </div>
        </div>
      </div>
    </section>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Footer
// ─────────────────────────────────────────────────────────────────────────────
function Footer() {
  return (
    <footer className="bg-gray-900 text-white py-12 px-4">
      <div className="max-w-6xl mx-auto">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-8 mb-8">
          <div>
            <div className="flex items-center gap-2 mb-4">
              <div className="w-10 h-10 bg-white/10 rounded-lg flex items-center justify-center">
                <WaveIcon className="w-6 h-6 text-white" />
              </div>
              <span className="text-xl font-bold">ARNN</span>
            </div>
            <p className="text-sm text-gray-400">Acoustic Resonance Neural Network — audio intelligence powered by wave physics.</p>
          </div>
          <div>
            <h4 className="font-semibold mb-4 text-gray-200">Architecture</h4>
            <ul className="space-y-2 text-sm text-gray-400">
              <li>SpectralExcitation</li><li>ARNNv2Block × 3</li><li>WaveOperator</li><li>GlobalPoolClassifier</li>
            </ul>
          </div>
          <div>
            <h4 className="font-semibold mb-4 text-gray-200">Datasets</h4>
            <ul className="space-y-2 text-sm text-gray-400">
              <li>Custom Audio</li><li>UrbanSound8K</li><li>Free Spoken Digit</li><li>Speech Commands</li>
            </ul>
          </div>
          <div>
            <h4 className="font-semibold mb-4 text-gray-200">Resources</h4>
            <ul className="space-y-2 text-sm text-gray-400">
              <li><a href="https://github.com/blackprince2002/ARNN" target="_blank" rel="noopener noreferrer" className="hover:text-white transition-colors">GitHub →</a></li>
              <li>Architecture Docs</li>
              <li>Research Methodology</li>
            </ul>
          </div>
        </div>
        <div className="border-t border-gray-800 pt-8 text-center text-sm text-gray-500">
          © {new Date().getFullYear()} ARNN — Acoustic Resonance Neural Network. Open Source.
        </div>
      </div>
    </footer>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Main App
// ─────────────────────────────────────────────────────────────────────────────
function App() {
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState('');
  const [selectedClass, setSelectedClass] = useState('');
  const [newDatasetName, setNewDatasetName] = useState('my_lab_dataset');
  const [newDatasetClasses, setNewDatasetClasses] = useState('up,down,left,right');
  const [recordMode, setRecordMode] = useState(null);
  const [isRecording, setIsRecording] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState('Ready.');
  const [errorMessage, setErrorMessage] = useState('');
  const [predictionResult, setPredictionResult] = useState(null);
  const [testResult, setTestResult] = useState(null);
  const [trainStatus, setTrainStatus] = useState({ active_job: null, log: [], result: null });
  const [trainConfig, setTrainConfig] = useState({ epochs: 30, batch_size: 8, learning_rate: 0.001, model_size: 'v3_small', train_split: 0.8 });
  const [availableModels, setAvailableModels] = useState([]);
  const [selectedInferenceModel, setSelectedInferenceModel] = useState('');

  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const audioContextRef = useRef(null);
  const analyserRef = useRef(null);
  const waveformBufferRef = useRef(null);
  const animationRef = useRef(null);
  const canvasRef = useRef(null);
  const demoCanvasRef = useRef(null);

  const selectedDatasetMeta = useMemo(() => datasets.find((d) => d.name === selectedDataset) || null, [datasets, selectedDataset]);
  const availableClasses = useMemo(() => selectedDatasetMeta?.classes?.map((c) => c.name) || [], [selectedDatasetMeta]);

  useEffect(() => { fetchDatasets(); fetchModels(); }, []);
  useEffect(() => { if (!selectedDataset && datasets.length > 0) setSelectedDataset(datasets[0].name); }, [datasets, selectedDataset]);
  useEffect(() => {
    if (availableClasses.length === 0) { setSelectedClass(''); return; }
    if (!availableClasses.includes(selectedClass)) setSelectedClass(availableClasses[0]);
  }, [availableClasses, selectedClass]);
  useEffect(() => {
    const timer = setInterval(async () => {
      try {
        const res = await fetch(`${API_BASE}/api/train/status`);
        const data = await res.json();
        setTrainStatus((prev) => { if (prev.active_job && !data.active_job) fetchModels(); return data; });
      } catch {}
    }, 2000);
    return () => clearInterval(timer);
  }, []);
  useEffect(() => () => cleanupRecordingResources(), []);

  const fetchDatasets = async () => {
    try { const res = await fetch(`${API_BASE}/api/datasets`); const data = await res.json(); setDatasets(data.datasets || []); }
    catch { setErrorMessage('Failed to load datasets. Ensure backend is running.'); }
  };
  const fetchModels = async () => {
    try { const res = await fetch(`${API_BASE}/api/models`); const data = await res.json(); setAvailableModels(data.models || []); } catch {}
  };
  const createDataset = async () => {
    const classList = newDatasetClasses.split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);
    if (!newDatasetName.trim() || classList.length < 2) { setErrorMessage('Dataset name and at least two classes are required.'); return; }
    try {
      setErrorMessage(''); setStatusMessage('Creating dataset...');
      const res = await fetch(`${API_BASE}/api/datasets/create`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: newDatasetName.trim(), classes: classList }) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to create dataset.');
      setStatusMessage(`Dataset ${data.dataset.name} created.`);
      await fetchDatasets(); setSelectedDataset(data.dataset.name); setSelectedClass(data.dataset.classes[0]?.name || '');
    } catch (err) { setErrorMessage(err.message); }
  };
  const updateTrainConfig = (field, value) => setTrainConfig((prev) => ({ ...prev, [field]: value }));
  const startTraining = async () => {
    if (!selectedDataset) { setErrorMessage('Select a dataset before training.'); return; }
    try {
      setErrorMessage(''); setStatusMessage('Training started...');
      const res = await fetch(`${API_BASE}/api/train/start`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dataset: selectedDataset, epochs: Number(trainConfig.epochs), batch_size: Number(trainConfig.batch_size), learning_rate: Number(trainConfig.learning_rate), model_size: trainConfig.model_size, train_split: Number(trainConfig.train_split) }) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Training failed to start.');
      setTrainStatus((prev) => ({ ...prev, active_job: data.job })); setStatusMessage('Training is running. Monitor live logs below.');
    } catch (err) { setErrorMessage(err.message); }
  };
  const runTest = async () => {
    if (!selectedDataset) { setErrorMessage('Select a dataset before testing.'); return; }
    try {
      setErrorMessage(''); setStatusMessage('Running model test...');
      const res = await fetch(`${API_BASE}/api/test/run`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dataset: selectedDataset, batch_size: Number(trainConfig.batch_size), train_split: Number(trainConfig.train_split) }) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Test failed.');
      setTestResult(data); setStatusMessage(`Test complete: ${data.accuracy}% accuracy.`);
    } catch (err) { setErrorMessage(err.message); }
  };

  const startRecording = async (mode, targetCanvas) => {
    try {
      setErrorMessage(''); setRecordMode(mode); chunksRef.current = []; setPredictionResult(null); setIsBusy(false);
      let stream;
      try { stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } }); }
      catch { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
      streamRef.current = stream;
      const audioContext = new (window.AudioContext || window.webkitAudioContext)();
      audioContextRef.current = audioContext;
      const source = audioContext.createMediaStreamSource(stream);
      const analyser = audioContext.createAnalyser();
      analyser.fftSize = 1024; source.connect(analyser);
      analyserRef.current = analyser; waveformBufferRef.current = new Uint8Array(analyser.frequencyBinCount);
      drawWaveform(targetCanvas || canvasRef.current);
      mediaRecorderRef.current = new MediaRecorder(stream);
      mediaRecorderRef.current.ondataavailable = (e) => { if (e.data.size > 0) chunksRef.current.push(e.data); };
      mediaRecorderRef.current.onstop = async () => {
        setIsRecording(false); setIsBusy(true);
        const blob = new Blob(chunksRef.current, { type: 'audio/wav' });
        if (mode === 'dataset') await uploadSample(blob); else await classifySample(blob);
        setIsBusy(false); cleanupRecordingResources();
      };
      mediaRecorderRef.current.start(); setIsRecording(true); setStatusMessage('🔴 Recording — auto-stops in 2s...');
      setTimeout(() => { if (mediaRecorderRef.current?.state === 'recording') mediaRecorderRef.current.stop(); }, 2000);
    } catch { setErrorMessage('Microphone permission denied or unavailable.'); cleanupRecordingResources(); }
  };

  const stopRecording = () => mediaRecorderRef.current?.stop();

  const uploadSample = async (blob) => {
    if (!selectedDataset || !selectedClass) { setErrorMessage('Select dataset and class before saving sample.'); return; }
    try {
      const { audio, sampleRate } = await decodeBlobToAudioArray(blob);
      const res = await fetch(`${API_BASE}/api/datasets/sample`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dataset: selectedDataset, class_name: selectedClass, sample_rate: sampleRate, audio }) });
      const data = await safeParseJson(res);
      if (!res.ok) throw new Error(data.error || 'Failed to save sample.');
      setStatusMessage(`Saved sample to ${data.class_name}. Total: ${data.samples_in_class}`); await fetchDatasets();
    } catch (err) { setErrorMessage(err.message); }
  };

  const classifySample = async (blob) => {
    try {
      const { audio, sampleRate } = await decodeBlobToAudioArray(blob);
      const res = await fetch(`${API_BASE}/api/classify`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dataset: selectedInferenceModel ? undefined : (selectedDataset || undefined), model_file: selectedInferenceModel || undefined, sample_rate: sampleRate, audio }) });
      const data = await safeParseJson(res);
      if (!res.ok) throw new Error(data.error || 'Inference failed.');
      setPredictionResult({ prediction: data.prediction, confidence: data.confidence, processingTime: data.processing_time_ms, classProbabilities: data.class_probabilities || {} });
      setStatusMessage(`Predicted: ${data.prediction} (${(data.confidence * 100).toFixed(1)}%)`);
    } catch (err) { setErrorMessage(err.message || 'Failed to fetch'); }
  };

  const decodeBlobToAudioArray = async (blob) => {
    const arrayBuffer = await blob.arrayBuffer();
    const context = new (window.AudioContext || window.webkitAudioContext)();
    try { const decoded = await context.decodeAudioData(arrayBuffer.slice(0)); return { sampleRate: decoded.sampleRate, audio: Array.from(decoded.getChannelData(0)) }; }
    finally { await context.close(); }
  };

  const safeParseJson = async (res) => {
    const text = await res.text();
    try { return JSON.parse(text); } catch { return { error: text || 'Server returned non-JSON response.' }; }
  };

  const drawWaveform = (canvas) => {
    const analyser = analyserRef.current; const dataArray = waveformBufferRef.current;
    if (!canvas || !analyser || !dataArray) return;
    const ctx = canvas.getContext('2d'); const { width, height } = canvas;
    const draw = () => {
      animationRef.current = requestAnimationFrame(draw);
      analyser.getByteTimeDomainData(dataArray);
      ctx.clearRect(0, 0, width, height);
      const grad = ctx.createLinearGradient(0, 0, width, 0);
      grad.addColorStop(0, '#2563eb'); grad.addColorStop(0.5, '#7c3aed'); grad.addColorStop(1, '#2563eb');
      ctx.lineWidth = 2.5; ctx.strokeStyle = grad; ctx.beginPath();
      const slice = width / dataArray.length; let x = 0;
      for (let i = 0; i < dataArray.length; i++) {
        const y = (dataArray[i] / 128.0) * height / 2;
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); x += slice;
      }
      ctx.lineTo(width, height / 2); ctx.stroke();
    };
    draw();
  };

  const cleanupRecordingResources = () => {
    if (animationRef.current) { cancelAnimationFrame(animationRef.current); animationRef.current = null; }
    streamRef.current?.getTracks().forEach((t) => t.stop()); streamRef.current = null;
    audioContextRef.current?.close(); audioContextRef.current = null;
    analyserRef.current = null; waveformBufferRef.current = null;
  };

  return (
    <div className="min-h-screen bg-white font-sans">
      <Navbar />

      {/* ── Hero ── */}
      <HeroSection />

      {/* ── How It Works ── */}
      <HowItWorks />

      {/* ── Features ── */}
      <FeaturesSection />

      {/* ── Demo Section (real API) ── */}
      <section id="demo" className="py-20 px-4 bg-gradient-to-b from-white to-blue-50">
        <div className="max-w-4xl mx-auto">
          <div className="text-center mb-12">
            <h2 className="text-4xl md:text-5xl font-bold text-gray-900 mb-4">Try the Model</h2>
            <p className="text-lg text-gray-500">Record audio and see how ARNN classifies it in real-time. Powered by wave physics.</p>
          </div>

          <div className="bg-white rounded-3xl border border-gray-100 p-8 md:p-12 shadow-lg shadow-blue-600/10">
            {/* Model selector */}
            <div className="flex items-center gap-3 mb-8 p-4 bg-gray-50 rounded-xl border border-gray-100">
              <span className="text-sm font-semibold text-gray-600 shrink-0">Model:</span>
              <select value={selectedInferenceModel} onChange={(e) => setSelectedInferenceModel(e.target.value)} className="flex-1 text-sm bg-transparent border-none outline-none text-gray-700">
                <option value="">— Auto (use selected dataset) —</option>
                {availableModels.map((m) => (<option key={m.name} value={m.name}>{m.label} [{m.class_names?.join(', ')}]</option>))}
              </select>
              <button onClick={fetchModels} className="text-blue-600 hover:text-blue-700 text-sm font-medium">↻ Refresh</button>
            </div>

            {/* Waveform */}
            <div className={`mb-8 rounded-2xl overflow-hidden border-2 transition-colors ${isRecording ? 'border-red-400 bg-red-50/30' : 'border-gray-100 bg-gray-50'}`}>
              <canvas ref={demoCanvasRef} width={640} height={120} className="w-full" />
            </div>

            {/* Buttons */}
            <div className="flex flex-col sm:flex-row items-center justify-center gap-4 mb-6">
              <button disabled={isRecording || isBusy} onClick={() => startRecording('infer', demoCanvasRef.current)}
                className="inline-flex items-center gap-2 px-8 py-4 bg-blue-600 text-white rounded-xl font-semibold hover:bg-blue-700 transition-colors shadow-lg disabled:opacity-50 disabled:cursor-not-allowed">
                🎤 Record &amp; Classify
              </button>
              <button disabled={!isRecording} onClick={stopRecording}
                className="inline-flex items-center gap-2 px-8 py-4 bg-red-500 text-white rounded-xl font-semibold hover:bg-red-600 transition-colors disabled:opacity-40 disabled:cursor-not-allowed">
                ⏹ Stop
              </button>
            </div>
            <p className="text-center text-sm text-gray-400 mb-8">
              {isRecording ? '🔴 Recording in progress — click Stop when done' : isBusy ? '⚡ Analyzing with wave physics...' : 'Click Record, speak clearly, then click Stop'}
            </p>

            {/* Prediction result */}
            {predictionResult && (
              <div className="bg-gradient-to-br from-blue-50 to-blue-100 rounded-2xl p-8 border border-blue-200">
                <div className="flex items-start gap-4">
                  <span className="text-3xl mt-1">✅</span>
                  <div className="flex-1">
                    <p className="text-xs font-semibold text-gray-500 uppercase tracking-widest mb-1">Top Prediction</p>
                    <h3 className="text-3xl font-bold text-gray-900 mb-4">{predictionResult.prediction}</h3>
                    <div className="mb-2 flex items-end gap-2">
                      <span className="text-sm font-semibold text-gray-600">Confidence</span>
                      <span className="text-xl font-bold text-blue-600">{(predictionResult.confidence * 100).toFixed(1)}%</span>
                      <span className="text-xs text-gray-400 ml-auto">{predictionResult.processingTime} ms</span>
                    </div>
                    <div className="w-full bg-blue-200 rounded-full h-3 mb-6">
                      <div className="bg-blue-600 h-3 rounded-full transition-all duration-500" style={{ width: `${predictionResult.confidence * 100}%` }} />
                    </div>
                    {Object.keys(predictionResult.classProbabilities).length > 0 && (
                      <div className="space-y-2">
                        <p className="text-xs font-semibold text-gray-500 uppercase tracking-widest mb-2">All Classes</p>
                        {Object.entries(predictionResult.classProbabilities).map(([label, prob]) => (
                          <div key={label} className="flex items-center gap-3">
                            <span className="text-sm text-gray-700 w-28 truncate">{label}</span>
                            <div className="flex-1 bg-white/60 rounded-full h-2">
                              <div className="bg-blue-400 h-2 rounded-full" style={{ width: `${prob * 100}%` }} />
                            </div>
                            <span className="text-xs text-gray-500 w-12 text-right">{(prob * 100).toFixed(1)}%</span>
                          </div>
                        ))}
                      </div>
                    )}
                    <button onClick={() => setPredictionResult(null)} className="mt-6 px-6 py-2 bg-white border border-gray-200 text-gray-700 rounded-xl text-sm font-semibold hover:bg-gray-50 transition-colors">
                      Record Another
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="mt-12 grid grid-cols-1 md:grid-cols-3 gap-6 text-center">
            {[{ label: 'Supported Format', value: 'WAV (via microphone)' }, { label: 'Processing Time', value: '< 2 seconds' }, { label: 'Architecture', value: 'v3 Multi-Scale ARNN' }].map((item, i) => (
              <div key={i}>
                <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mb-2">{item.label}</p>
                <p className="text-lg font-semibold text-gray-700">{item.value}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── ARNN Studio ── */}
      <section id="studio" className="py-20 px-4 bg-gray-50">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-12">
            <h2 className="text-4xl md:text-5xl font-bold text-gray-900 mb-4">ARNN Studio</h2>
            <p className="text-lg text-gray-500">Build datasets, train models, and test results — all in one place.</p>
          </div>

          {(statusMessage || errorMessage) && (
            <div className={`mb-6 px-5 py-3 rounded-xl text-sm font-medium flex items-center justify-between ${errorMessage ? 'bg-red-50 border border-red-200 text-red-700' : 'bg-blue-50 border border-blue-200 text-blue-700'}`}>
              <span>{errorMessage || statusMessage}</span>
              {errorMessage && <button onClick={() => setErrorMessage('')} className="ml-3 opacity-60 hover:opacity-100">✕</button>}
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Dataset Studio */}
            <div className="bg-white rounded-2xl border border-gray-100 p-6 shadow-sm">
              <h3 className="text-lg font-bold text-gray-900 mb-5 flex items-center gap-2">
                <span className="w-7 h-7 bg-blue-100 rounded-lg flex items-center justify-center text-sm">📁</span>
                Dataset Studio
              </h3>
              <label className="block text-xs font-semibold text-gray-400 uppercase tracking-widest mb-1">Active Dataset</label>
              <select value={selectedDataset} onChange={(e) => setSelectedDataset(e.target.value)} className="w-full mb-4 px-3 py-2 rounded-lg border border-gray-200 text-sm text-gray-700 bg-gray-50 focus:outline-none focus:border-blue-400">
                {datasets.map((d) => (<option key={d.name} value={d.name}>{d.name} ({d.total_samples} samples)</option>))}
              </select>
              <label className="block text-xs font-semibold text-gray-400 uppercase tracking-widest mb-1">Create New</label>
              <input value={newDatasetName} onChange={(e) => setNewDatasetName(e.target.value)} placeholder="dataset name" className="w-full mb-2 px-3 py-2 rounded-lg border border-gray-200 text-sm bg-gray-50 focus:outline-none focus:border-blue-400" />
              <input value={newDatasetClasses} onChange={(e) => setNewDatasetClasses(e.target.value)} placeholder="classes comma separated" className="w-full mb-3 px-3 py-2 rounded-lg border border-gray-200 text-sm bg-gray-50 focus:outline-none focus:border-blue-400" />
              <button onClick={createDataset} className="w-full py-2 bg-blue-600 text-white rounded-lg text-sm font-semibold hover:bg-blue-700 transition-colors">Create Dataset</button>
              {availableClasses.length > 0 && (
                <div className="mt-4">
                  <label className="block text-xs font-semibold text-gray-400 uppercase tracking-widest mb-2">Target Class</label>
                  <div className="flex flex-wrap gap-2">
                    {availableClasses.map((cls) => (
                      <button key={cls} onClick={() => setSelectedClass(cls)}
                        className={`px-3 py-1 rounded-full text-xs font-semibold border transition-colors ${selectedClass === cls ? 'bg-blue-600 text-white border-blue-600' : 'bg-gray-50 text-gray-600 border-gray-200 hover:border-blue-300'}`}>
                        {cls}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Wave Capture */}
            <div className="bg-white rounded-2xl border border-gray-100 p-6 shadow-sm">
              <h3 className="text-lg font-bold text-gray-900 mb-5 flex items-center gap-2">
                <span className="w-7 h-7 bg-purple-100 rounded-lg flex items-center justify-center text-sm">🌊</span>
                Wave Capture
              </h3>
              <div className={`mb-4 rounded-xl overflow-hidden border-2 transition-colors ${isRecording ? 'border-red-400 bg-red-50/30' : 'border-gray-100 bg-gray-50'}`}>
                <canvas ref={canvasRef} width={400} height={80} className="w-full" />
              </div>
              <div className="space-y-2 mb-4">
                <button disabled={isRecording || isBusy} onClick={() => startRecording('dataset', canvasRef.current)} className="w-full py-2 border border-blue-200 text-blue-700 rounded-lg text-sm font-semibold hover:bg-blue-50 transition-colors disabled:opacity-50 disabled:cursor-not-allowed">📁 Record To Class</button>
                <button disabled={isRecording || isBusy} onClick={() => startRecording('infer', canvasRef.current)} className="w-full py-2 bg-blue-600 text-white rounded-lg text-sm font-semibold hover:bg-blue-700 transition-colors disabled:opacity-50 disabled:cursor-not-allowed">🎤 Record &amp; Infer</button>
                <button disabled={!isRecording} onClick={stopRecording} className="w-full py-2 bg-red-500 text-white rounded-lg text-sm font-semibold hover:bg-red-600 transition-colors disabled:opacity-40 disabled:cursor-not-allowed">⏹ Stop Recording</button>
              </div>
              <p className="text-xs text-gray-400 text-center">
                {isRecording ? '🔴 Recording — click Stop when done' : isBusy ? '⚡ Processing...' : 'Click Record, speak, then Stop'}
              </p>
            </div>

            {/* Training Controls */}
            <div className="bg-white rounded-2xl border border-gray-100 p-6 shadow-sm">
              <h3 className="text-lg font-bold text-gray-900 mb-5 flex items-center gap-2">
                <span className="w-7 h-7 bg-green-100 rounded-lg flex items-center justify-center text-sm">⚙️</span>
                Training Controls
              </h3>
              <div className="space-y-3 mb-4">
                {[{ label: 'Epochs', field: 'epochs', type: 'number', min: 1 }, { label: 'Batch Size', field: 'batch_size', type: 'number', min: 1 }, { label: 'Learning Rate', field: 'learning_rate', type: 'number', step: 0.0001 }, { label: 'Train Split', field: 'train_split', type: 'number', min: 0.1, max: 0.95, step: 0.05 }].map(({ label, field, ...p }) => (
                  <div key={field} className="flex items-center gap-3">
                    <label className="text-xs font-semibold text-gray-400 w-24 shrink-0">{label}</label>
                    <input {...p} value={trainConfig[field]} onChange={(e) => updateTrainConfig(field, e.target.value)} className="flex-1 px-3 py-1.5 rounded-lg border border-gray-200 text-sm bg-gray-50 focus:outline-none focus:border-blue-400" />
                  </div>
                ))}
                <div className="flex items-center gap-3">
                  <label className="text-xs font-semibold text-gray-400 w-24 shrink-0">Model</label>
                  <select value={trainConfig.model_size} onChange={(e) => updateTrainConfig('model_size', e.target.value)} className="flex-1 px-3 py-1.5 rounded-lg border border-gray-200 text-sm bg-gray-50 focus:outline-none focus:border-blue-400">
                    <option value="tiny">tiny (v1)</option>
                    <option value="small">small (v1)</option>
                    <option value="v2_tiny">tiny (v2)</option>
                    <option value="v2_small">small (v2)</option>
                    <option value="v3_tiny">tiny (v3 ★)</option>
                    <option value="v3_small">small (v3 ★)</option>
                  </select>
                </div>
              </div>
              <div className="flex gap-2 mb-4">
                <button onClick={startTraining} className="flex-1 py-2 bg-green-600 text-white rounded-lg text-sm font-semibold hover:bg-green-700 transition-colors">▶ Train</button>
                <button onClick={runTest} className="flex-1 py-2 border border-gray-200 text-gray-700 rounded-lg text-sm font-semibold hover:bg-gray-50 transition-colors">Test</button>
                <button onClick={fetchDatasets} className="px-3 py-2 border border-gray-200 text-gray-500 rounded-lg text-sm hover:bg-gray-50 transition-colors">↻</button>
              </div>
              {trainStatus.active_job && (
                <div className="mb-3 h-1.5 bg-gray-100 rounded-full overflow-hidden">
                  <div className="h-full bg-green-500 rounded-full animate-pulse transition-all" style={{ width: `${trainStatus.active_job?.progress || 30}%` }} />
                </div>
              )}
              <div className="bg-gray-900 rounded-xl p-3 h-32 overflow-y-auto font-mono text-xs">
                {(trainStatus.log || []).length === 0
                  ? <div className="text-gray-600">Training logs will appear here...</div>
                  : (trainStatus.log || []).slice(-12).map((line, i) => (<div key={i} className="text-green-400 leading-relaxed">{line}</div>))}
              </div>
            </div>
          </div>

          {/* Results */}
          {(predictionResult || (trainStatus.result && !trainStatus.result.error) || testResult) && (
            <div className="mt-6 grid grid-cols-1 md:grid-cols-3 gap-6">
              {predictionResult && (
                <div className="bg-white rounded-2xl border border-blue-200 p-6 shadow-sm">
                  <p className="text-xs font-bold text-gray-400 uppercase tracking-widest mb-3">Inference Result</p>
                  <p className="text-2xl font-bold text-gray-900 mb-1">{predictionResult.prediction}</p>
                  <p className="text-blue-600 font-semibold mb-3">{(predictionResult.confidence * 100).toFixed(1)}% confidence</p>
                  <div className="w-full bg-gray-100 rounded-full h-2 mb-3">
                    <div className="bg-blue-600 h-2 rounded-full" style={{ width: `${predictionResult.confidence * 100}%` }} />
                  </div>
                  <p className="text-xs text-gray-400">{predictionResult.processingTime} ms</p>
                </div>
              )}
              {trainStatus.result && !trainStatus.result.error && (
                <div className="bg-white rounded-2xl border border-green-200 p-6 shadow-sm">
                  <p className="text-xs font-bold text-gray-400 uppercase tracking-widest mb-3">Training Result</p>
                  <p className="text-2xl font-bold text-gray-900 mb-1">{trainStatus.result.best_test_accuracy}%</p>
                  <p className="text-green-600 font-semibold mb-1">Best Test Accuracy</p>
                  <p className="text-sm text-gray-400">Final: {trainStatus.result.final_test_accuracy}%</p>
                </div>
              )}
              {testResult && (
                <div className="bg-white rounded-2xl border border-purple-200 p-6 shadow-sm">
                  <p className="text-xs font-bold text-gray-400 uppercase tracking-widest mb-3">Test Result</p>
                  <p className="text-2xl font-bold text-gray-900 mb-1">{testResult.accuracy}%</p>
                  <p className="text-purple-600 font-semibold mb-1">Accuracy</p>
                  <p className="text-sm text-gray-400">Loss: {testResult.loss} | Samples: {testResult.samples}</p>
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      <Footer />
    </div>
  );
}

export default App;

