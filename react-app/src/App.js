import React, { useEffect, useMemo, useRef, useState } from 'react';
import './App.css';

const API_BASE = 'http://localhost:5000';

function App() {
  const [datasets, setDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState('');
  const [selectedClass, setSelectedClass] = useState('');
  const [newDatasetName, setNewDatasetName] = useState('my_lab_dataset');
  const [newDatasetClasses, setNewDatasetClasses] = useState('up,down,left,right');
  const [recordMode, setRecordMode] = useState(null);
  const [isRecording, setIsRecording] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState('Ready for full workflow.');
  const [errorMessage, setErrorMessage] = useState('');
  const [predictionResult, setPredictionResult] = useState(null);
  const [testResult, setTestResult] = useState(null);
  const [trainStatus, setTrainStatus] = useState({ active_job: null, log: [], result: null });
  const [trainConfig, setTrainConfig] = useState({
    epochs: 30,
    batch_size: 8,
    learning_rate: 0.001,
    model_size: 'v3_small',
    train_split: 0.8,
  });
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

  const selectedDatasetMeta = useMemo(
    () => datasets.find((item) => item.name === selectedDataset) || null,
    [datasets, selectedDataset]
  );

  const availableClasses = useMemo(
    () => selectedDatasetMeta?.classes?.map((c) => c.name) || [],
    [selectedDatasetMeta]
  );

  useEffect(() => {
    fetchDatasets();
    fetchModels();
  }, []);

  useEffect(() => {
    if (!selectedDataset && datasets.length > 0) {
      setSelectedDataset(datasets[0].name);
    }
  }, [datasets, selectedDataset]);

  useEffect(() => {
    if (availableClasses.length === 0) {
      setSelectedClass('');
      return;
    }
    if (!availableClasses.includes(selectedClass)) {
      setSelectedClass(availableClasses[0]);
    }
  }, [availableClasses, selectedClass]);

  useEffect(() => {
    const timer = setInterval(async () => {
      try {
        const response = await fetch(`${API_BASE}/api/train/status`);
        const data = await response.json();
        setTrainStatus((prev) => {
          // If a running job just completed, refresh the models list
          if (prev.active_job && !data.active_job) {
            fetchModels();
          }
          return data;
        });
      } catch (err) {
        // Skip transient poll errors.
      }
    }, 2000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    return () => {
      cleanupRecordingResources();
    };
  }, []);

  const fetchDatasets = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/datasets`);
      const data = await response.json();
      setDatasets(data.datasets || []);
    } catch (err) {
      setErrorMessage('Failed to load datasets. Ensure backend is running.');
    }
  };

  const fetchModels = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/models`);
      const data = await response.json();
      setAvailableModels(data.models || []);
    } catch (err) {
      // Non-critical — silently ignore
    }
  };

  const createDataset = async () => {
    const classList = newDatasetClasses
      .split(',')
      .map((item) => item.trim().toLowerCase())
      .filter(Boolean);

    if (!newDatasetName.trim() || classList.length < 2) {
      setErrorMessage('Dataset name and at least two classes are required.');
      return;
    }

    try {
      setErrorMessage('');
      setStatusMessage('Creating dataset...');
      const response = await fetch(`${API_BASE}/api/datasets/create`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: newDatasetName.trim(),
          classes: classList,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || 'Failed to create dataset.');
      }

      setStatusMessage(`Dataset ${data.dataset.name} created.`);
      await fetchDatasets();
      setSelectedDataset(data.dataset.name);
      setSelectedClass(data.dataset.classes[0]?.name || '');
    } catch (err) {
      setErrorMessage(err.message);
    }
  };

  const updateTrainConfig = (field, value) => {
    setTrainConfig((prev) => ({ ...prev, [field]: value }));
  };

  const startTraining = async () => {
    if (!selectedDataset) {
      setErrorMessage('Select a dataset before training.');
      return;
    }

    try {
      setErrorMessage('');
      setStatusMessage('Training started...');

      const response = await fetch(`${API_BASE}/api/train/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: selectedDataset,
          epochs: Number(trainConfig.epochs),
          batch_size: Number(trainConfig.batch_size),
          learning_rate: Number(trainConfig.learning_rate),
          model_size: trainConfig.model_size,
          train_split: Number(trainConfig.train_split),
        }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || 'Training failed to start.');
      }

      setTrainStatus((prev) => ({ ...prev, active_job: data.job }));
      setStatusMessage('Training is running. Monitor live logs below.');
    } catch (err) {
      setErrorMessage(err.message);
    }
  };

  const runTest = async () => {
    if (!selectedDataset) {
      setErrorMessage('Select a dataset before testing.');
      return;
    }

    try {
      setErrorMessage('');
      setStatusMessage('Running model test...');
      const response = await fetch(`${API_BASE}/api/test/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: selectedDataset,
          batch_size: Number(trainConfig.batch_size),
          train_split: Number(trainConfig.train_split),
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || 'Test failed.');
      }

      setTestResult(data);
      setStatusMessage(`Test complete: ${data.accuracy}% accuracy.`);
    } catch (err) {
      setErrorMessage(err.message);
    }
  };

  const startRecording = async (mode) => {
    try {
      setErrorMessage('');
      setRecordMode(mode);
      chunksRef.current = [];
      setPredictionResult(null);
      setIsBusy(false);

      // Try to get clean audio, but fall back to defaults if browser doesn't support
      const constraints = {
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        }
      };
      
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia(constraints);
      } catch {
        // Fallback to simple audio if advanced constraints fail
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      }
      streamRef.current = stream;

      const audioContext = new (window.AudioContext || window.webkitAudioContext)();
      audioContextRef.current = audioContext;
      const source = audioContext.createMediaStreamSource(stream);
      const analyser = audioContext.createAnalyser();
      analyser.fftSize = 1024;
      source.connect(analyser);
      analyserRef.current = analyser;
      waveformBufferRef.current = new Uint8Array(analyser.frequencyBinCount);
      drawWaveform();

      mediaRecorderRef.current = new MediaRecorder(stream);
      mediaRecorderRef.current.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      mediaRecorderRef.current.onstop = async () => {
        setIsRecording(false);
        setIsBusy(true);

        const blob = new Blob(chunksRef.current, { type: 'audio/wav' });
        if (mode === 'dataset') {
          await uploadSample(blob);
        } else {
          await classifySample(blob);
        }

        setIsBusy(false);
        cleanupRecordingResources();
      };

      mediaRecorderRef.current.start();
      setIsRecording(true);
      setStatusMessage('🔴 RECORDING - auto-stops in 2s...');

      // Auto-stop after 2 seconds
      setTimeout(() => {
        if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
          mediaRecorderRef.current.stop();
        }
      }, 2000);
      
    } catch (err) {
      setErrorMessage('Microphone permission denied or unavailable.');
      cleanupRecordingResources();
    }
  };

  const stopRecording = () => {
    if (!mediaRecorderRef.current) {
      return;
    }
    mediaRecorderRef.current.stop();
  };

  const uploadSample = async (blob) => {
    if (!selectedDataset || !selectedClass) {
      setErrorMessage('Select dataset and class before saving sample.');
      return;
    }

    try {
      const { audio, sampleRate } = await decodeBlobToAudioArray(blob);

      const response = await fetch(`${API_BASE}/api/datasets/sample`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: selectedDataset,
          class_name: selectedClass,
          sample_rate: sampleRate,
          audio,
        }),
      });

      const data = await safeParseJson(response);
      if (!response.ok) {
        throw new Error(data.error || 'Failed to save sample.');
      }

      setStatusMessage(`Saved sample to ${data.class_name}. Total in class: ${data.samples_in_class}`);
      await fetchDatasets();
    } catch (err) {
      setErrorMessage(err.message);
    }
  };

  const classifySample = async (blob) => {
    try {
      const { audio, sampleRate } = await decodeBlobToAudioArray(blob);

      const response = await fetch(`${API_BASE}/api/classify`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: selectedInferenceModel ? undefined : (selectedDataset || undefined),
          model_file: selectedInferenceModel || undefined,
          sample_rate: sampleRate,
          audio,
        }),
      });

      const data = await safeParseJson(response);
      if (!response.ok) {
        throw new Error(data.error || 'Inference failed.');
      }

      setPredictionResult({
        prediction: data.prediction,
        confidence: data.confidence,
        processingTime: data.processing_time_ms,
        classProbabilities: data.class_probabilities || {},
      });
      setStatusMessage(`Predicted ${data.prediction} with ${(data.confidence * 100).toFixed(1)}% confidence.`);
    } catch (err) {
      setErrorMessage(err.message || 'Failed to fetch');
    }
  };

  const decodeBlobToAudioArray = async (blob) => {
    const arrayBuffer = await blob.arrayBuffer();
    const context = new (window.AudioContext || window.webkitAudioContext)();
    try {
      const decoded = await context.decodeAudioData(arrayBuffer.slice(0));
      const channelData = decoded.getChannelData(0);
      return {
        sampleRate: decoded.sampleRate,
        audio: Array.from(channelData),
      };
    } finally {
      await context.close();
    }
  };

  const safeParseJson = async (response) => {
    const text = await response.text();
    try {
      return JSON.parse(text);
    } catch (err) {
      return { error: text || 'Server returned non-JSON response.' };
    }
  };

  const drawWaveform = () => {
    const canvas = canvasRef.current;
    const analyser = analyserRef.current;
    const dataArray = waveformBufferRef.current;

    if (!canvas || !analyser || !dataArray) {
      return;
    }

    const context = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;

    const draw = () => {
      animationRef.current = requestAnimationFrame(draw);
      analyser.getByteTimeDomainData(dataArray);

      context.clearRect(0, 0, width, height);

      const gradient = context.createLinearGradient(0, 0, width, 0);
      gradient.addColorStop(0, '#0ea5e9');
      gradient.addColorStop(0.5, '#f97316');
      gradient.addColorStop(1, '#ef4444');

      context.lineWidth = 3;
      context.strokeStyle = gradient;
      context.beginPath();

      const sliceWidth = width / dataArray.length;
      let x = 0;

      for (let i = 0; i < dataArray.length; i += 1) {
        const v = dataArray[i] / 128.0;
        const y = (v * height) / 2;
        if (i === 0) {
          context.moveTo(x, y);
        } else {
          context.lineTo(x, y);
        }
        x += sliceWidth;
      }

      context.lineTo(width, height / 2);
      context.stroke();
    };

    draw();
  };

  const cleanupRecordingResources = () => {
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (audioContextRef.current) {
      audioContextRef.current.close();
      audioContextRef.current = null;
    }

    analyserRef.current = null;
    waveformBufferRef.current = null;
  };

  return (
    <div className="app">
      <div className="aurora aurora-one"></div>
      <div className="aurora aurora-two"></div>

      <header className="hero">
        <h1>ARNN Studio</h1>
        <p>Build dataset, train model, test results, and run live voice inference from one modern frontend.</p>
        <div className="status-chip">{statusMessage}</div>
        {errorMessage && <div className="error-banner">{errorMessage}</div>}
      </header>

      <main className="dashboard-grid">
        <section className="panel panel-datasets">
          <h2>Dataset Studio</h2>
          <label>Choose dataset</label>
          <select value={selectedDataset} onChange={(e) => setSelectedDataset(e.target.value)}>
            {datasets.map((dataset) => (
              <option key={dataset.name} value={dataset.name}>
                {dataset.name} ({dataset.total_samples} samples)
              </option>
            ))}
          </select>

          <label>Create new dataset</label>
          <input
            value={newDatasetName}
            onChange={(e) => setNewDatasetName(e.target.value)}
            placeholder="dataset name"
          />
          <input
            value={newDatasetClasses}
            onChange={(e) => setNewDatasetClasses(e.target.value)}
            placeholder="classes comma separated"
          />
          <button className="btn" onClick={createDataset}>Create Dataset</button>

          <div className="class-pills">
            {availableClasses.map((cls) => (
              <button
                key={cls}
                className={`pill ${selectedClass === cls ? 'pill-active' : ''}`}
                onClick={() => setSelectedClass(cls)}
              >
                {cls}
              </button>
            ))}
          </div>
        </section>

        <section className="panel panel-capture">
          <h2>Wave Capture</h2>
          <p>Record to dataset class or run direct model inference.</p>
          <canvas ref={canvasRef} width={640} height={180} className={`wave-canvas ${isRecording ? 'wave-live' : ''}`}></canvas>

          <div className="inference-model-row">
            <label>Inference Model</label>
            <select
              value={selectedInferenceModel}
              onChange={(e) => setSelectedInferenceModel(e.target.value)}
              className="model-select"
            >
              <option value="">— Auto (use dataset) —</option>
              {availableModels.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.label} [{m.class_names.join(', ')}]
                </option>
              ))}
            </select>
            <button className="btn btn-sm" onClick={fetchModels} title="Refresh model list">↻</button>
          </div>

          <div className="capture-actions">
            <button className="btn" disabled={isRecording || isBusy} onClick={() => startRecording('dataset')}>
              📁 Record To Class
            </button>
            <button className="btn btn-alt" disabled={isRecording || isBusy} onClick={() => startRecording('infer')}>
              🎤 Record For Inference
            </button>
            <button className="btn btn-stop" disabled={!isRecording} onClick={stopRecording}>
              ⏹ Stop Recording
            </button>
          </div>
          <p className="recording-hint">
            {isRecording ? '🔴 Recording in progress - Click STOP when finished speaking' : 'Click Record, speak clearly, then click Stop'}
          </p>

          <div className="recording-tag">
            {isRecording ? `Recording mode: ${recordMode}` : isBusy ? 'Processing audio...' : 'Idle'}
          </div>
        </section>

        <section className="panel panel-training">
          <h2>Training Controls</h2>
          <div className="form-grid">
            <label>Epochs</label>
            <input type="number" min="1" value={trainConfig.epochs} onChange={(e) => updateTrainConfig('epochs', e.target.value)} />

            <label>Batch Size</label>
            <input type="number" min="1" value={trainConfig.batch_size} onChange={(e) => updateTrainConfig('batch_size', e.target.value)} />

            <label>Learning Rate</label>
            <input type="number" step="0.0001" value={trainConfig.learning_rate} onChange={(e) => updateTrainConfig('learning_rate', e.target.value)} />

            <label>Model Size</label>
            <select value={trainConfig.model_size} onChange={(e) => updateTrainConfig('model_size', e.target.value)}>
              <option value="tiny">tiny (v1)</option>
              <option value="small">small (v1)</option>
              <option value="v2_tiny">tiny (v2 — novel layers)</option>
              <option value="v2_small">small (v2 — novel layers)</option>
              <option value="v3_tiny">tiny (v3 — multi-scale)</option>
              <option value="v3_small">small (v3 — multi-scale)</option>
            </select>

            <label>Train Split</label>
            <input type="number" min="0.1" max="0.95" step="0.05" value={trainConfig.train_split} onChange={(e) => updateTrainConfig('train_split', e.target.value)} />
          </div>

          <div className="action-row">
            <button className="btn" onClick={startTraining}>Start Training</button>
            <button className="btn btn-alt" onClick={runTest}>Run Test</button>
            <button className="btn btn-alt" onClick={fetchDatasets}>Refresh Data</button>
          </div>

          <div className="progress-wrap">
            <div className="progress-bar" style={{ width: `${trainStatus.active_job?.progress || 0}%` }}></div>
          </div>

          <div className="log-box">
            {(trainStatus.log || []).slice(-8).map((line, index) => (
              <div key={`${index}-${line}`} className="log-line">{line}</div>
            ))}
          </div>
        </section>

        <section className="panel panel-results">
          <h2>Results</h2>
          {predictionResult ? (
            <div className="result-card">
              <div className="result-title">Prediction: {predictionResult.prediction}</div>
              <div>Confidence: {(predictionResult.confidence * 100).toFixed(2)}%</div>
              <div>Processing: {predictionResult.processingTime} ms</div>
              {Object.entries(predictionResult.classProbabilities).length > 0 && (
                <div className="prob-grid">
                  {Object.entries(predictionResult.classProbabilities).map(([label, prob]) => (
                    <div key={label} className="prob-item">
                      <span>{label}</span>
                      <span>{(prob * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <p>No inference yet.</p>
          )}

          {trainStatus.result && !trainStatus.result.error && (
            <div className="result-card">
              <div className="result-title">Latest Training</div>
              <div>Best Test Accuracy: {trainStatus.result.best_test_accuracy}%</div>
              <div>Final Test Accuracy: {trainStatus.result.final_test_accuracy}%</div>
            </div>
          )}

          {testResult && (
            <div className="result-card">
              <div className="result-title">Manual Test</div>
              <div>Accuracy: {testResult.accuracy}%</div>
              <div>Loss: {testResult.loss}</div>
              <div>Samples: {testResult.samples}</div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
