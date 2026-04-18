# ARNN Voice Recognition - React Frontend

A beautiful, white-themed React web application for the Acoustic Resonance Neural Network (ARNN) voice recognition system. Say "UP" or "DOWN" and let the ARNN predict your voice command!

## Features

✨ **White-themed minimalist UI** with purple and red accents
🎤 **Real-time voice recording** with microphone access
🧠 **ARNN model integration** for instant predictions
📊 **Visual features display** showing all 5 ARNN input values
🌊 **Resonance spectrum visualization** with frequency analysis
📱 **Fully responsive design** for desktop, tablet, and mobile
⚡ **Fast processing** under 1 second per prediction
🎨 **Smooth animations** and beautiful transitions

## Prerequisites

- **Node.js** (16.x or higher) - [Download](https://nodejs.org/)
- **Python Flask backend** running on `http://localhost:5000`
- **Microphone/headset** for voice input

## Quick Start

### 1. Install Dependencies

From the `react-app` directory:

```bash
npm install
```

### 2. Start the Development Server

```bash
npm start
```

This opens http://localhost:3000 in your browser.

### 3. Verify Backend is Running

Make sure your Flask ARNN backend is running:

```bash
cd ..
python app.py
```

Should output:
```
* Running on http://127.0.0.1:5000
```

### 4. Test the Application

1. **Click "Start Listening"** - Browser will ask for microphone permission
2. **Say "UP" or "DOWN"** clearly and naturally
3. **Click "Stop & Process"** - audio is sent to the backend
4. **See results** - Prediction, confidence, features, and resonance spectrum

## Usage

### Recording

- **Start Listening**: Begins audio recording via your microphone
- **Stop & Process**: Stops recording and sends audio to the ARNN model
- **Pulsing indicator**: Shows when recording is active

### Results Display

After processing, you'll see:

- **Prediction**: 🔼 UP (purple) or 🔽 DOWN (red)
- **Confidence**: Percentage certainty (0-100%)
- **Processing Time**: How long the ARNN took to process
- **Features**: 5 values the ARNN model uses:
  - Energy: Overall loudness
  - Variance: Pitch variation
  - Peak Frequency: Main frequency component
  - Low Freq Energy: Energy in low frequencies
  - High Freq Energy: Energy in high frequencies
- **Resonance Spectrum**: 4 resonance modes visualized as bars

## Architecture

### Frontend (React)

- **State Management**: React Hooks (useState, useRef, useEffect)
- **Audio Capture**: MediaRecorder API + getUserMedia
- **Communication**: Fetch API with CORS
- **Styling**: Pure CSS with no external dependencies
- **Responsive**: Mobile-first design with breakpoints at 768px and 480px

### Backend Integration

Connects to Flask `/api/classify` endpoint:

```
POST /api/classify
Content-Type: multipart/form-data

Response:
{
  "prediction": "UP",
  "confidence": 0.95,
  "processingTime": 432,
  "features": [0.45, 0.32, 125.5, 0.18, 0.22],
  "resonanceSpectrum": {
    "modes": [150, 350, 750, 1150],
    "energies": [0.12, 0.34, 0.56, 0.89]
  }
}
```

## Color Scheme

- **Background**: Light gradient (#f5f5f5 → #ffffff)
- **Cards**: White (#ffffff) with light borders (#e5e5e5)
- **Primary (UP)**: Purple (#667eea)
- **Secondary (DOWN)**: Red (#ff4757)
- **Text**: Dark gray (#1a1a1a)
- **Accents**: Purple gradient (#667eea → #764ba2)

## Troubleshooting

### Microphone Not Working
- Check browser permissions (Settings → Privacy & Security → Microphone)
- Allow this website to access your microphone
- Test microphone in system settings

### No Results/Connection Error
- Verify Flask backend is running on port 5000
- Check browser console (F12) for network errors
- Ensure CORS is enabled in Flask app

### Predictions Are Wrong
- Re-record dataset with clear voice
- Retrain ARNN model with more samples
- Check microphone levels (should be normalized)

### Styling Issues
- Clear browser cache (Ctrl+Shift+Delete)
- Restart development server (npm start)
- Check App.css is imported in App.js

## Building for Production

```bash
npm run build
```

Creates optimized build in `build/` directory.

## Deployment Options

### Option 1: Serve React from Flask
1. Build React: `npm run build`
2. Copy `build/` contents to Flask static folder
3. Update Flask to serve index.html

### Option 2: Deploy Separately
- **Frontend**: Vercel, Netlify, GitHub Pages
- **Backend**: Heroku, Railway, Render

## API Reference

### POST /api/classify

**Request:**
```
multipart/form-data
  - audio: WAV audio blob
```

**Response:**
```json
{
  "prediction": "UP" | "DOWN",
  "confidence": 0-1,
  "processingTime": milliseconds,
  "features": [energy, variance, peak_freq, low_freq, high_freq],
  "resonanceSpectrum": {
    "modes": [freq1, freq2, freq3, freq4],
    "energies": [e1, e2, e3, e4]
  }
}
```

## Project Structure

```
react-app/
├── public/
│   └── index.html       # HTML template
├── src/
│   ├── App.js           # Main React component
│   ├── App.css          # Styling (white theme)
│   ├── index.js         # React entry point
│   └── index.css        # Global styles
├── package.json         # Dependencies
└── README.md           # This file
```

## Technologies

- **React 18**: Modern UI framework
- **Web Audio API**: Audio recording
- **Fetch API**: Backend communication
- **CSS Grid & Flexbox**: Responsive layout
- **MediaRecorder API**: Audio capture

## License

This project is part of the ARNN (Acoustic Resonance Neural Network) research.

## Support

For issues or questions:
1. Check browser console for errors
2. Verify backend is running and accessible
3. Test microphone permissions
4. Clear cache and restart

---

**Ready to recognize voices!** 🎤✨
