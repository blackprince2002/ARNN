"""
ARNN Inference Module - Python Implementation
Converts MATLAB ARNN to Python for web application
"""

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq

class ARNNClassifier:
    """Acoustic Resonant Neural Network Classifier"""
    
    def __init__(self):
        # ARNN parameters (from your trained model)
        self.fs = 1000  # Sample rate (Hz)
        self.L = 1000   # Signal length
        self.c = 1.2    # Wave speed
        self.damping = 0.08
        
        # Resonance parameters
        self.resonance_freqs = [150, 350, 750, 1150]  # Hz
        self.Q_values = [15, 20, 18, 22]
        
        # Classifier weights (will be loaded from trained model)
        self.w = None
        self.b = None
        self.X_mean = None
        self.X_std = None
        
    def preprocess_audio(self, audio, fs_orig):
        """
        Preprocess audio to ARNN input format
        
        Args:
            audio: numpy array of audio samples
            fs_orig: original sample rate
            
        Returns:
            preprocessed audio array (1000 samples at 1000 Hz)
        """
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = audio[:, 0]
        
        # Resample to target sample rate if needed
        if fs_orig != self.fs:
            num_samples = int(len(audio) * self.fs / fs_orig)
            audio = signal.resample(audio, num_samples)
        
        # Trim or pad to target length
        if len(audio) > self.L:
            audio = audio[:self.L]
        else:
            audio = np.pad(audio, (0, self.L - len(audio)), mode='constant')
        
        # Normalize
        audio = audio / (np.max(np.abs(audio)) + 1e-6)
        
        return audio
    
    def wave_operator(self, signal):
        """
        Apply wave operator (Laplacian)
        
        Args:
            signal: input audio signal
            
        Returns:
            processed signal with wave operator applied
        """
        # Compute Laplacian using finite differences
        laplacian = np.zeros_like(signal)
        dx = 1.0 / self.fs
        
        for i in range(1, len(signal) - 1):
            laplacian[i] = (signal[i-1] - 2*signal[i] + signal[i+1]) / (dx**2)
        
        # Apply damping
        u = signal * (1 - self.damping) + self.c**2 * laplacian * 0.01
        
        return u
    
    def lorentzian_filter(self, freqs, f0, Q):
        """
        Lorentzian resonance filter
        
        Args:
            freqs: frequency array
            f0: resonant frequency (Hz)
            Q: quality factor
            
        Returns:
            filter frequency response
        """
        H = Q / ((freqs - f0)**2 + Q**2)
        H = H / np.max(H)  # Normalize
        return H
    
    def apply_resonance_bank(self, signal):
        """
        Apply resonance filter bank
        
        Args:
            signal: input signal
            
        Returns:
            resonance-filtered output (sum of all modes)
        """
        # FFT of signal
        signal_fft = fft(signal)
        freqs = fftfreq(len(signal), 1/self.fs)
        
        # Apply each resonance mode
        resonance_output = np.zeros_like(signal)
        
        for f0, Q in zip(self.resonance_freqs, self.Q_values):
            # Create Lorentzian filter
            H = self.lorentzian_filter(np.abs(freqs), f0, Q)
            
            # Apply filter in frequency domain
            filtered_fft = signal_fft * H
            
            # Convert back to time domain
            filtered = np.real(np.fft.ifft(filtered_fft))
            
            # Add to output
            resonance_output += filtered
        
        return resonance_output
    
    def extract_features(self, audio):
        """
        Extract 5D ARNN feature vector
        
        Args:
            audio: preprocessed audio signal (1000 samples)
            
        Returns:
            features: 5-dimensional feature vector
        """
        # Stage 1: Wave operator
        u = self.wave_operator(audio)
        
        # Stage 2: Resonance filtering
        resonance_out = self.apply_resonance_bank(u)
        
        # Stage 3: Nonlinear mixing
        mixed = np.tanh(2 * resonance_out)
        
        # Stage 4: Feature extraction
        features = np.zeros(5)
        
        # Feature 1: Energy
        features[0] = np.sum(mixed**2)
        
        # Feature 2: Variance
        features[1] = np.var(mixed)
        
        # Feature 3: Peak frequency (dominant frequency)
        mixed_fft = np.abs(fft(mixed))
        freqs = fftfreq(len(mixed), 1/self.fs)
        peak_idx = np.argmax(mixed_fft[:len(mixed)//2])
        features[2] = np.abs(freqs[peak_idx])
        
        # Feature 4: Low frequency energy (0-500 Hz)
        low_cutoff = len(mixed) // 4
        features[3] = np.sum(np.abs(mixed_fft[:low_cutoff]))
        
        # Feature 5: High frequency energy (500-1000 Hz)
        features[4] = np.sum(np.abs(mixed_fft[low_cutoff:len(mixed)//2]))
        
        return features
    
    def load_weights(self, weights_dict):
        """
        Load trained classifier weights
        
        Args:
            weights_dict: dictionary with 'w', 'b', 'X_mean', 'X_std'
        """
        self.w = weights_dict['w']
        self.b = weights_dict['b']
        self.X_mean = weights_dict['X_mean']
        self.X_std = weights_dict['X_std']
    
    def predict(self, audio, fs_orig=None):
        """
        Predict class for audio sample
        
        Args:
            audio: audio signal (numpy array)
            fs_orig: original sample rate (if different from 1000 Hz)
            
        Returns:
            prediction: 'UP' or 'DOWN'
            confidence: probability (0-1)
            features: 5D feature vector
            resonance_spectrum: for visualization
        """
        # Preprocess
        if fs_orig is not None:
            audio = self.preprocess_audio(audio, fs_orig)
        else:
            # Assume already preprocessed
            if len(audio) != self.L:
                audio = self.preprocess_audio(audio, self.fs)
        
        # Extract features
        features = self.extract_features(audio)
        
        # Normalize features
        if self.X_mean is not None and self.X_std is not None:
            features_norm = (features - self.X_mean) / (self.X_std + 1e-8)
        else:
            features_norm = features
        
        # Classify (logistic regression)
        if self.w is not None and self.b is not None:
            z = np.dot(features_norm, self.w) + self.b
            prob = 1.0 / (1.0 + np.exp(-z))
            
            # Class 1 = "UP", Class 2 = "DOWN"
            prediction = "UP" if prob < 0.5 else "DOWN"
            confidence = 1 - prob if prob < 0.5 else prob
        else:
            # Dummy prediction if no weights loaded
            prediction = "UNKNOWN"
            confidence = 0.5
        
        # Compute resonance spectrum for visualization
        resonance_spectrum = self._compute_resonance_spectrum(audio)
        
        return {
            'prediction': prediction,
            'confidence': float(confidence),
            'features': features.tolist(),
            'resonance_spectrum': resonance_spectrum
        }
    
    def _compute_resonance_spectrum(self, audio):
        """Compute resonance spectrum for visualization"""
        # Apply resonance bank separately for each mode
        signal_fft = fft(audio)
        freqs = fftfreq(len(audio), 1/self.fs)
        
        spectrum = {}
        for i, (f0, Q) in enumerate(zip(self.resonance_freqs, self.Q_values)):
            H = self.lorentzian_filter(np.abs(freqs), f0, Q)
            filtered_fft = signal_fft * H
            filtered = np.real(np.fft.ifft(filtered_fft))
            energy = np.sum(filtered**2)
            spectrum[f'mode_{i+1}_{f0}Hz'] = float(energy)
        
        return spectrum


# Dummy weights for testing (replace with actual trained weights)
def create_dummy_weights():
    """Create dummy weights for testing"""
    return {
        'w': np.array([0.1, -0.2, 0.05, 0.3, -0.15]),
        'b': 0.0,
        'X_mean': np.array([200.0, 40.0, 300.0, 100.0, 80.0]),
        'X_std': np.array([50.0, 10.0, 100.0, 30.0, 20.0])
    }


# Example usage
if __name__ == "__main__":
    # Test with dummy data
    print("Testing ARNN Classifier...")
    
    # Create classifier
    arnn = ARNNClassifier()
    
    # Load dummy weights
    arnn.load_weights(create_dummy_weights())
    
    # Generate test audio (simulate "up" - high frequency, short)
    t = np.linspace(0, 1, 1000)
    test_audio_up = 0.5 * np.sin(2 * np.pi * 300 * t[:300])
    test_audio_up = np.pad(test_audio_up, (0, 700), mode='constant')
    
    # Predict
    result = arnn.predict(test_audio_up)
    
    print(f"\nPrediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Features: {result['features']}")
    print(f"Resonance Spectrum: {result['resonance_spectrum']}")
    
    print("\n✓ ARNN module working!")
