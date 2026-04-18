"""
Terminal Voice Command Test
Simple script to test ARNN classification with your microphone
"""

import numpy as np
import sounddevice as sd
from scipy.io import wavfile
import time
import os
import pickle
from arnn_inference import ARNNClassifier, create_dummy_weights

# Colors for terminal output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_colored(text, color):
    print(f"{color}{text}{Colors.END}")

def record_audio(duration=1.0, sample_rate=16000, device=9):
    """Record audio from microphone (device 9 = Headset soundcore R50i)"""
    print_colored(f"\n🎤 Recording for {duration} seconds...", Colors.YELLOW)
    print("   (Say 'UP' or 'DOWN' now!)")
    
    # Record from device 9 (Headset)
    audio = sd.rec(int(duration * sample_rate), 
                   samplerate=sample_rate, 
                   channels=1, 
                   device=device,
                   dtype='float32')
    sd.wait()  # Wait until recording is finished
    
    return audio.flatten(), sample_rate

def main():
    print_colored("="*60, Colors.BLUE)
    print_colored("  ARNN Voice Command Terminal Test", Colors.BOLD)
    print_colored("="*60, Colors.BLUE)
    
    print_colored("\n🎧 Using Device [9]: Headset (soundcore R50i)", Colors.BLUE)
    
    # Initialize ARNN
    print("\n⚙️  Initializing ARNN model...")
    arnn = ARNNClassifier()
    
    # Try to load trained weights
    trained_weights = None
    if os.path.exists('my_voice_weights.pkl'):
        try:
            with open('my_voice_weights.pkl', 'rb') as f:
                trained_weights = pickle.load(f)
            print_colored("✓ Loaded YOUR trained weights!", Colors.GREEN + Colors.BOLD)
            print(f"   Training accuracy: {trained_weights['accuracy']:.1f}%")
        except Exception as e:
            print_colored(f"⚠️  Could not load trained weights: {e}", Colors.YELLOW)
    else:
        print_colored("⚠️  No trained weights found - using dummy weights", Colors.YELLOW)
        print("   Run: python record_dataset.py → python train_simple.py")
        arnn.load_weights(create_dummy_weights())
    
    print("\n" + "="*60)
    print("Ready to test! Press Ctrl+C to exit\n")
    
    test_count = 0
    
    try:
        while True:
            test_count += 1
            print(f"\n--- Test #{test_count} ---")
            input("Press ENTER to record, then say 'UP' or 'DOWN'...")
            
            # Record audio
            audio, sample_rate = record_audio(duration=1.0, sample_rate=16000)
            
            # Check if audio is too quiet
            max_amplitude = np.max(np.abs(audio))
            if max_amplitude < 0.01:
                print_colored("⚠️  Audio too quiet! Speak louder.", Colors.YELLOW)
                continue
            
            print_colored("✓ Recording complete!", Colors.GREEN)
            print(f"   Max amplitude: {max_amplitude:.3f}")
            
            # Classify
            print("\n⚙️  Processing with ARNN...")
            start_time = time.time()
            result = arnn.predict(audio, fs_orig=sample_rate)
            processing_time = (time.time() - start_time) * 1000
            
            # Apply trained classifier if available
            if trained_weights is not None:
                features_norm = (result['features'] - trained_weights['X_mean']) / trained_weights['X_std']
                z = np.dot(features_norm, trained_weights['w']) + trained_weights['b']
                prob = 1 / (1 + np.exp(-z))
                
                # Override prediction with trained model
                result['prediction'] = 'UP' if prob < 0.5 else 'DOWN'
                result['confidence'] = (1 - prob) if prob < 0.5 else prob
            
            # Display results
            print_colored("\n" + "="*60, Colors.BLUE)
            
            if result['prediction'] == 'UP':
                print_colored(f"  🔼 PREDICTION: {result['prediction']}", Colors.GREEN + Colors.BOLD)
            else:
                print_colored(f"  🔽 PREDICTION: {result['prediction']}", Colors.RED + Colors.BOLD)
            
            print_colored(f"  📊 Confidence: {result['confidence']*100:.1f}%", Colors.BLUE)
            print_colored(f"  ⚡ Processing: {processing_time:.1f} ms", Colors.BLUE)
            
            print_colored("="*60, Colors.BLUE)
            
            # Show features
            print("\n📈 ARNN Features:")
            feature_names = ['Energy', 'Variance', 'Peak Freq', 'Low Freq', 'High Freq']
            for name, value in zip(feature_names, result['features']):
                print(f"   {name:12s}: {value:8.2f}")
            
            # Show resonance spectrum
            print("\n🎵 Resonance Spectrum:")
            for mode, energy in result['resonance_spectrum'].items():
                freq = mode.split('_')[2]
                bar_length = int(energy / max(result['resonance_spectrum'].values()) * 30)
                bar = "█" * bar_length
                print(f"   {freq:8s}: {bar} {energy:.1f}")
            
            print("\n" + "-"*60)
    
    except KeyboardInterrupt:
        print_colored("\n\n✓ Test completed! Goodbye.", Colors.GREEN)
        print(f"Total tests: {test_count}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print_colored(f"\n❌ Error: {str(e)}", Colors.RED)
        print("\nMake sure you have sounddevice installed:")
        print("   pip install sounddevice")
