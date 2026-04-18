"""
Test FULL ARNN Model with Real-Time Voice Recognition
Uses the trained PyTorch model with 199k parameters
"""

import torch
import numpy as np
import sounddevice as sd
from scipy.signal import resample
import os
from arnn_core import arnn_tiny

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
    """Record audio from microphone"""
    print_colored(f"\n🎤 Recording for {duration} seconds...", Colors.YELLOW)
    print("   (Say 'UP' or 'DOWN' now!)")
    
    audio = sd.rec(int(duration * sample_rate), 
                   samplerate=sample_rate, 
                   channels=1, 
                   device=device,
                   dtype='float32')
    sd.wait()
    
    return audio.flatten(), sample_rate

def preprocess_audio(audio, sr_orig, target_sr=1000, target_length=1000):
    """Preprocess audio to match training format"""
    # Resample to target sample rate
    if sr_orig != target_sr:
        num_samples = int(len(audio) * target_sr / sr_orig)
        audio = resample(audio, num_samples)
    
    # Trim or pad to target length
    if len(audio) > target_length:
        audio = audio[:target_length]
    elif len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    
    # Normalize
    audio = audio / (np.max(np.abs(audio)) + 1e-6)
    
    return audio.astype(np.float32)

def main():
    print_colored("="*60, Colors.BLUE)
    print_colored("  🚀 FULL ARNN Voice Recognition Test", Colors.BOLD)
    print_colored("="*60, Colors.BLUE)
    
    print_colored("\n🎧 Using Device [9]: Headset (soundcore R50i)", Colors.BLUE)
    
    # Check if model exists
    if not os.path.exists('arnn_voice_model.pth'):
        print_colored("\n❌ Model not found!", Colors.RED)
        print("Please run: python train_arnn_voice.py first")
        return
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    print("\n⚙️  Loading FULL ARNN model...")
    model = arnn_tiny(input_length=1000, num_classes=2).to(device)
    
    checkpoint = torch.load('arnn_voice_model.pth', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    num_params = sum(p.numel() for p in model.parameters())
    val_acc = checkpoint['val_acc']
    
    print_colored("✓ Model loaded!", Colors.GREEN + Colors.BOLD)
    print(f"   Parameters: {num_params:,}")
    print(f"   Training validation accuracy: {val_acc:.1f}%")
    print_colored("   This is the FULL production model!", Colors.YELLOW)
    
    print("\n" + "="*60)
    print("Ready to test! Press Ctrl+C to exit\n")
    
    test_count = 0
    class_names = ['UP', 'DOWN']
    
    try:
        while True:
            test_count += 1
            print(f"\n--- Test #{test_count} ---")
            input("Press ENTER to record, then say 'UP' or 'DOWN'...")
            
            # Record audio
            audio, sample_rate = record_audio(duration=1.0, sample_rate=16000, device=9)
            
            # Check if audio is too quiet
            max_amplitude = np.max(np.abs(audio))
            if max_amplitude < 0.01:
                print_colored("⚠️  Audio too quiet! Speak louder.", Colors.YELLOW)
                continue
            
            print_colored("✓ Recording complete!", Colors.GREEN)
            print(f"   Max amplitude: {max_amplitude:.3f}")
            
            # Preprocess
            audio_processed = preprocess_audio(audio, sample_rate, target_sr=1000, target_length=1000)
            
            # Convert to tensor
            audio_tensor = torch.FloatTensor(audio_processed).unsqueeze(0).to(device)
            
            # Classify
            print("\n⚙️  Processing with FULL ARNN...")
            import time
            start_time = time.time()
            
            with torch.no_grad():
                outputs = model(audio_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
            
            processing_time = (time.time() - start_time) * 1000
            
            pred_class = class_names[predicted.item()]
            conf_percent = confidence.item() * 100
            
            # Display results
            print_colored("\n" + "="*60, Colors.BLUE)
            
            if pred_class == 'UP':
                print_colored(f"  🔼 PREDICTION: {pred_class}", Colors.GREEN + Colors.BOLD)
            else:
                print_colored(f"  🔽 PREDICTION: {pred_class}", Colors.RED + Colors.BOLD)
            
            print_colored(f"  📊 Confidence: {conf_percent:.1f}%", Colors.BLUE)
            print_colored(f"  ⚡ Processing: {processing_time:.1f} ms", Colors.BLUE)
            print_colored("="*60, Colors.BLUE)
            
            # Show both class probabilities
            print("\n📈 Class Probabilities:")
            for i, name in enumerate(class_names):
                prob = probabilities[0, i].item() * 100
                bar_length = int(prob / 100 * 30)
                bar = "█" * bar_length
                print(f"   {name:4s}: {bar} {prob:5.1f}%")
            
            print("\n" + "-"*60)
    
    except KeyboardInterrupt:
        print_colored("\n\n✓ Test completed! Goodbye.", Colors.GREEN)
        print(f"Total tests: {test_count}")
        print(f"\nModel: FULL ARNN with {num_params:,} parameters")
        print("All physics components were trained end-to-end!")

if __name__ == "__main__":
    try:
        os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
        main()
    except Exception as e:
        print_colored(f"\n\n❌ Error: {e}", Colors.RED)
        import traceback
        traceback.print_exc()
