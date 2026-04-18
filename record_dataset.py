"""
Record your own voice dataset for UP/DOWN classification
"""

import sounddevice as sd
import numpy as np
from scipy.io import wavfile
import os
import time

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_colored(text, color):
    print(f"{color}{text}{Colors.END}")

def record_sample(duration=1.0, sample_rate=16000, device=9):
    """Record one audio sample"""
    audio = sd.rec(int(duration * sample_rate), 
                   samplerate=sample_rate,
                   channels=1,
                   device=device,
                   dtype='float32')
    sd.wait()
    return audio.flatten()

def main():
    print_colored("="*70, Colors.BLUE + Colors.BOLD)
    print_colored("  🎤 Voice Dataset Recorder - Train on YOUR Voice!", Colors.BLUE + Colors.BOLD)
    print_colored("="*70, Colors.BLUE + Colors.BOLD)
    
    # Create dataset directory
    os.makedirs('data/my_voice/up', exist_ok=True)
    os.makedirs('data/my_voice/down', exist_ok=True)
    
    print(f"\n🎧 Using Device [9]: Headset (soundcore R50i)")
    print(f"📁 Saving to: data/my_voice/")
    print_colored("\n💡 Volume normalization: ON", Colors.YELLOW)
    print("   All recordings will be normalized to the same volume level.")
    print("   This prevents the model from learning volume instead of words!")
    
    sample_rate = 16000
    duration = 1.0
    device = 9
    num_samples = 20  # Increased from 10 to 20
    
    # Record UP samples
    print_colored("\n" + "="*70, Colors.GREEN)
    print_colored(f"  PART 1: Recording 'UP' ({num_samples} samples)", Colors.GREEN + Colors.BOLD)
    print_colored("="*70, Colors.GREEN)
    
    print(f"\nGet ready to say 'UP' clearly {num_samples} times.")
    print("After you press ENTER, you'll have 1 second to say it.")
    print("Try to say it the same way each time!\n")
    
    input("Press ENTER when ready to start recording UP...")
    
    for i in range(num_samples):
        print(f"\n📍 Sample {i+1}/{num_samples}")
        print("Press ENTER, then say 'UP' →", end=" ")
        input()
        
        # Countdown
        print("🎤 Recording... ", end="", flush=True)
        audio = record_sample(duration, sample_rate, device)
        print(f"✓ (level: {np.max(np.abs(audio)):.2f})")
        
        # Check level
        if np.max(np.abs(audio)) < 0.05:
            print_colored("   ⚠️  Too quiet! Say it louder.", Colors.YELLOW)
        
        # Normalize to consistent level (remove volume bias)
        max_level = np.max(np.abs(audio))
        if max_level > 0.01:  # Only normalize if not silence
            audio = audio / max_level * 0.5  # Normalize to 50% max
        
        # Save
        filename = f"data/my_voice/up/up_{i+1:02d}.wav"
        # Convert to int16 for WAV format
        audio_int16 = (audio * 32767).astype(np.int16)
        wavfile.write(filename, sample_rate, audio_int16)
        
        time.sleep(0.5)  # Brief pause
    
    print_colored("\n✓ All UP samples recorded!", Colors.GREEN)
    
    # Record DOWN samples
    print_colored("\n" + "="*70, Colors.BLUE)
    print_colored(f"  PART 2: Recording 'DOWN' ({num_samples} samples)", Colors.BLUE + Colors.BOLD)
    print_colored("="*70, Colors.BLUE)
    
    print(f"\nNow say 'DOWN' clearly {num_samples} times.")
    print("Same process - press ENTER, then speak.\n")
    
    input("Press ENTER when ready to start recording DOWN...")
    
    for i in range(num_samples):
        print(f"\n📍 Sample {i+1}/{num_samples}")
        print("Press ENTER, then say 'DOWN' →", end=" ")
        input()
        
        # Countdown
        print("🎤 Recording... ", end="", flush=True)
        audio = record_sample(duration, sample_rate, device)
        print(f"✓ (level: {np.max(np.abs(audio)):.2f})")
        
        # Check level
        if np.max(np.abs(audio)) < 0.05:
            print_colored("   ⚠️  Too quiet! Say it louder.", Colors.YELLOW)
        
        # Normalize to consistent level (remove volume bias)
        max_level = np.max(np.abs(audio))
        if max_level > 0.01:  # Only normalize if not silence
            audio = audio / max_level * 0.5  # Normalize to 50% max
        
        # Save
        filename = f"data/my_voice/down/down_{i+1:02d}.wav"
        audio_int16 = (audio * 32767).astype(np.int16)
        wavfile.write(filename, sample_rate, audio_int16)
        
        time.sleep(0.5)
    
    print_colored("\n✓ All DOWN samples recorded!", Colors.BLUE)
    
    # Summary
    print("\n" + "="*70)
    print_colored("  ✓ DATASET RECORDING COMPLETE!", Colors.GREEN + Colors.BOLD)
    print("="*70)
    print(f"\n📊 Dataset Summary:")
    print(f"   UP samples:   {num_samples} files in data/my_voice/up/")
    print(f"   DOWN samples: {num_samples} files in data/my_voice/down/")
    print(f"   Total:        {num_samples * 2} audio files")
    print(f"   Duration:     1 second each")
    print(f"   Sample rate:  {sample_rate} Hz")
    
    print_colored("\n🎯 Next Step: Train the model!", Colors.YELLOW + Colors.BOLD)
    print("\nRun: python train_simple.py")
    print("This will train ARNN on YOUR voice!\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print_colored("\n\n❌ Recording cancelled", Colors.RED)
    except Exception as e:
        print_colored(f"\n\n❌ Error: {e}", Colors.RED)
