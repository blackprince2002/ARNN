"""
Check audio devices and test microphone
"""

import sounddevice as sd
import numpy as np

print("="*60)
print("Audio Device Check")
print("="*60)

print("\nAvailable Audio Devices:")
print("-"*60)
devices = sd.query_devices()

for i, device in enumerate(devices):
    marker = "→" if i == sd.default.device[0] else " "
    device_type = []
    if device['max_input_channels'] > 0:
        device_type.append("INPUT")
    if device['max_output_channels'] > 0:
        device_type.append("OUTPUT")
    
    print(f"{marker} [{i}] {device['name']}")
    print(f"     {', '.join(device_type)} | Sample Rate: {device['default_samplerate']} Hz")
    if device['max_input_channels'] > 0:
        print(f"     Input channels: {device['max_input_channels']}")

print("\n" + "="*60)
print(f"Default Input Device: {sd.default.device[0]}")
print(f"Default Output Device: {sd.default.device[1]}")

# Test recording
print("\n" + "="*60)
print("Microphone Test")
print("="*60)

try:
    input("\nPress ENTER to record 2 seconds of audio...")
    
    print("\n🎤 Recording... Speak now!")
    duration = 2
    sample_rate = 16000
    
    audio = sd.rec(int(duration * sample_rate), 
                   samplerate=sample_rate, 
                   channels=1, 
                   dtype='float32')
    sd.wait()
    
    audio = audio.flatten()
    
    print("✓ Recording complete!")
    print(f"\n📊 Audio Statistics:")
    print(f"   Samples: {len(audio)}")
    print(f"   Max amplitude: {np.max(np.abs(audio)):.4f}")
    print(f"   Mean amplitude: {np.mean(np.abs(audio)):.4f}")
    print(f"   RMS: {np.sqrt(np.mean(audio**2)):.4f}")
    
    if np.max(np.abs(audio)) < 0.01:
        print("\n⚠️  WARNING: Audio is very quiet!")
        print("   Check your microphone settings")
        print("   Make sure it's not muted")
    else:
        print("\n✓ Microphone is working!")
    
    # Play it back
    try:
        play = input("\nPlay back recording? (y/n): ")
        if play.lower() == 'y':
            print("🔊 Playing back...")
            sd.play(audio, sample_rate)
            sd.wait()
            print("✓ Playback complete!")
    except:
        pass
    
except Exception as e:
    print(f"\n❌ Error: {str(e)}")
    print("\nTroubleshooting:")
    print("1. Check if microphone is connected")
    print("2. Check Windows sound settings")
    print("3. Try different device: sd.default.device = [device_id, -1]")

print("\n" + "="*60)
print("Test complete!")
print("="*60)
