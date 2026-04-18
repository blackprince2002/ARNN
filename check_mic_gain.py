"""
Microphone Gain Test - Shows real-time levels and helps adjust gain
"""

import sounddevice as sd
import numpy as np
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

print("="*70)
print_colored("  🎤 Microphone Gain Test & Adjustment Guide", Colors.BOLD + Colors.BLUE)
print("="*70)

# Show current default device
print("\n📌 Current Default Input Device:")
default_id = sd.default.device[0]
print(f"   Device ID: {default_id}")
device_info = sd.query_devices(default_id)
print(f"   Name: {device_info['name']}")
print(f"   Sample Rate: {device_info['default_samplerate']} Hz")
print(f"   Channels: {device_info['max_input_channels']}")

# List all input devices
print("\n" + "="*70)
print("📋 All INPUT Devices Available:")
print("="*70)

input_devices = []
for i, device in enumerate(sd.query_devices()):
    if device['max_input_channels'] > 0:
        marker = " ← [CURRENT]" if i == default_id else ""
        input_devices.append((i, device))
        print(f"  [{i}] {device['name'][:55]}{marker}")

# Test with speaking
print("\n" + "="*70)
print("🎤 Microphone Gain Test")
print("="*70)
print("\nThis will record for 3 seconds.")
print_colored("SPEAK NORMALLY while recording: 'Testing one two three'", Colors.YELLOW)
input("\nPress ENTER to start test...")

duration = 3
sample_rate = int(device_info['default_samplerate'])

print(f"\n🎤 Recording for {duration} seconds... SPEAK NOW!\n")

# Record
audio = sd.rec(int(duration * sample_rate), 
               samplerate=sample_rate,
               channels=1,
               dtype='float32')

# Show real-time level
for i in range(duration):
    time.sleep(1)
    current_audio = audio[:int((i+1)*sample_rate)]
    current_max = np.max(np.abs(current_audio))
    # Visual bar
    bar_length = int(current_max * 50)
    bar = "█" * bar_length
    level_color = Colors.GREEN if current_max > 0.1 else Colors.YELLOW if current_max > 0.05 else Colors.RED
    print(f"   Second {i+1}: {level_color}{bar}{Colors.END} {current_max:.4f}")

sd.wait()
audio = audio.flatten()

print("\n✓ Recording complete!")

# Analyze
max_amp = np.max(np.abs(audio))
mean_amp = np.mean(np.abs(audio))
rms = np.sqrt(np.mean(audio**2))

print("\n" + "="*70)
print("📊 Signal Analysis")
print("="*70)
print(f"   Maximum Amplitude:  {max_amp:.4f}")
print(f"   Mean Amplitude:     {mean_amp:.4f}")
print(f"   RMS Level:          {rms:.4f}")

# Interpret the levels
print("\n💡 Assessment:")
if max_amp < 0.01:
    print_colored("   ❌ TOO QUIET - Microphone gain is very low!", Colors.RED)
    print_colored("   Your mic is barely picking up anything.", Colors.RED)
    print("   Recommended: +20 dB boost minimum")
elif max_amp < 0.05:
    print_colored("   ⚠️  QUIET - Signal is weak", Colors.YELLOW)
    print("   Will work but not optimal.")
    print("   Recommended: +10 to +15 dB boost")
elif max_amp < 0.3:
    print_colored("   ✓ ACCEPTABLE - Should work fine", Colors.GREEN)
    print("   Good enough for voice recognition.")
elif max_amp < 0.8:
    print_colored("   ✓✓ GOOD - Ideal signal level!", Colors.GREEN + Colors.BOLD)
    print("   Perfect for voice recognition!")
elif max_amp < 0.95:
    print_colored("   ⚠️  LOUD - Getting close to clipping", Colors.YELLOW)
    print("   Recommended: Reduce boost slightly")
else:
    print_colored("   ❌ CLIPPING - Signal distorted!", Colors.RED)
    print("   Recommended: Reduce boost by -10 dB")

# Show target range
print("\n🎯 Target Range for Voice Recognition:")
print("   Minimum acceptable: 0.05 (5%)")
print("   Optimal range:      0.15 - 0.50")
print("   Your current level: " + f"{max_amp:.4f} ({max_amp*100:.1f}%)")

# Windows instructions
print("\n" + "="*70)
print("🔧 How to Adjust Microphone Gain in Windows:")
print("="*70)
print("""
METHOD 1: Sound Control Panel (Recommended)
1. Right-click speaker icon in taskbar
2. Select "Open Sound settings"
3. Scroll down, click "Sound Control Panel" (small link on right)
4. Go to "Recording" tab
5. Double-click your microphone device
6. Go to "Levels" tab
7. You'll see TWO sliders:
   • Microphone:       Set to 80-100
   • Microphone Boost: Adjust this (0 to +30 dB)
8. Start with +20 dB and test
9. Click "Apply" then "OK"

METHOD 2: Windows Settings (Quick but limited)
1. Press Win+I (Settings)
2. System → Sound
3. Under "Input", select your microphone
4. Adjust "Input volume" slider
5. Click "Device properties" for more options

After adjusting, run this script again to check!
""")

# Offer to test different device
if len(input_devices) > 1:
    print("="*70)
    print("🔄 Try a Different Microphone?")
    print("="*70)
    try:
        change = input(f"\nYou have {len(input_devices)} input devices. Try another? (y/n): ").lower()
        if change == 'y':
            print("\nAvailable:")
            for i, (dev_id, dev) in enumerate(input_devices):
                marker = "[CURRENT]" if dev_id == default_id else ""
                print(f"  {i+1}. [{dev_id}] {dev['name'][:50]} {marker}")
            
            choice = input("\nEnter number to test: ")
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(input_devices):
                    print_colored(f"\n✓ Note: To use device permanently, set it as default in Windows", Colors.YELLOW)
    except:
        pass

# Playback test
try:
    play = input("\n🔊 Play back the recording? (y/n): ").lower()
    if play == 'y':
        print("Playing in 1 second...")
        time.sleep(1)
        sd.play(audio, sample_rate)
        sd.wait()
        print("✓ Playback complete!")
except:
    pass

print("\n" + "="*70)
print_colored("Test Complete!", Colors.GREEN + Colors.BOLD)
print("="*70)
print(f"\nDevice: {device_info['name']}")
print(f"Level:  {max_amp:.4f} ({max_amp*100:.1f}%)")

if max_amp >= 0.05:
    print_colored("\n✓ Ready for voice recognition!", Colors.GREEN)
    print("\nNext: python test_voice_terminal.py")
else:
    print_colored("\n⚠️  Please adjust gain and run again:", Colors.YELLOW)
    print("\nRun: python check_mic_gain.py")
