"""
Test device 9 (Headset soundcore R50i) specifically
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

print("="*70)
print(f"{Colors.BLUE}{Colors.BOLD}Testing Device [9] - Headset (soundcore R50i){Colors.END}")
print("="*70)

device_id = 9

try:
    device_info = sd.query_devices(device_id)
    print(f"\n📌 Device Info:")
    print(f"   Name: {device_info['name']}")
    print(f"   Sample Rate: {device_info['default_samplerate']} Hz")
    print(f"   Input Channels: {device_info['max_input_channels']}")
    
    if device_info['max_input_channels'] == 0:
        print(f"\n{Colors.RED}❌ This device has no input capability!{Colors.END}")
        exit(1)
    
    print(f"\n{Colors.YELLOW}Make sure your headset is connected and mic is close to your mouth!{Colors.END}")
    input("\nPress ENTER to record 3 seconds...")
    
    duration = 3
    sample_rate = int(device_info['default_samplerate'])
    
    print(f"\n🎤 Recording for {duration} seconds... SPEAK NOW!\n")
    
    # Record from device 9 specifically
    audio = sd.rec(int(duration * sample_rate), 
                   samplerate=sample_rate,
                   channels=1,
                   device=device_id,
                   dtype='float32')
    
    # Show real-time level
    for i in range(duration):
        time.sleep(1)
        current_audio = audio[:int((i+1)*sample_rate)]
        current_max = np.max(np.abs(current_audio))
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
    print(f"   Maximum Amplitude:  {max_amp:.4f} ({max_amp*100:.1f}%)")
    print(f"   Mean Amplitude:     {mean_amp:.4f}")
    print(f"   RMS Level:          {rms:.4f}")
    
    # Assessment
    print("\n💡 Assessment:")
    if max_amp < 0.01:
        print(f"{Colors.RED}   ❌ TOO QUIET - Mic gain is very low!{Colors.END}")
    elif max_amp < 0.05:
        print(f"{Colors.YELLOW}   ⚠️  QUIET - Could be better{Colors.END}")
    elif max_amp < 0.3:
        print(f"{Colors.GREEN}   ✓ ACCEPTABLE - Should work{Colors.END}")
    elif max_amp < 0.8:
        print(f"{Colors.GREEN}{Colors.BOLD}   ✓✓ GOOD - Ideal level!{Colors.END}")
    else:
        print(f"{Colors.YELLOW}   ⚠️  LOUD - May clip{Colors.END}")
    
    print("\n🎯 Target: 0.15 - 0.50 (15-50%)")
    print(f"   Your level: {max_amp:.4f} ({max_amp*100:.1f}%)")
    
    # Playback
    try:
        play = input("\n🔊 Play back recording? (y/n): ").lower()
        if play == 'y':
            print("Playing back...")
            sd.play(audio, sample_rate)
            sd.wait()
            print("✓ Done!")
    except:
        pass
    
    # Recommendation
    print("\n" + "="*70)
    if max_amp >= 0.15:
        print(f"{Colors.GREEN}{Colors.BOLD}✓ This headset mic is GOOD!{Colors.END}")
        print("\nTo use it permanently:")
        print("1. Open Windows Sound Settings")
        print("2. Under 'Input', select 'Headset (soundcore R50i)'")
        print("3. Set as default")
        print(f"\nThen run: {Colors.BLUE}python test_voice_terminal.py{Colors.END}")
    else:
        print(f"{Colors.YELLOW}This headset mic is quieter than expected.{Colors.END}")
        print("\nOptions:")
        print("1. Adjust headset mic closer to mouth")
        print("2. Increase gain in Windows (Microphone Boost)")
        print("3. Try the Realtek Microphone Array instead")
    
except Exception as e:
    print(f"\n{Colors.RED}❌ Error: {str(e)}{Colors.END}")
    print("\nMake sure:")
    print("- Headset is connected")
    print("- Device 9 is available")
    print("- Run 'python check_mic_gain.py' to see all devices")
