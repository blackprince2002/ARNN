"""
ARNN Domain Testing Suite
Run all tests to find ARNN's optimal domains
"""

import subprocess
import sys

def print_flush(msg):
    print(msg)
    sys.stdout.flush()

print_flush("="*80)
print_flush("ARNN DOMAIN TESTING SUITE")
print_flush("Finding where wave physics excels!")
print_flush("="*80)
print_flush("")

tests = [
    ("Synthetic Speech", "test_arnn_speech.py"),
    ("Musical Instruments", "test_arnn_music.py"),
    ("Mechanical Sounds", "test_arnn_mechanical.py"),
]

results = {}

for name, script in tests:
    print_flush(f"\n{'='*80}")
    print_flush(f"TESTING: {name}")
    print_flush(f"{'='*80}\n")
    
    try:
        result = subprocess.run([sys.executable, script], 
                              capture_output=False, 
                              text=True,
                              timeout=600)
        
        if result.returncode == 0:
            results[name] = "✓ Completed"
        else:
            results[name] = "✗ Failed"
    except subprocess.TimeoutExpired:
        results[name] = "⏱ Timeout"
    except Exception as e:
        results[name] = f"✗ Error: {e}"

print_flush("\n" + "="*80)
print_flush("SUMMARY - ARNN DOMAIN PERFORMANCE")
print_flush("="*80)
print_flush("")

for name, status in results.items():
    print_flush(f"  {name:25s}: {status}")

print_flush("")
print_flush("="*80)
print_flush("NEXT: Test on real speech data")
print_flush("="*80)
print_flush("")
print_flush("Run: python test_arnn_real_speech.py")
print_flush("")
