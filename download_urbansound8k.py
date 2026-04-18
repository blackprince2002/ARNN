"""
Automatic UrbanSound8K Download using soundata
Downloads and organizes UrbanSound8K automatically
"""

import sys
import os
from pathlib import Path

def print_flush(msg):
    print(msg)
    sys.stdout.flush()

print_flush("="*80)
print_flush("UrbanSound8K Automatic Download")
print_flush("Using soundata package")
print_flush("="*80)
print_flush("")

# Check if soundata is installed
try:
    import soundata
    print_flush("✓ soundata package found")
except ImportError:
    print_flush("✗ soundata not installed")
    print_flush("")
    print_flush("Installing soundata...")
    import subprocess
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "soundata"])
        print_flush("✓ soundata installed successfully")
        import soundata
    except Exception as e:
        print_flush(f"✗ Failed to install soundata: {e}")
        print_flush("")
        print_flush("Please install manually:")
        print_flush("  pip install soundata")
        sys.exit(1)

print_flush("")

# Initialize UrbanSound8K dataset
print_flush("[1/4] Initializing UrbanSound8K dataset...")

data_home = Path("./data")
data_home.mkdir(exist_ok=True)

try:
    dataset = soundata.initialize('urbansound8k', data_home=str(data_home))
    print_flush("  ✓ Dataset initialized")
    print_flush(f"  ✓ Data directory: {data_home / 'urbansound8k'}")
except Exception as e:
    print_flush(f"  ✗ Error: {e}")
    sys.exit(1)

print_flush("")

# Check if already downloaded
print_flush("[2/4] Checking existing data...")
try:
    dataset.validate()
    print_flush("  ✓ Dataset already fully downloaded!")
    print_flush("  Skipping download...")
    skip_download = True
except Exception as e:
    print_flush("  Dataset not complete, will download")
    skip_download = False

print_flush("")

# Download dataset
if not skip_download:
    print_flush("[3/4] Downloading UrbanSound8K...")
    print_flush("  WARNING: This is ~6GB and may take 30-60 minutes!")
    print_flush("")
    
    response = input("  Continue with download? (y/n): ")
    if response.lower() != 'y':
        print_flush("Download cancelled.")
        sys.exit(0)
    
    print_flush("")
    print_flush("  Starting download...")
    print_flush("  (This will show progress...)")
    print_flush("")
    
    try:
        dataset.download()
        print_flush("")
        print_flush("  ✓ Download complete!")
    except Exception as e:
        print_flush(f"  ✗ Download error: {e}")
        print_flush("")
        print_flush("  If download failed, you can:")
        print_flush("  1. Try running this script again (it will resume)")
        print_flush("  2. Download manually from:")
        print_flush("     https://urbansounddataset.weebly.com/urbansound8k.html")
        sys.exit(1)
else:
    print_flush("[3/4] Download skipped (already complete)")

print_flush("")

# Organize by class
print_flush("[4/4] Organizing files by class...")

organized_dir = data_home / "UrbanSound8K_organized"
organized_dir.mkdir(exist_ok=True)

# Get all audio clips
try:
    clip_ids = dataset.clip_ids
    print_flush(f"  ✓ Found {len(clip_ids)} audio clips")
except Exception as e:
    print_flush(f"  ✗ Error getting clips: {e}")
    sys.exit(1)

# Get class names
classes = set()
for clip_id in clip_ids[:100]:  # Sample to get classes
    try:
        clip = dataset.clip(clip_id)
        if hasattr(clip, 'tags') and clip.tags:
            classes.add(clip.tags.labels[0] if isinstance(clip.tags.labels, list) else clip.tags)
    except:
        pass

if not classes:
    # Fallback: use standard UrbanSound8K classes
    classes = [
        'air_conditioner', 'car_horn', 'children_playing', 'dog_bark',
        'drilling', 'engine_idling', 'gun_shot', 'jackhammer',
        'siren', 'street_music'
    ]
    print_flush("  Using standard class names")

print_flush(f"  ✓ Found {len(classes)} classes")

# Create class directories
for class_name in classes:
    class_dir = organized_dir / str(class_name)
    class_dir.mkdir(exist_ok=True)

print_flush("")
print_flush("  Organizing files by class...")
print_flush("  (This may take a few minutes...)")

import shutil
organized_count = 0
error_count = 0

for idx, clip_id in enumerate(clip_ids):
    try:
        clip = dataset.clip(clip_id)
        
        # Get class label
        if hasattr(clip, 'tags') and clip.tags:
            class_label = clip.tags.labels[0] if isinstance(clip.tags.labels, list) else str(clip.tags)
        else:
            # Try to get from clip_id or metadata
            class_label = None
            for cls in classes:
                if str(cls).lower() in str(clip_id).lower():
                    class_label = cls
                    break
            
            if class_label is None:
                error_count += 1
                continue
        
        # Get audio file path
        if hasattr(clip, 'audio_path') and clip.audio_path and Path(clip.audio_path).exists():
            source_file = Path(clip.audio_path)
            dest_file = organized_dir / str(class_label) / source_file.name
            
            if not dest_file.exists():
                shutil.copy2(source_file, dest_file)
                organized_count += 1
            else:
                organized_count += 1
        else:
            error_count += 1
        
        if (idx + 1) % 500 == 0:
            progress = 100.0 * (idx + 1) / len(clip_ids)
            print_flush(f"  Progress: {idx + 1}/{len(clip_ids)} ({progress:.1f}%)")
    
    except Exception as e:
        error_count += 1
        if error_count <= 5:
            print_flush(f"  ✗ Error with {clip_id}: {e}")

print_flush("")
print_flush("="*80)
print_flush("SETUP COMPLETE!")
print_flush("="*80)
print_flush("")
print_flush(f"✓ Organized: {organized_count} files")
if error_count > 0:
    print_flush(f"⚠ Errors: {error_count} files")
print_flush("")
print_flush(f"Organized dataset location: {organized_dir}")
print_flush("")

# Show per-class counts
print_flush("Per-Class File Counts:")
print_flush("-" * 80)
for class_name in sorted(classes):
    class_dir = organized_dir / str(class_name)
    if class_dir.exists():
        file_count = len(list(class_dir.glob("*.wav")))
        print_flush(f"  {str(class_name):25s}: {file_count:4d} files")

print_flush("")
print_flush("="*80)
print_flush("NEXT STEP: Train ARNN on real urban sounds!")
print_flush("="*80)
print_flush("")
print_flush("Run: python test_real_audio.py")
print_flush("")
print_flush("The script will automatically detect and use the organized dataset.")
print_flush("")
print_flush("="*80)
