"""
UrbanSound8K Dataset Setup Script
Downloads and organizes UrbanSound8K for ARNN testing
"""

import os
import shutil
import pandas as pd
from pathlib import Path
import sys

def print_flush(msg):
    print(msg)
    sys.stdout.flush()

print_flush("="*80)
print_flush("UrbanSound8K Dataset Setup")
print_flush("="*80)
print_flush("")

# Dataset paths
data_dir = Path("./data")
urbansound_dir = data_dir / "UrbanSound8K"
organized_dir = data_dir / "UrbanSound8K_organized"

# Check if dataset exists
if not urbansound_dir.exists():
    print_flush("✗ UrbanSound8K not found!")
    print_flush("")
    print_flush("MANUAL DOWNLOAD REQUIRED:")
    print_flush("-" * 80)
    print_flush("")
    print_flush("Due to Zenodo's restrictions, automatic download is not available.")
    print_flush("Please follow these steps:")
    print_flush("")
    print_flush("1. Go to: https://urbansounddataset.weebly.com/urbansound8k.html")
    print_flush("")
    print_flush("2. Click on the 'UrbanSound8K Dataset' link")
    print_flush("")
    print_flush("3. You'll be redirected to Zenodo. Click 'Download' (~6GB)")
    print_flush("   File: UrbanSound8K.tar.gz")
    print_flush("")
    print_flush("4. Extract the downloaded file:")
    print_flush("   - Windows: Use 7-Zip or WinRAR")
    print_flush("   - The archive should extract to a folder called 'UrbanSound8K'")
    print_flush("")
    print_flush("5. Move or copy the 'UrbanSound8K' folder to:")
    print_flush(f"   {urbansound_dir.absolute()}")
    print_flush("")
    print_flush("6. The final structure should look like:")
    print_flush("   ./data/UrbanSound8K/")
    print_flush("       audio/")
    print_flush("           fold1/")
    print_flush("               [audio files].wav")
    print_flush("           fold2/")
    print_flush("           ...")
    print_flush("       metadata/")
    print_flush("           UrbanSound8K.csv")
    print_flush("")
    print_flush("7. Run this script again after extraction")
    print_flush("")
    print_flush("="*80)
    print_flush("")
    print_flush("ALTERNATIVE: Smaller datasets you can try first")
    print_flush("-" * 80)
    print_flush("")
    print_flush("ESC-50 (smaller, ~600MB):")
    print_flush("  https://github.com/karolpiczak/ESC-50/archive/master.zip")
    print_flush("  Extract to: ./data/ESC-50/")
    print_flush("")
    print_flush("Google Speech Commands (2GB, easier download):")
    print_flush("  http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz")
    print_flush("  Extract to: ./data/speech_commands/")
    print_flush("")
    sys.exit(1)

# Check for audio folder
audio_dir = urbansound_dir / "audio"
metadata_file = urbansound_dir / "metadata" / "UrbanSound8K.csv"

if not audio_dir.exists():
    print_flush("✗ 'audio' folder not found in UrbanSound8K directory!")
    print_flush(f"  Expected: {audio_dir}")
    print_flush("")
    print_flush("Please ensure the dataset is properly extracted.")
    sys.exit(1)

if not metadata_file.exists():
    print_flush("✗ Metadata file not found!")
    print_flush(f"  Expected: {metadata_file}")
    print_flush("")
    print_flush("Please ensure the dataset is properly extracted.")
    sys.exit(1)

print_flush("✓ UrbanSound8K dataset found!")
print_flush(f"  Location: {urbansound_dir}")
print_flush("")

# Check if already organized
if organized_dir.exists():
    print_flush("✓ Organized dataset already exists!")
    print_flush(f"  Location: {organized_dir}")
    print_flush("")
    
    response = input("Reorganize anyway? (y/n): ")
    if response.lower() != 'y':
        print_flush("Skipping reorganization.")
        sys.exit(0)
    
    print_flush("Removing old organized directory...")
    shutil.rmtree(organized_dir)

# Read metadata
print_flush("[1/3] Reading metadata...")
try:
    metadata = pd.read_csv(metadata_file)
    print_flush(f"  ✓ Found {len(metadata)} audio files")
    print_flush(f"  ✓ Classes: {metadata['class'].nunique()}")
except Exception as e:
    print_flush(f"✗ Error reading metadata: {e}")
    sys.exit(1)

# Get class names
class_names = sorted(metadata['class'].unique())
print_flush("")
print_flush("Classes:")
for i, class_name in enumerate(class_names):
    count = len(metadata[metadata['class'] == class_name])
    print_flush(f"  {i}: {class_name} ({count} files)")

# Create organized directory structure
print_flush("")
print_flush("[2/3] Creating organized directory structure...")
organized_dir.mkdir(exist_ok=True)

for class_name in class_names:
    class_dir = organized_dir / class_name
    class_dir.mkdir(exist_ok=True)
    print_flush(f"  ✓ Created: {class_name}/")

# Organize files by class
print_flush("")
print_flush("[3/3] Organizing files by class...")
print_flush("  (This may take a few minutes...)")
print_flush("")

copied_count = 0
error_count = 0
total_files = len(metadata)

for idx, row in metadata.iterrows():
    filename = row['slice_file_name']
    fold = f"fold{row['fold']}"
    class_name = row['class']
    
    source_file = audio_dir / fold / filename
    dest_file = organized_dir / class_name / filename
    
    try:
        if source_file.exists():
            shutil.copy2(source_file, dest_file)
            copied_count += 1
            
            if copied_count % 500 == 0:
                progress = 100.0 * copied_count / total_files
                print_flush(f"  Progress: {copied_count}/{total_files} ({progress:.1f}%)")
        else:
            error_count += 1
            if error_count <= 5:  # Only show first 5 errors
                print_flush(f"  ✗ Not found: {source_file}")
    
    except Exception as e:
        error_count += 1
        if error_count <= 5:
            print_flush(f"  ✗ Error copying {filename}: {e}")

print_flush("")
print_flush("="*80)
print_flush("ORGANIZATION COMPLETE!")
print_flush("="*80)
print_flush("")
print_flush(f"✓ Copied: {copied_count} files")
if error_count > 0:
    print_flush(f"⚠ Errors: {error_count} files")
print_flush("")
print_flush(f"Organized dataset location: {organized_dir}")
print_flush("")

# Show per-class file counts
print_flush("Per-Class File Counts:")
print_flush("-" * 80)
for class_name in class_names:
    class_dir = organized_dir / class_name
    file_count = len(list(class_dir.glob("*.wav")))
    print_flush(f"  {class_name:20s}: {file_count:4d} files")

print_flush("")
print_flush("="*80)
print_flush("NEXT STEPS:")
print_flush("="*80)
print_flush("")
print_flush("1. Update test_real_audio.py to use:")
print_flush(f"   dataset_path = Path('{organized_dir}')")
print_flush("")
print_flush("2. Or run test_real_audio.py and it will automatically find")
print_flush("   the organized dataset")
print_flush("")
print_flush("3. Train ARNN on real urban sounds!")
print_flush("")
print_flush("="*80)
