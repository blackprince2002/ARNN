"""
Download the Free Spoken Digit Dataset (FSDD) and organize it for ARNN testing.

FSDD: 3000 recordings of digits 0-9 by 6 speakers at 8 kHz.
Repository: https://github.com/Jakobovski/free-spoken-digit-dataset

Files are named: {digit}_{speaker}_{index}.wav
Organized into: data/fsdd/{0,1,2,...,9}/
"""

import os
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

DATA_DIR = Path("data/fsdd")
ZIP_URL = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"
ZIP_PATH = Path("data/fsdd_download.zip")


def download_fsdd():
    if DATA_DIR.exists() and any(DATA_DIR.iterdir()):
        count = sum(1 for _ in DATA_DIR.rglob("*.wav"))
        if count >= 2000:
            print(f"FSDD already present ({count} wav files). Skipping download.")
            return
        print(f"FSDD directory exists but only {count} files — re-downloading.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading FSDD from GitHub (~30 MB)...")
    urlretrieve(ZIP_URL, ZIP_PATH)
    print("Download complete. Extracting...")

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall("data/")

    # The zip extracts to: data/free-spoken-digit-dataset-master/recordings/*.wav
    recordings_dir = Path("data/free-spoken-digit-dataset-master/recordings")
    if not recordings_dir.exists():
        raise FileNotFoundError(f"Expected {recordings_dir} after extraction.")

    # Organize into per-digit folders
    for digit in range(10):
        (DATA_DIR / str(digit)).mkdir(parents=True, exist_ok=True)

    moved = 0
    for wav_file in sorted(recordings_dir.glob("*.wav")):
        # Filename format: {digit}_{speaker}_{index}.wav
        digit_str = wav_file.name.split("_")[0]
        if digit_str.isdigit():
            dest = DATA_DIR / digit_str / wav_file.name
            shutil.copy2(wav_file, dest)
            moved += 1

    print(f"Organized {moved} recordings into {DATA_DIR}/")

    # Cleanup
    shutil.rmtree("data/free-spoken-digit-dataset-master", ignore_errors=True)
    ZIP_PATH.unlink(missing_ok=True)

    # Summary
    for digit in range(10):
        n = len(list((DATA_DIR / str(digit)).glob("*.wav")))
        print(f"  Digit {digit}: {n} samples")

    print("\nFSDD ready for ARNN testing!")


if __name__ == "__main__":
    download_fsdd()
