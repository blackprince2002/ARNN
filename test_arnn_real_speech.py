"""
ARNN - Real Speech Classification
Test ARNN on actual speech recordings (Google Speech Commands)

This will download and test on REAL human speech, not synthetic!
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time
import os
from pathlib import Path
from arnn_core import arnn_small

def print_flush(msg):
    print(msg)
    sys.stdout.flush()

# Check for audio libraries
try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False
    try:
        from scipy.io import wavfile
        HAS_SCIPY = True
    except ImportError:
        print_flush("✗ Need librosa or scipy")
        sys.exit(1)

torch.set_num_threads(4)


def load_audio_file(file_path, target_sr=16000, duration=1.0):
    """Load audio file"""
    try:
        if HAS_LIBROSA:
            audio, sr = librosa.load(file_path, sr=target_sr, duration=duration)
        else:
            sr, audio = wavfile.read(file_path)
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            if sr != target_sr:
                ratio = target_sr / sr
                new_length = int(len(audio) * ratio)
                audio = np.interp(
                    np.linspace(0, len(audio), new_length),
                    np.arange(len(audio)),
                    audio
                )
        
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        
        return audio, target_sr
    except Exception as e:
        return None, None


class SpeechCommandsDataset(Dataset):
    """Google Speech Commands dataset"""
    def __init__(self, data_dir, signal_length=16000, split='train', train_ratio=0.8):
        self.data_dir = Path(data_dir)
        self.signal_length = signal_length
        self.split = split
        
        self.files = []
        self.labels = []
        self.class_names = []
        
        # Get class directories (exclude background noise and metadata)
        exclude = {'_background_noise_', 'testing_list.txt', 'validation_list.txt', 'README.md', 'LICENSE'}
        class_dirs = sorted([d for d in self.data_dir.iterdir() 
                           if d.is_dir() and d.name not in exclude])
        
        # Limit to common commands for faster testing
        common_commands = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
        class_dirs = [d for d in class_dirs if d.name in common_commands]
        
        for class_id, class_dir in enumerate(class_dirs):
            class_name = class_dir.name
            self.class_names.append(class_name)
            
            # Find audio files
            audio_files = list(class_dir.glob('*.wav'))
            
            if len(audio_files) == 0:
                continue
            
            # Split
            np.random.seed(42)
            np.random.shuffle(audio_files)
            split_idx = int(len(audio_files) * train_ratio)
            
            if split == 'train':
                files_to_use = audio_files[:split_idx]
            else:
                files_to_use = audio_files[split_idx:]
            
            for audio_file in files_to_use:
                self.files.append(audio_file)
                self.labels.append(class_id)
        
        print_flush(f"  {split}: {len(self.files)} files across {len(self.class_names)} classes")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        audio_path = self.files[idx]
        label = self.labels[idx]
        
        audio, sr = load_audio_file(audio_path, target_sr=16000, duration=1.0)
        
        if audio is None:
            audio = np.zeros(self.signal_length, dtype=np.float32)
        else:
            # Pad or crop
            if len(audio) < self.signal_length:
                audio = np.pad(audio, (0, self.signal_length - len(audio)), mode='constant')
            elif len(audio) > self.signal_length:
                audio = audio[:self.signal_length]
            
            # Normalize
            audio = audio.astype(np.float32)
            if audio.std() > 0:
                audio = (audio - audio.mean()) / (audio.std() + 1e-8)
        
        return torch.FloatTensor(audio), label


def download_speech_commands():
    """Download Google Speech Commands dataset"""
    import urllib.request
    import tarfile
    
    data_dir = Path("./data")
    speech_dir = data_dir / "speech_commands"
    
    if speech_dir.exists():
        print_flush("✓ Speech Commands dataset already exists")
        return speech_dir
    
    print_flush("="*80)
    print_flush("DOWNLOADING GOOGLE SPEECH COMMANDS DATASET")
    print_flush("="*80)
    print_flush("")
    print_flush("Dataset: ~2GB, 35 command words, ~105K utterances")
    print_flush("Source: http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz")
    print_flush("")
    
    response = input("Download now? (y/n): ")
    if response.lower() != 'y':
        print_flush("Skipping download")
        return None
    
    print_flush("\nDownloading... (this may take 10-20 minutes)")
    
    url = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
    tar_path = data_dir / "speech_commands_v0.02.tar.gz"
    
    data_dir.mkdir(exist_ok=True)
    
    try:
        urllib.request.urlretrieve(url, tar_path)
        print_flush("✓ Download complete")
        
        print_flush("\nExtracting...")
        speech_dir.mkdir(exist_ok=True)
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(speech_dir)
        
        print_flush("✓ Extraction complete")
        tar_path.unlink()  # Remove tar file
        
        return speech_dir
    
    except Exception as e:
        print_flush(f"✗ Error: {e}")
        print_flush("\nManual download:")
        print_flush(f"  1. Download: {url}")
        print_flush(f"  2. Extract to: {speech_dir}")
        return None


if __name__ == '__main__':
    print_flush("="*80)
    print_flush("ARNN - Real Speech Classification (Google Speech Commands)")
    print_flush("="*80)
    print_flush("")

    # Check for dataset
    speech_dir = Path("./data/speech_commands")
    if not speech_dir.exists():
        speech_dir = download_speech_commands()
        if speech_dir is None:
            sys.exit(1)

    print_flush("")
    print_flush("[1/5] Loading Google Speech Commands dataset...")

    SIGNAL_LENGTH = 16000  # 1 second at 16kHz (standard for speech commands)

    try:
        train_dataset = SpeechCommandsDataset(speech_dir, signal_length=SIGNAL_LENGTH, split='train')
        test_dataset = SpeechCommandsDataset(speech_dir, signal_length=SIGNAL_LENGTH, split='test')
    except Exception as e:
        print_flush(f"✗ Error loading dataset: {e}")
        sys.exit(1)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    print_flush("")
    print_flush("Classes:")
    for i, name in enumerate(train_dataset.class_names):
        print_flush(f"  {i}: {name}")
    print_flush("")

    print_flush("[2/5] Creating ARNN model for real speech...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print_flush(f"  Device: {device}")
    
    model = arnn_small(input_length=SIGNAL_LENGTH, num_classes=len(train_dataset.class_names))
    model = model.to(device)
    
    params = sum(p.numel() for p in model.parameters())
    print_flush(f"  Parameters: {params:,}")
    print_flush("")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 20
    print_flush(f"[3/5] Training for {epochs} epochs on REAL SPEECH...")
    print_flush("-"*80)

    best_acc = 0
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            pred = output.argmax(dim=1)
            train_correct += pred.eq(target).sum().item()
            train_total += target.size(0)
            
            if batch_idx % 50 == 0:
                print_flush(f"  [{batch_idx:3d}/{len(train_loader)}] "
                           f"Acc: {100.*train_correct/train_total:.1f}%")
        
        train_acc = 100. * train_correct / train_total
        
        # Test
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                test_correct += pred.eq(target).sum().item()
                test_total += target.size(0)
        
        test_acc = 100. * test_correct / test_total
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), 'best_arnn_speech_model.pth')
        
        print_flush(f"Epoch {epoch+1:2d}/{epochs}: Train {train_acc:5.1f}% | "
                   f"Test {test_acc:5.1f}% | Best {best_acc:5.1f}% (Epoch {best_epoch})")

    print_flush("")
    print_flush("="*80)
    print_flush("[4/5] TRAINING COMPLETE!")
    print_flush("="*80)
    print_flush(f"Best Accuracy: {best_acc:.1f}%")
    print_flush("")

    # Per-class analysis
    print_flush("[5/5] Per-Class Accuracy:")
    print_flush("-"*80)

    model.load_state_dict(torch.load('best_arnn_speech_model.pth', weights_only=True))
    model.eval()

    class_correct = [0] * len(train_dataset.class_names)
    class_total = [0] * len(train_dataset.class_names)

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            
            for i in range(len(target)):
                label = target[i].item()
                class_correct[label] += (pred[i] == target[i]).item()
                class_total[label] += 1

    for i in range(len(train_dataset.class_names)):
        acc = 100. * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
        print_flush(f"  {train_dataset.class_names[i]:10s}: {acc:5.1f}% "
                   f"({class_correct[i]}/{class_total[i]})")

    print_flush("")
    print_flush("="*80)
    print_flush(f"REAL SPEECH CLASSIFICATION: {best_acc:.1f}% accuracy")
    print_flush("="*80)

    if best_acc >= 85:
        print_flush("🎯 EXCELLENT! ARNN works great on real speech!")
    elif best_acc >= 75:
        print_flush("✓ VERY GOOD! Strong performance on real speech")
    elif best_acc >= 65:
        print_flush("✓ GOOD! Promising for speech applications")
    else:
        print_flush("⚠ Moderate performance - may need optimization")

    print_flush("")
    print_flush("📊 COMPARISON:")
    print_flush(f"  Synthetic speech: ~75% (procedural audio)")
    print_flush(f"  Real speech: {best_acc:.1f}% (human recordings)")
    print_flush("")
    print_flush("Model saved to: best_arnn_speech_model.pth")
    print_flush("="*80)

