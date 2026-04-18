"""
Test ARNN on Real Human Speech (Google Speech Commands)
GPU Memory-Optimized Version for RTX 3050 (4GB VRAM)

Optimizations:
- Reduced batch size (8) to fit in 4GB VRAM
- Gradient accumulation (4x) for effective batch size of 32
- Mixed precision training (FP16) for 2x memory reduction
- Memory cleanup after each batch
- Optimized DataLoader settings for Windows
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch.utils.data import Dataset, DataLoader
import os
import sys
from pathlib import Path

# Import ARNN core
from arnn_core import ARNN

def print_flush(msg):
    """Print with immediate flush for real-time updates"""
    print(msg, flush=True)

class SpeechCommandsDataset(Dataset):
    """Google Speech Commands Dataset"""
    def __init__(self, root_dir, split='train', sample_rate=16000, max_samples=None):
        self.root_dir = Path(root_dir)
        self.sample_rate = sample_rate
        self.target_length = 16000  # 1 second at 16kHz
        
        # Simple 10-class subset for faster convergence
        self.classes = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Load split files
        with open(self.root_dir / 'validation_list.txt', 'r') as f:
            validation_files = set(f.read().splitlines())
        with open(self.root_dir / 'testing_list.txt', 'r') as f:
            testing_files = set(f.read().splitlines())
        
        # Collect file paths
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue
                
            for wav_file in class_dir.glob('*.wav'):
                relative_path = f"{class_name}/{wav_file.name}"
                
                # Split assignment
                if split == 'train' and relative_path not in validation_files and relative_path not in testing_files:
                    self.samples.append((str(wav_file), self.class_to_idx[class_name]))
                elif split == 'val' and relative_path in validation_files:
                    self.samples.append((str(wav_file), self.class_to_idx[class_name]))
                elif split == 'test' and relative_path in testing_files:
                    self.samples.append((str(wav_file), self.class_to_idx[class_name]))
        
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
            
        print_flush(f"  {split.upper()}: {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        wav_path, label = self.samples[idx]
        
        # Load audio
        waveform, sr = torchaudio.load(wav_path)
        
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Resample if needed
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        # Pad or trim to target length
        if waveform.shape[1] < self.target_length:
            padding = self.target_length - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        else:
            waveform = waveform[:, :self.target_length]
        
        # Squeeze to 1D: (1, L) -> (L,)
        waveform = waveform.squeeze(0)
        
        return waveform, label

def download_speech_commands():
    """Download Google Speech Commands dataset"""
    data_dir = Path('data/speech_commands')
    
    if data_dir.exists() and (data_dir / 'yes').exists():
        print_flush("[✓] Dataset already downloaded")
        return str(data_dir)
    
    print_flush("\n[1/5] Downloading Google Speech Commands Dataset...")
    print_flush("  Size: ~2GB, this may take a few minutes...")
    
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Use torchaudio's download utility
    from torchaudio.datasets import SPEECHCOMMANDS
    
    class SubsetSC(SPEECHCOMMANDS):
        def __init__(self, subset: str = None):
            super().__init__("./data", download=True)
    
    # Download
    SubsetSC()
    
    print_flush("[✓] Download complete!")
    return str(data_dir)

def train():
    """Main training function"""
    
    # Check GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print_flush(f"\n{'='*80}")
    print_flush("ARNN Real Speech Recognition Test (GPU Memory-Optimized)")
    print_flush(f"{'='*80}")
    print_flush(f"Device: {device}")
    if torch.cuda.is_available():
        print_flush(f"GPU: {torch.cuda.get_device_name(0)}")
        print_flush(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print_flush(f"{'='*80}\n")
    
    # Download dataset
    data_dir = download_speech_commands()
    
    # Create datasets
    print_flush("\n[2/5] Loading dataset...")
    train_dataset = SpeechCommandsDataset(data_dir, split='train', sample_rate=16000)
    test_dataset = SpeechCommandsDataset(data_dir, split='test', sample_rate=16000)
    
    # Memory-optimized DataLoader settings for 4GB VRAM
    batch_size = 8  # Small batch to fit in VRAM
    num_workers = 2  # Moderate parallelism for Windows
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )
    
    # Create model
    print_flush("\n[3/5] Creating ARNN model for real speech...")
    model = ARNN(
        input_length=16000,
        num_classes=10,
        channels=64,
        num_blocks=4,
        wave_steps=5,
        num_modes=8
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print_flush(f"  Device: {device}")
    print_flush(f"  Parameters: {num_params:,}")
    print_flush(f"  Batch size: {batch_size} (effective: {batch_size * 4} with grad accumulation)")
    
    # Optimizer and loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    
    # Mixed precision scaler for memory efficiency
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
    
    # Try to resume from last checkpoint
    start_epoch = 0
    best_acc = 0
    best_epoch = 0
    
    if os.path.exists('last_arnn_checkpoint.pth'):
        print_flush("\n[!] Found last checkpoint, resuming...")
        checkpoint = torch.load('last_arnn_checkpoint.pth', map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch']
        best_acc = checkpoint.get('best_acc', 0)
        best_epoch = checkpoint.get('best_epoch', 0)
        print_flush(f"  [✓] Resumed from epoch {start_epoch}, Best Acc: {best_acc:.2f}%")
    elif os.path.exists('best_arnn_real_audio_model.pth'):
        print_flush("\n[!] Found best model checkpoint, loading...")
        checkpoint = torch.load('best_arnn_real_audio_model.pth', map_location=device)
        
        # Handle both old format (direct state_dict) and new format (dict with keys)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint.get('epoch', 0)
            best_acc = checkpoint.get('test_acc', 0)
            best_epoch = start_epoch
        else:
            # Old format: checkpoint is the state_dict directly
            model.load_state_dict(checkpoint)
            start_epoch = 0
            best_acc = 0
            best_epoch = 0
        
        print_flush(f"  [✓] Loaded best model (will continue training from epoch {start_epoch + 1})")
        if best_acc > 0:
            print_flush(f"  [!] Previous best accuracy: {best_acc:.2f}%")
    
    # Training loop
    epochs = 20
    accumulation_steps = 4  # Effective batch size = 8 * 4 = 32
    
    print_flush(f"\n[4/5] Training for {epochs} epochs on REAL SPEECH...")
    print_flush("-"*80)

    for epoch in range(start_epoch, epochs):
        model.train()
        train_correct = 0
        train_total = 0
        train_loss = 0
        
        optimizer.zero_grad()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            
            # Mixed precision forward pass
            with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                output = model(data)
                loss = criterion(output, target) / accumulation_steps
            
            # Backward pass
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights every accumulation_steps
            if (batch_idx + 1) % accumulation_steps == 0:
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                
                # Clear GPU cache periodically
                if torch.cuda.is_available() and batch_idx % 20 == 0:
                    torch.cuda.empty_cache()
            
            # Statistics
            pred = output.argmax(dim=1)
            train_correct += pred.eq(target).sum().item()
            train_total += target.size(0)
            train_loss += loss.item() * accumulation_steps
            
            # Progress update
            if batch_idx % 100 == 0:
                gpu_mem = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
                print_flush(f"  Epoch {epoch+1:2d} [{batch_idx:4d}/{len(train_loader)}] "
                           f"Loss: {train_loss/(batch_idx+1):.3f} "
                           f"Acc: {100.*train_correct/train_total:.1f}% "
                           f"GPU: {gpu_mem:.2f}GB")
        
        train_acc = 100. * train_correct / train_total
        train_loss = train_loss / len(train_loader)
        
        # Test evaluation
        model.eval()
        test_correct = 0
        test_total = 0
        test_loss = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
                
                with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                    output = model(data)
                    loss = criterion(output, target)
                
                pred = output.argmax(dim=1)
                test_correct += pred.eq(target).sum().item()
                test_total += target.size(0)
                test_loss += loss.item()
        
        test_acc = 100. * test_correct / test_total
        test_loss = test_loss / len(test_loader)
        
        # Update learning rate
        scheduler.step()
        
        # Print epoch summary
        print_flush(f"\n  Epoch {epoch+1:2d}/{epochs}: "
                   f"Train Acc: {train_acc:.2f}% | "
                   f"Test Acc: {test_acc:.2f}% | "
                   f"Loss: {test_loss:.3f}")
        
        # Save checkpoint every 5 epochs (for resuming training)
        if (epoch + 1) % 5 == 0 or (epoch + 1) == epochs:
            last_checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'test_acc': test_acc,
                'test_loss': test_loss,
                'train_acc': train_acc,
                'best_acc': best_acc,
                'best_epoch': best_epoch,
            }
            torch.save(last_checkpoint, 'last_arnn_checkpoint.pth')
            print_flush(f"  [💾] Checkpoint saved at epoch {epoch+1}")
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            # Save complete checkpoint
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
                'test_loss': test_loss,
                'train_acc': train_acc,
            }
            torch.save(checkpoint, 'best_arnn_real_audio_model.pth')
            # Also save just the model weights for easy loading
            torch.save(model.state_dict(), 'best_arnn_real_audio_model_weights.pth')
            print_flush(f"  [✓] New best model saved! (Acc: {test_acc:.2f}%)")
        
        print_flush("-"*80)
        
        # Clear cache after epoch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Final results
    print_flush(f"\n{'='*80}")
    print_flush("[5/5] Training Complete!")
    print_flush(f"{'='*80}")
    print_flush(f"Best Test Accuracy: {best_acc:.2f}% (Epoch {best_epoch})")
    print_flush(f"\nSaved files:")
    print_flush(f"  • best_arnn_real_audio_model.pth (Best model checkpoint)")
    print_flush(f"  • best_arnn_real_audio_model_weights.pth (Best model weights only)")
    print_flush(f"  • last_arnn_checkpoint.pth (Resume training from here)")
    print_flush(f"{'='*80}\n")

if __name__ == '__main__':
    train()
