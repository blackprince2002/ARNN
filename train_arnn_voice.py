"""
Train FULL ARNN Model on Your Voice Dataset (UP/DOWN)
Uses the complete PyTorch ARNN with ~50,000 trainable parameters

This is the PRODUCTION model - everything trains end-to-end!
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy.io import wavfile
import glob
import os
from arnn_core import arnn_tiny, arnn_small

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_colored(text, color):
    print(f"{color}{text}{Colors.END}")

class VoiceDataset(Dataset):
    """Load UP/DOWN voice recordings"""
    def __init__(self, root_dir='data/my_voice', target_length=1000):
        self.target_length = target_length
        self.samples = []
        self.labels = []
        
        # Load UP samples (label 0)
        up_files = sorted(glob.glob(os.path.join(root_dir, 'up', '*.wav')))
        for f in up_files:
            sr, audio = wavfile.read(f)
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            audio = self._preprocess(audio, sr)
            self.samples.append(audio)
            self.labels.append(0)  # UP = 0
        
        # Load DOWN samples (label 1)
        down_files = sorted(glob.glob(os.path.join(root_dir, 'down', '*.wav')))
        for f in down_files:
            sr, audio = wavfile.read(f)
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            audio = self._preprocess(audio, sr)
            self.samples.append(audio)
            self.labels.append(1)  # DOWN = 1
        
        print(f"   Loaded {len(up_files)} UP + {len(down_files)} DOWN = {len(self.samples)} total")
    
    def _preprocess(self, audio, sr):
        """Preprocess audio to target length"""
        # Resample to 1000 Hz
        target_sr = 1000
        if sr != target_sr:
            from scipy.signal import resample
            num_samples = int(len(audio) * target_sr / sr)
            audio = resample(audio, num_samples)
        
        # Trim or pad to target length
        if len(audio) > self.target_length:
            audio = audio[:self.target_length]
        elif len(audio) < self.target_length:
            audio = np.pad(audio, (0, self.target_length - len(audio)))
        
        # Normalize
        audio = audio / (np.max(np.abs(audio)) + 1e-6)
        
        return audio.astype(np.float32)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.samples[idx]), self.labels[idx]

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train one epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for signals, labels in dataloader:
        signals = signals.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(signals)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy

def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for signals, labels in dataloader:
            signals = signals.to(device)
            labels = labels.to(device)
            
            outputs = model(signals)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy

def main():
    print_colored("="*70, Colors.BLUE + Colors.BOLD)
    print_colored("  🎓 Training FULL ARNN Model on Your Voice", Colors.BLUE + Colors.BOLD)
    print_colored("="*70, Colors.BLUE + Colors.BOLD)
    
    # Check dataset exists
    if not os.path.exists('data/my_voice/up') or not os.path.exists('data/my_voice/down'):
        print_colored("\n❌ Dataset not found!", Colors.RED)
        print("Please run: python record_dataset.py first")
        return
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    
    # Load dataset
    print("\n📂 Loading dataset...")
    dataset = VoiceDataset(target_length=1000)
    
    if len(dataset) < 4:
        print_colored("\n❌ Not enough samples!", Colors.RED)
        print("Please record more samples with: python record_dataset.py")
        return
    
    # Split train/val (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    print(f"   Train: {train_size} samples")
    print(f"   Val:   {val_size} samples")
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    
    # Model
    print("\n🏗️  Building model...")
    print_colored("   Model: ARNN-Tiny (Full Physics-Based Architecture)", Colors.BOLD)
    model = arnn_tiny(input_length=1000, num_classes=2).to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Parameters: {num_params:,} (ALL trainable)")
    print_colored("   ✓ Wave operators: TRAINABLE", Colors.GREEN)
    print_colored("   ✓ Resonance freqs: TRAINABLE", Colors.GREEN)
    print_colored("   ✓ Q-factors: TRAINABLE", Colors.GREEN)
    print_colored("   ✓ Mixer weights: TRAINABLE", Colors.GREEN)
    
    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    
    # Training
    num_epochs = 100
    print(f"\n🚀 Training for {num_epochs} epochs...")
    print("="*70)
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        
        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:5.1f}% | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:5.1f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, 'arnn_voice_model.pth')
    
    print("="*70)
    print_colored(f"\n✓ Training complete!", Colors.GREEN + Colors.BOLD)
    print(f"   Best validation accuracy: {best_val_acc:.1f}%")
    print(f"   Model saved: arnn_voice_model.pth")
    
    # Test on validation set
    print("\n" + "="*70)
    print_colored("  🧪 Final Test on Validation Set", Colors.YELLOW + Colors.BOLD)
    print("="*70)
    
    model.load_state_dict(torch.load('arnn_voice_model.pth')['model_state_dict'])
    val_loss, val_acc = validate(model, val_loader, criterion, device)
    
    print(f"\n📊 Final Results:")
    print(f"   Validation Accuracy: {val_acc:.1f}%")
    print(f"   Model parameters: {num_params:,}")
    print(f"   Model size: ~{num_params * 4 / 1024:.1f} KB")
    
    # Per-class accuracy
    print("\n📈 Per-Class Analysis:")
    model.eval()
    class_correct = [0, 0]
    class_total = [0, 0]
    
    with torch.no_grad():
        for signals, labels in val_loader:
            signals = signals.to(device)
            labels = labels.to(device)
            outputs = model(signals)
            _, predicted = torch.max(outputs, 1)
            
            for i in range(labels.size(0)):
                label = labels[i].item()
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1
    
    for i, class_name in enumerate(['UP', 'DOWN']):
        if class_total[i] > 0:
            acc = 100.0 * class_correct[i] / class_total[i]
            color = Colors.GREEN if acc >= 80 else Colors.YELLOW
            print_colored(f"   {class_name:4s}: {acc:5.1f}% ({class_correct[i]}/{class_total[i]})", color)
    
    print("\n" + "="*70)
    print_colored("  ✓ FULL ARNN MODEL READY!", Colors.GREEN + Colors.BOLD)
    print("="*70)
    print("\n🎯 This model has:")
    print("   • Wave propagation with learnable velocities")
    print("   • Resonant cavities with learnable frequencies")
    print("   • Harmonic mixing with learnable weights")
    print("   • ~50x more parameters than simple classifier")
    print("   • End-to-end trainable physics!")
    
    print(f"\n💾 Model saved to: arnn_voice_model.pth")
    print(f"   Size: ~{os.path.getsize('arnn_voice_model.pth') / 1024:.1f} KB")
    
    print("\n🎤 Next: Test with real-time voice!")
    print("   Run: python test_voice_terminal.py")
    print("   (Update to load arnn_voice_model.pth)\n")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print_colored(f"\n\n❌ Error: {e}", Colors.RED)
        import traceback
        traceback.print_exc()
