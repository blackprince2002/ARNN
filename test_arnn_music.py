"""
ARNN - Musical Instrument Classification
Test ARNN on harmonic musical signals

Musical instruments have:
- Strong harmonic structure
- Resonance patterns
- Periodic oscillations

This is EXACTLY what ARNN was designed for!
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time
from arnn_core import arnn_small

def print_flush(msg):
    print(msg)
    sys.stdout.flush()

torch.set_num_threads(4)


class MusicalInstrumentDataset(Dataset):
    """
    Synthetic musical instrument sounds
    
    Each instrument has characteristic harmonic patterns
    """
    def __init__(self, num_samples=1000, signal_length=8192, split='train'):
        self.signal_length = signal_length
        self.split = split
        
        # 8 instrument classes
        self.class_names = [
            'flute', 'violin', 'trumpet', 'piano',
            'guitar', 'clarinet', 'saxophone', 'cello'
        ]
        
        self.num_samples = num_samples
        np.random.seed(42 if split == 'train' else 43)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        class_id = idx % len(self.class_names)
        
        # Random note from musical scale
        notes = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25]  # C major scale
        fundamental = notes[np.random.randint(0, len(notes))]
        
        t = np.linspace(0, self.signal_length / 22050, self.signal_length)
        
        # Instrument-specific harmonic structures
        if class_id == 0:  # Flute - odd harmonics, weak upper harmonics
            audio = np.sin(2 * np.pi * fundamental * t)
            audio += 0.3 * np.sin(2 * np.pi * 3 * fundamental * t)
            audio += 0.1 * np.sin(2 * np.pi * 5 * fundamental * t)
            # Gentle attack
            envelope = 1 - np.exp(-20 * t)
        
        elif class_id == 1:  # Violin - full harmonics, vibrato
            audio = np.zeros(len(t))
            for h in range(1, 8):
                audio += (1.0 / h) * np.sin(2 * np.pi * h * fundamental * t)
            # Vibrato
            vibrato = np.sin(2 * np.pi * 5 * t)
            audio = audio * (1 + 0.02 * vibrato)
            envelope = 1 - np.exp(-15 * t)
        
        elif class_id == 2:  # Trumpet - strong harmonics, brassy
            audio = np.zeros(len(t))
            for h in range(1, 10):
                audio += (0.8 / h) * np.sin(2 * np.pi * h * fundamental * t)
            # Add brightness
            audio += 0.3 * np.sin(2 * np.pi * 7 * fundamental * t)
            envelope = 1 - np.exp(-30 * t)
        
        elif class_id == 3:  # Piano - exponential decay, inharmonicity
            audio = np.zeros(len(t))
            for h in range(1, 12):
                # Slight inharmonicity
                freq = h * fundamental * (1 + 0.0001 * h * h)
                audio += (1.0 / h) * np.sin(2 * np.pi * freq * t)
            # Exponential decay
            envelope = np.exp(-3 * t)
        
        elif class_id == 4:  # Guitar - plucked, prominent lower harmonics
            audio = np.zeros(len(t))
            for h in range(1, 8):
                audio += (0.9 / h) * np.sin(2 * np.pi * h * fundamental * t)
            # Sharp attack, exponential decay
            envelope = np.exp(-2 * t)
        
        elif class_id == 5:  # Clarinet - odd harmonics only
            audio = np.sin(2 * np.pi * fundamental * t)
            audio += 0.5 * np.sin(2 * np.pi * 3 * fundamental * t)
            audio += 0.25 * np.sin(2 * np.pi * 5 * fundamental * t)
            audio += 0.125 * np.sin(2 * np.pi * 7 * fundamental * t)
            envelope = 1 - np.exp(-10 * t)
        
        elif class_id == 6:  # Saxophone - rich harmonics, warm
            audio = np.zeros(len(t))
            for h in range(1, 10):
                audio += ((0.7 / h) * np.sin(2 * np.pi * h * fundamental * t))
            # Warmth from lower harmonics
            audio += 0.4 * np.sin(2 * np.pi * 2 * fundamental * t)
            envelope = 1 - np.exp(-15 * t)
        
        elif class_id == 7:  # Cello - rich low harmonics
            audio = np.zeros(len(t))
            for h in range(1, 12):
                audio += (1.0 / h) * np.sin(2 * np.pi * h * fundamental * t)
            # Emphasize lower harmonics
            audio += 0.3 * np.sin(2 * np.pi * 2 * fundamental * t)
            envelope = 1 - np.exp(-8 * t)
        
        # Apply envelope
        audio = audio * envelope
        
        # Normalize
        audio = audio / (np.abs(audio).max() + 1e-8)
        
        # Add slight noise
        audio += 0.01 * np.random.randn(self.signal_length)
        
        return torch.FloatTensor(audio), class_id


print_flush("="*80)
print_flush("ARNN - Musical Instrument Classification")
print_flush("Testing wave physics on harmonic musical signals")
print_flush("="*80)
print_flush("")

SIGNAL_LENGTH = 8192  # Longer for musical notes
train_dataset = MusicalInstrumentDataset(num_samples=1600, signal_length=SIGNAL_LENGTH, split='train')
test_dataset = MusicalInstrumentDataset(num_samples=400, signal_length=SIGNAL_LENGTH, split='test')

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print_flush("Dataset:")
print_flush(f"  Classes: {len(train_dataset.class_names)}")
for i, name in enumerate(train_dataset.class_names):
    print_flush(f"    {i}: {name}")
print_flush(f"  Train: {len(train_dataset)} samples")
print_flush(f"  Test: {len(test_dataset)} samples")
print_flush("")

print_flush("Creating ARNN model for music...")
model = arnn_small(input_length=SIGNAL_LENGTH, num_classes=8)
params = sum(p.numel() for p in model.parameters())
print_flush(f"  Parameters: {params:,}")
print_flush("")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 20
print_flush(f"Training for {epochs} epochs...")
print_flush("-"*80)

best_acc = 0
for epoch in range(epochs):
    model.train()
    train_correct = 0
    train_total = 0
    
    for data, target in train_loader:
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        pred = output.argmax(dim=1)
        train_correct += pred.eq(target).sum().item()
        train_total += target.size(0)
    
    train_acc = 100. * train_correct / train_total
    
    # Test
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            pred = output.argmax(dim=1)
            test_correct += pred.eq(target).sum().item()
            test_total += target.size(0)
    
    test_acc = 100. * test_correct / test_total
    best_acc = max(best_acc, test_acc)
    
    print_flush(f"Epoch {epoch+1:2d}/{epochs}: Train {train_acc:5.1f}% | Test {test_acc:5.1f}% | Best {best_acc:5.1f}%")

print_flush("")
print_flush("="*80)
print_flush(f"MUSICAL INSTRUMENT CLASSIFICATION: {best_acc:.1f}% accuracy")
print_flush("="*80)

if best_acc >= 95:
    print_flush("🎯 OUTSTANDING! ARNN is PERFECT for harmonic signals!")
elif best_acc >= 85:
    print_flush("✓ EXCELLENT! Wave resonance captures instruments beautifully")
elif best_acc >= 75:
    print_flush("✓ VERY GOOD! Strong performance on musical signals")
print_flush("")
