"""
ARNN - Speech/Phoneme Classification
Test ARNN on structured speech signals (vowels, consonants)

Speech has:
- Strong periodic components (pitch/formants)
- Resonance patterns (vocal tract)
- Wave-like properties

Perfect for ARNN!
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


class SpeechDataset(Dataset):
    """
    Synthetic speech-like signals (vowels and consonants)
    
    Vowels: Periodic with harmonic structure (formants)
    Consonants: Noisy/transient patterns
    """
    def __init__(self, num_samples=1000, signal_length=4096, split='train'):
        self.signal_length = signal_length
        self.split = split
        
        # 10 speech classes: 5 vowels + 5 consonants
        self.class_names = [
            'vowel_A', 'vowel_E', 'vowel_I', 'vowel_O', 'vowel_U',
            'consonant_S', 'consonant_SH', 'consonant_F', 'consonant_Z', 'consonant_T'
        ]
        
        self.num_samples = num_samples
        np.random.seed(42 if split == 'train' else 43)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        class_id = idx % len(self.class_names)
        
        t = np.linspace(0, self.signal_length / 22050, self.signal_length)
        
        if class_id < 5:  # Vowels - periodic with formants
            # Fundamental frequency (pitch)
            f0 = 100 + np.random.randn() * 10  # ~100 Hz
            
            # Harmonic series
            audio = np.sin(2 * np.pi * f0 * t)
            audio += 0.5 * np.sin(2 * np.pi * 2 * f0 * t)
            audio += 0.3 * np.sin(2 * np.pi * 3 * f0 * t)
            audio += 0.2 * np.sin(2 * np.pi * 4 * f0 * t)
            
            # Formants (resonances specific to each vowel)
            formants = {
                0: [730, 1090, 2440],   # A
                1: [530, 1840, 2480],   # E
                2: [270, 2290, 3010],   # I
                3: [570, 840, 2410],    # O
                4: [300, 870, 2240],    # U
            }
            
            for formant_freq in formants[class_id]:
                formant_bw = 50 + np.random.randn() * 10
                audio += 0.3 * np.sin(2 * np.pi * formant_freq * t) * np.exp(-formant_bw * t)
            
            # Slight amplitude modulation
            audio = audio * (1 + 0.1 * np.sin(2 * np.pi * 5 * t))
        
        else:  # Consonants - fricatives and stops
            consonant_type = class_id - 5
            
            if consonant_type in [0, 1, 2, 3]:  # Fricatives (S, SH, F, Z)
                # Noise-based
                noise = np.random.randn(self.signal_length)
                
                # Filter to different frequency bands
                freq_bands = {
                    0: (4000, 8000),   # S (high freq)
                    1: (2000, 6000),   # SH (mid-high)
                    2: (3000, 7000),   # F (high)
                    3: (3000, 6000),   # Z (voiced)
                }
                
                low, high = freq_bands[consonant_type]
                
                # Simple bandpass via frequency modulation
                carrier = np.sin(2 * np.pi * (low + high) / 2 * t)
                audio = noise * carrier
                
                # Add voicing for Z
                if consonant_type == 3:
                    audio += 0.3 * np.sin(2 * np.pi * 120 * t)
            
            else:  # Stop consonant (T) - burst + silence
                audio = np.zeros(self.signal_length)
                # Sharp burst at beginning
                burst_len = int(0.02 * 22050)
                audio[:burst_len] = np.random.randn(burst_len) * 2
        
        # Normalize
        audio = audio / (np.abs(audio).max() + 1e-8)
        
        # Add slight noise
        audio += 0.02 * np.random.randn(self.signal_length)
        
        return torch.FloatTensor(audio), class_id


print_flush("="*80)
print_flush("ARNN - Speech/Phoneme Classification")
print_flush("Testing wave physics on structured speech signals")
print_flush("="*80)
print_flush("")

SIGNAL_LENGTH = 4096
train_dataset = SpeechDataset(num_samples=2000, signal_length=SIGNAL_LENGTH, split='train')
test_dataset = SpeechDataset(num_samples=500, signal_length=SIGNAL_LENGTH, split='test')

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print_flush("Dataset:")
print_flush(f"  Classes: {len(train_dataset.class_names)}")
for i, name in enumerate(train_dataset.class_names):
    print_flush(f"    {i}: {name}")
print_flush(f"  Train: {len(train_dataset)} samples")
print_flush(f"  Test: {len(test_dataset)} samples")
print_flush("")

print_flush("Creating ARNN model for speech...")
model = arnn_small(input_length=SIGNAL_LENGTH, num_classes=10)
params = sum(p.numel() for p in model.parameters())
print_flush(f"  Parameters: {params:,}")
print_flush("")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 15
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
print_flush(f"SPEECH CLASSIFICATION: {best_acc:.1f}% accuracy")
print_flush("="*80)

if best_acc >= 90:
    print_flush("🎯 EXCELLENT! ARNN excels at speech patterns!")
elif best_acc >= 80:
    print_flush("✓ VERY GOOD! Wave physics captures speech structure")
elif best_acc >= 70:
    print_flush("✓ GOOD! Promising for speech applications")
print_flush("")
