"""
ARNN Speech Recognition - Quick Test (CPU-optimized)
Uses smaller dataset for fast validation on CPU
"""

import jax
import jax.numpy as jnp
from jax import random
import numpy as np
from pathlib import Path
import time
import sys
from arnn_core_jax import (
    create_arnn_small, arnn_model, cross_entropy_loss, accuracy,
    train_step, count_parameters
)

def print_flush(msg):
    print(msg)
    sys.stdout.flush()

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    from scipy.io import wavfile
    HAS_LIBROSA = False

def load_audio_file(file_path, target_sr=16000):
    try:
        if HAS_LIBROSA:
            audio, sr = librosa.load(file_path, sr=target_sr, duration=1.0)
        else:
            sr, audio = wavfile.read(file_path)
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
        
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        return audio
    except:
        return None

def load_dataset_quick(data_dir, signal_length=16000, max_per_class=100):
    """Load SMALL dataset for quick CPU testing"""
    data_dir = Path(data_dir)
    
    common_commands = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
    exclude = {'_background_noise_', 'testing_list.txt', 'validation_list.txt', 'README.md', 'LICENSE'}
    class_dirs = [d for d in sorted(data_dir.iterdir()) if d.is_dir() and d.name in common_commands]
    class_names = [d.name for d in class_dirs]
    
    print_flush(f"Loading {len(class_names)} classes (QUICK MODE: {max_per_class} samples each)")
    
    all_audio = []
    all_labels = []
    
    for label, class_dir in enumerate(class_dirs):
        files = list(class_dir.glob('*.wav'))[:max_per_class]
        print_flush(f"  {class_names[label]}: {len(files)} files")
        
        for f in files:
            audio = load_audio_file(f, target_sr=16000)
            if audio is not None and len(audio) > 0:
                if len(audio) < signal_length:
                    audio = np.pad(audio, (0, signal_length - len(audio)))
                else:
                    audio = audio[:signal_length]
                
                if audio.std() > 0:
                    audio = (audio - audio.mean()) / (audio.std() + 1e-8)
                
                all_audio.append(audio)
                all_labels.append(label)
    
    audio_data = np.array(all_audio, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.int32)
    
    print_flush(f"✓ Loaded {len(audio_data)} samples")
    
    # Split
    n_total = len(audio_data)
    n_train = int(n_total * 0.8)
    indices = np.random.permutation(n_total)
    
    train_data = jnp.array(audio_data[indices[:n_train]])
    train_labels = jnp.array(labels[indices[:n_train]])
    test_data = jnp.array(audio_data[indices[n_train:]])
    test_labels = jnp.array(labels[indices[n_train:]])
    
    print_flush(f"  Train: {len(train_data)} | Test: {len(test_data)}")
    
    return train_data, train_labels, test_data, test_labels, class_names

def train_epoch(params, train_data, train_labels, key, batch_size=32, lr=0.001):
    n_samples = len(train_data)
    n_batches = n_samples // batch_size
    
    perm = random.permutation(key, n_samples)
    train_data_shuffled = train_data[perm]
    train_labels_shuffled = train_labels[perm]
    
    total_acc = 0.0
    
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = start_idx + batch_size
        
        batch_x = train_data_shuffled[start_idx:end_idx]
        batch_y = train_labels_shuffled[start_idx:end_idx]
        
        params, loss = train_step(params, None, batch_x, batch_y, lr)
        acc = accuracy(params, batch_x, batch_y)
        total_acc += float(acc)
    
    return params, total_acc / n_batches

def evaluate(params, test_data, test_labels, batch_size=32):
    n_samples = len(test_data)
    n_batches = (n_samples + batch_size - 1) // batch_size
    
    total_acc = 0.0
    
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = min(start_idx + batch_size, n_samples)
        
        batch_x = test_data[start_idx:end_idx]
        batch_y = test_labels[start_idx:end_idx]
        
        acc = accuracy(params, batch_x, batch_y)
        total_acc += float(acc) * (end_idx - start_idx)
    
    return total_acc / n_samples

def main():
    print_flush("="*80)
    print_flush("ARNN Speech Recognition - QUICK CPU TEST")
    print_flush("="*80)
    print_flush(f"JAX backend: {jax.default_backend()}")
    print_flush("")
    
    speech_dir = Path("./data/speech_commands")
    if not speech_dir.exists():
        print_flush("✗ Speech Commands dataset not found!")
        print_flush("Run the download first or use Colab for full training.")
        return
    
    print_flush("[1/4] Loading dataset (small subset for CPU)...")
    train_data, train_labels, test_data, test_labels, class_names = \
        load_dataset_quick(speech_dir, signal_length=16000, max_per_class=100)
    
    print_flush("")
    print_flush("[2/4] Creating ARNN model...")
    params = create_arnn_small(input_length=16000, num_classes=10, seed=42)
    print_flush("")
    
    epochs = 10
    batch_size = 16
    learning_rate = 0.001
    
    print_flush(f"[3/4] Training for {epochs} epochs (CPU-optimized)...")
    print_flush(f"  Batch size: {batch_size} (smaller for CPU)")
    print_flush(f"  Samples: {len(train_data)} train, {len(test_data)} test")
    print_flush("-"*80)
    
    best_test_acc = 0.0
    key = random.PRNGKey(42)
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        key, subkey = random.split(key)
        params, train_acc = train_epoch(
            params, train_data, train_labels, subkey,
            batch_size=batch_size, learning_rate=learning_rate
        )
        
        test_acc = evaluate(params, test_data, test_labels, batch_size=batch_size)
        
        epoch_time = time.time() - epoch_start
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            status = "✓"
        else:
            status = " "
        
        print_flush(f"Epoch {epoch+1:2d}/{epochs}: "
                   f"Train {train_acc*100:5.1f}% | "
                   f"Test {test_acc*100:5.1f}% | "
                   f"Best {best_test_acc*100:5.1f}% {status} "
                   f"({epoch_time:.1f}s)")
    
    print_flush("")
    print_flush("="*80)
    print_flush("[4/4] Results")
    print_flush(f"  Best Test Accuracy: {best_test_acc*100:.1f}%")
    print_flush("")
    
    if best_test_acc >= 0.60:
        print_flush("✓ GOOD validation! Your JAX ARNN architecture works!")
    elif best_test_acc >= 0.40:
        print_flush("○ Reasonable for small dataset. Full training on Colab will be better.")
    else:
        print_flush("○ Small dataset challenge. Upload to Colab for full training.")
    
    print_flush("")
    print_flush("="*80)
    print_flush("Next Steps:")
    print_flush("  1. Upload arnn_colab.ipynb to colab.research.google.com")
    print_flush("  2. Enable GPU runtime (free Tesla T4)")
    print_flush("  3. Train on full dataset (30K samples) → 70-85% expected")
    print_flush("="*80)

if __name__ == "__main__":
    main()
