"""
ARNN Speech Recognition Test - JAX Version
Test on Google Speech Commands dataset with pure functional JAX code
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
        print_flush("✗ Need librosa or scipy for audio loading")
        sys.exit(1)


def load_audio_file(file_path, target_sr=16000, duration=1.0):
    """Load audio file and return numpy array"""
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
        
        return audio
    except Exception as e:
        return None


def load_speech_commands_dataset(data_dir, signal_length=16000, max_files_per_class=None):
    """
    Load Google Speech Commands dataset
    
    Returns:
        train_data: (N_train, signal_length)
        train_labels: (N_train,)
        test_data: (N_test, signal_length)  
        test_labels: (N_test,)
        class_names: List of class names
    """
    data_dir = Path(data_dir)
    
    # Get class directories
    exclude = {'_background_noise_', 'testing_list.txt', 'validation_list.txt', 'README.md', 'LICENSE'}
    class_dirs = sorted([d for d in data_dir.iterdir() 
                        if d.is_dir() and d.name not in exclude])
    
    # Use 10 most common commands
    common_commands = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
    class_dirs = [d for d in class_dirs if d.name in common_commands]
    class_names = [d.name for d in class_dirs]
    
    print_flush(f"\nLoading {len(class_names)} classes: {', '.join(class_names)}")
    
    all_files = []
    all_labels = []
    
    for label, class_dir in enumerate(class_dirs):
        files = list(class_dir.glob('*.wav'))
        if max_files_per_class:
            files = files[:max_files_per_class]
        
        for f in files:
            all_files.append(f)
            all_labels.append(label)
        
        print_flush(f"  {class_names[label]}: {len(files)} files")
    
    # Load audio files
    print_flush("\nLoading audio...")
    audio_data = []
    valid_labels = []
    
    for i, (file_path, label) in enumerate(zip(all_files, all_labels)):
        if i % 1000 == 0:
            print_flush(f"  Progress: {i}/{len(all_files)}")
        
        audio = load_audio_file(file_path, target_sr=16000, duration=1.0)
        if audio is not None and len(audio) > 0:
            # Pad or trim to signal_length
            if len(audio) < signal_length:
                audio = np.pad(audio, (0, signal_length - len(audio)))
            else:
                audio = audio[:signal_length]
            
            # Normalize
            if audio.std() > 0:
                audio = (audio - audio.mean()) / (audio.std() + 1e-8)
            
            audio_data.append(audio)
            valid_labels.append(label)
    
    audio_data = np.array(audio_data, dtype=np.float32)
    labels = np.array(valid_labels, dtype=np.int32)
    
    print_flush(f"✓ Loaded {len(audio_data)} audio samples")
    
    # Split into train/test (80/20)
    n_total = len(audio_data)
    n_train = int(n_total * 0.8)
    
    # Shuffle
    indices = np.random.permutation(n_total)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]
    
    train_data = audio_data[train_idx]
    train_labels = labels[train_idx]
    test_data = audio_data[test_idx]
    test_labels = labels[test_idx]
    
    print_flush(f"  Train: {len(train_data)} samples")
    print_flush(f"  Test: {len(test_data)} samples")
    
    return train_data, train_labels, test_data, test_labels, class_names


def train_epoch(params, train_data, train_labels, key, batch_size=32, learning_rate=0.001):
    """Train for one epoch"""
    n_samples = len(train_data)
    n_batches = n_samples // batch_size
    
    # Shuffle data
    perm = random.permutation(key, n_samples)
    train_data_shuffled = train_data[perm]
    train_labels_shuffled = train_labels[perm]
    
    total_loss = 0.0
    total_acc = 0.0
    
    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = start_idx + batch_size
        
        batch_x = train_data_shuffled[start_idx:end_idx]
        batch_y = train_labels_shuffled[start_idx:end_idx]
        
        # Training step
        params, loss = train_step(params, None, batch_x, batch_y, learning_rate)
        
        # Track metrics
        total_loss += float(loss)
        acc = accuracy(params, batch_x, batch_y)
        total_acc += float(acc)
        
        # Print progress
        if i % 50 == 0 or i == n_batches - 1:
            avg_acc = total_acc / (i + 1)
            print_flush(f"  [{i:4d}/{n_batches}] Acc: {avg_acc*100:.1f}%")
    
    avg_loss = total_loss / n_batches
    avg_acc = total_acc / n_batches
    
    return params, avg_loss, avg_acc


def evaluate(params, test_data, test_labels, batch_size=32):
    """Evaluate on test set"""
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
    print_flush("ARNN Speech Recognition - JAX Implementation")
    print_flush("="*80)
    print_flush("")
    print_flush(f"JAX version: {jax.__version__}")
    print_flush(f"JAX backend: {jax.default_backend()}")
    print_flush(f"JAX devices: {jax.devices()}")
    print_flush("")
    
    # Check dataset
    speech_dir = Path("./data/speech_commands")
    if not speech_dir.exists():
        print_flush("✗ Speech Commands dataset not found!")
        print_flush(f"  Expected at: {speech_dir.absolute()}")
        print_flush("\nPlease download the dataset first.")
        return
    
    # Load dataset
    print_flush("[1/4] Loading Google Speech Commands dataset...")
    train_data, train_labels, test_data, test_labels, class_names = \
        load_speech_commands_dataset(speech_dir, signal_length=16000)
    
    # Convert to JAX arrays
    train_data = jnp.array(train_data)
    train_labels = jnp.array(train_labels)
    test_data = jnp.array(test_data)
    test_labels = jnp.array(test_labels)
    
    print_flush("")
    print_flush("[2/4] Creating ARNN model...")
    params = create_arnn_small(input_length=16000, num_classes=len(class_names), seed=42)
    print_flush("")
    
    # Training
    epochs = 15
    batch_size = 32
    learning_rate = 0.001
    
    print_flush(f"[3/4] Training for {epochs} epochs...")
    print_flush(f"  Batch size: {batch_size}")
    print_flush(f"  Learning rate: {learning_rate}")
    print_flush("-"*80)
    
    best_test_acc = 0.0
    key = random.PRNGKey(42)
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        # Train
        key, subkey = random.split(key)
        params, train_loss, train_acc = train_epoch(
            params, train_data, train_labels, subkey, 
            batch_size=batch_size, learning_rate=learning_rate
        )
        
        # Evaluate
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
        print_flush("-"*80)
    
    print_flush("")
    print_flush("[4/4] Final Results")
    print_flush(f"  Best Test Accuracy: {best_test_acc*100:.1f}%")
    print_flush("")
    
    # Performance assessment
    if best_test_acc >= 0.80:
        print_flush("🎯 EXCELLENT! ARNN works great on real speech!")
    elif best_test_acc >= 0.70:
        print_flush("✓ GOOD! ARNN handles real speech reasonably well.")
    elif best_test_acc >= 0.60:
        print_flush("○ MODERATE. Real speech is challenging for ARNN.")
    else:
        print_flush("○ Real speech significantly harder than synthetic.")
    
    print_flush("")
    print_flush("="*80)
    print_flush("JAX Advantages Demonstrated:")
    print_flush("  ✓ Pure functional code (no PyTorch classes)")
    print_flush("  ✓ @jit compilation (faster execution)")
    print_flush("  ✓ Cleaner physics-based operations")
    print_flush("  ✓ Same code works on GPU/TPU (when available)")
    print_flush("="*80)


if __name__ == "__main__":
    main()
