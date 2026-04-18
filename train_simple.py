"""
Train ARNN classifier on your recorded voice dataset
"""

import numpy as np
from scipy.io import wavfile
import os
import glob
from arnn_inference import ARNNClassifier
import pickle

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_colored(text, color):
    print(f"{color}{text}{Colors.END}")

def load_dataset():
    """Load all recorded audio files"""
    print("📂 Loading dataset from data/my_voice/...")
    
    # Load UP samples
    up_files = sorted(glob.glob('data/my_voice/up/*.wav'))
    up_audios = []
    for f in up_files:
        sr, audio = wavfile.read(f)
        # Convert to float32 in range [-1, 1]
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        up_audios.append((audio, sr))
    
    # Load DOWN samples
    down_files = sorted(glob.glob('data/my_voice/down/*.wav'))
    down_audios = []
    for f in down_files:
        sr, audio = wavfile.read(f)
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        down_audios.append((audio, sr))
    
    print(f"   ✓ Loaded {len(up_audios)} UP samples")
    print(f"   ✓ Loaded {len(down_audios)} DOWN samples")
    
    return up_audios, down_audios

def extract_features(arnn, audios):
    """Extract ARNN features from list of audio samples"""
    features_list = []
    for audio, sr in audios:
        result = arnn.predict(audio, sr)
        features_list.append(result['features'])
    return np.array(features_list)

def train_classifier(X_train, y_train, num_epochs=100, learning_rate=0.1):
    """Train logistic regression classifier"""
    
    # Normalize features
    X_mean = np.mean(X_train, axis=0)
    X_std = np.std(X_train, axis=0) + 1e-6
    X_train_norm = (X_train - X_mean) / X_std
    
    # Initialize weights
    num_features = X_train_norm.shape[1]
    w = np.random.randn(num_features) * 0.01
    b = 0.0
    
    # Training loop
    print(f"\n⚙️  Training classifier ({num_epochs} epochs)...")
    
    for epoch in range(num_epochs):
        # Forward pass
        z = np.dot(X_train_norm, w) + b
        y_pred_prob = 1 / (1 + np.exp(-z))  # Sigmoid
        
        # Loss (cross-entropy)
        loss = -np.mean(y_train * np.log(y_pred_prob + 1e-8) + 
                       (1 - y_train) * np.log(1 - y_pred_prob + 1e-8))
        
        # Backward pass
        error = y_pred_prob - y_train
        grad_w = np.dot(X_train_norm.T, error) / len(y_train)
        grad_b = np.mean(error)
        
        # Update weights
        w = w - learning_rate * grad_w
        b = b - learning_rate * grad_b
        
        # Print progress
        if (epoch + 1) % 20 == 0:
            # Calculate accuracy
            y_pred = (y_pred_prob > 0.5).astype(int)
            accuracy = np.mean(y_pred == y_train) * 100
            print(f"   Epoch {epoch+1:3d}: Loss = {loss:.4f}, Accuracy = {accuracy:.1f}%")
    
    # Final predictions
    y_pred_prob = 1 / (1 + np.exp(-(np.dot(X_train_norm, w) + b)))
    y_pred = (y_pred_prob > 0.5).astype(int)
    final_accuracy = np.mean(y_pred == y_train) * 100
    
    return w, b, X_mean, X_std, final_accuracy

def main():
    print_colored("="*70, Colors.BLUE + Colors.BOLD)
    print_colored("  🧠 ARNN Classifier Training on Your Voice", Colors.BLUE + Colors.BOLD)
    print_colored("="*70, Colors.BLUE + Colors.BOLD)
    
    # Check dataset exists
    if not os.path.exists('data/my_voice/up') or not os.path.exists('data/my_voice/down'):
        print_colored("\n❌ Dataset not found!", Colors.RED)
        print("Please run: python record_dataset.py first")
        return
    
    # Load dataset
    print()
    up_audios, down_audios = load_dataset()
    
    if len(up_audios) == 0 or len(down_audios) == 0:
        print_colored("\n❌ No audio files found!", Colors.RED)
        print("Please run: python record_dataset.py first")
        return
    
    # Initialize ARNN (for feature extraction only)
    print("\n⚙️  Initializing ARNN feature extractor...")
    arnn = ARNNClassifier()
    print("   ✓ ARNN ready")
    
    # Extract features
    print("\n📊 Extracting ARNN features from all samples...")
    print("   Processing UP samples...", end=" ", flush=True)
    features_up = extract_features(arnn, up_audios)
    print(f"✓ ({features_up.shape[0]} x {features_up.shape[1]})")
    
    print("   Processing DOWN samples...", end=" ", flush=True)
    features_down = extract_features(arnn, down_audios)
    print(f"✓ ({features_down.shape[0]} x {features_down.shape[1]})")
    
    # Prepare training data
    X_train = np.vstack([features_up, features_down])
    y_train = np.hstack([np.zeros(len(features_up)),   # UP = 0
                         np.ones(len(features_down))])  # DOWN = 1
    
    print(f"\n📈 Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    
    # Train classifier
    w, b, X_mean, X_std, accuracy = train_classifier(X_train, y_train, 
                                                      num_epochs=100, 
                                                      learning_rate=0.1)
    
    print_colored(f"\n✓ Training complete!", Colors.GREEN + Colors.BOLD)
    print(f"   Final accuracy: {accuracy:.1f}%")
    
    # Save weights
    print("\n💾 Saving trained weights...")
    weights = {
        'w': w,
        'b': b,
        'X_mean': X_mean,
        'X_std': X_std,
        'accuracy': accuracy
    }
    
    with open('my_voice_weights.pkl', 'wb') as f:
        pickle.dump(weights, f)
    
    print("   ✓ Saved to: my_voice_weights.pkl")
    
    # Test predictions on training data
    print("\n" + "="*70)
    print_colored("  🧪 Testing on Training Samples", Colors.YELLOW + Colors.BOLD)
    print("="*70)
    
    # Test a few UP samples
    print("\n▲ UP Samples:")
    for i in range(min(3, len(up_audios))):
        audio, sr = up_audios[i]
        result = arnn.predict(audio, sr)
        
        # Apply trained classifier
        features_norm = (result['features'] - X_mean) / X_std
        z = np.dot(features_norm, w) + b
        prob = 1 / (1 + np.exp(-z))
        pred = "UP" if prob < 0.5 else "DOWN"
        confidence = (1 - prob) * 100 if prob < 0.5 else prob * 100
        
        color = Colors.GREEN if pred == "UP" else Colors.RED
        print_colored(f"   Sample {i+1}: {pred} ({confidence:.1f}%)", color)
    
    # Test a few DOWN samples
    print("\n▼ DOWN Samples:")
    for i in range(min(3, len(down_audios))):
        audio, sr = down_audios[i]
        result = arnn.predict(audio, sr)
        
        # Apply trained classifier
        features_norm = (result['features'] - X_mean) / X_std
        z = np.dot(features_norm, w) + b
        prob = 1 / (1 + np.exp(-z))
        pred = "UP" if prob < 0.5 else "DOWN"
        confidence = (1 - prob) * 100 if prob < 0.5 else prob * 100
        
        color = Colors.GREEN if pred == "DOWN" else Colors.RED
        print_colored(f"   Sample {i+1}: {pred} ({confidence:.1f}%)", color)
    
    # Final summary
    print("\n" + "="*70)
    print_colored("  ✓ TRAINING COMPLETE!", Colors.GREEN + Colors.BOLD)
    print("="*70)
    print(f"\n📊 Results:")
    print(f"   Training accuracy: {accuracy:.1f}%")
    print(f"   Weights saved:     my_voice_weights.pkl")
    print(f"   Features per sample: 5D vector")
    print(f"   Model size:        < 1 KB")
    
    print_colored("\n🎯 Next Step: Test with real-time voice!", Colors.YELLOW + Colors.BOLD)
    print("\nRun: python test_voice_terminal.py")
    print("It will now use YOUR trained model!\n")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print_colored(f"\n\n❌ Error: {e}", Colors.RED)
        import traceback
        traceback.print_exc()
