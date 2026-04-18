"""
ARNN v1 vs v3 on UrbanSound8K — Environmental Sound Classification

A significantly harder task than FSDD:
  • 9 classes of real-world environmental sounds
  • 8,303 samples (vs 3,000 in FSDD)
  • Variable recording conditions, background noise, stereo → mono
  • 4-second clips at 44.1/48 kHz resampled to 8 kHz

Classes: air_conditioner, children_playing, dog_bark, drilling,
         engine_idling, gun_shot, jackhammer, siren, street_music
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.io import wavfile
from scipy.signal import resample
from torch.utils.data import DataLoader, Dataset, random_split

from arnn_core import arnn_tiny, arnn_small, arnn_v3_small, arnn_v3_tiny

# ── Config ───────────────────────────────────────────────────────────────────
TARGET_SR = 8000
TARGET_LEN = 8000           # 1 second at 8 kHz — manageable for RTX 3050
EPOCHS = 40
BATCH_SIZE = 32
LR = 0.001
TRAIN_SPLIT = 0.8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data/UrbanSound8K_organized")

CLASS_NAMES = sorted([
    d.name for d in DATA_DIR.iterdir()
    if d.is_dir() and not d.name.startswith(".")
])
NUM_CLASSES = len(CLASS_NAMES)


# ── Audio preprocessing ─────────────────────────────────────────────────────
def preprocess(audio: np.ndarray, sr: int, augment_mode: bool = False) -> np.ndarray:
    """Load and preprocess audio to fixed-length tensor."""
    # Stereo → mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)

    # Resample to target SR
    if sr != TARGET_SR and sr > 0:
        n = int(len(audio) * TARGET_SR / sr)
        if n < 1:
            n = 1
        audio = resample(audio, n).astype(np.float32)

    # Pre-emphasis
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])

    # Peak normalize
    peak = np.max(np.abs(audio)) + 1e-8
    audio = audio / peak

    # Crop or pad to TARGET_LEN
    if len(audio) >= TARGET_LEN:
        if augment_mode:
            # Random crop during training
            max_start = len(audio) - TARGET_LEN
            start = np.random.randint(0, max_start + 1)
            audio = audio[start : start + TARGET_LEN]
        else:
            # Center crop during eval
            start = (len(audio) - TARGET_LEN) // 2
            audio = audio[start : start + TARGET_LEN]
    else:
        # Pad shorter clips with zeros
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))

    return audio.astype(np.float32)


# ── Augmentation ─────────────────────────────────────────────────────────────
def augment(signal: np.ndarray) -> np.ndarray:
    """Random augmentations for environmental sounds."""
    # 1. Time shift (±5%)
    shift = np.random.randint(-TARGET_LEN // 20, TARGET_LEN // 20)
    signal = np.roll(signal, shift)

    # 2. Speed perturbation (0.9× – 1.1×)
    speed = np.random.uniform(0.9, 1.1)
    n_out = int(len(signal) / speed)
    if n_out != len(signal):
        signal = resample(signal, n_out).astype(np.float32)
        if len(signal) < TARGET_LEN:
            signal = np.pad(signal, (0, TARGET_LEN - len(signal)))
        else:
            signal = signal[:TARGET_LEN]

    # 3. Additive noise (SNR 15-35 dB)  — wider range for noisy env sounds
    snr_db = np.random.uniform(15, 35)
    sig_power = np.mean(signal ** 2) + 1e-8
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.random.randn(len(signal)).astype(np.float32) * np.sqrt(noise_power)
    signal = signal + noise

    # 4. Random gain (±6 dB)
    gain_db = np.random.uniform(-6, 6)
    signal = signal * (10 ** (gain_db / 20))

    # Re-normalize
    peak = np.max(np.abs(signal)) + 1e-8
    signal = signal / peak

    return signal


# ── Dataset ──────────────────────────────────────────────────────────────────
class UrbanSoundDataset(Dataset):
    def __init__(self, root: Path, class_names: list, train: bool = True):
        self.samples = []  # (path, label)
        self.train = train
        for label, name in enumerate(class_names):
            folder = root / name
            if not folder.exists():
                continue
            for wav in sorted(folder.glob("*.wav")):
                self.samples.append((wav, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            sr, audio = wavfile.read(path)
        except Exception:
            # Fallback: return silence
            return torch.zeros(TARGET_LEN), label
        x = preprocess(audio, sr, augment_mode=self.train)
        if self.train:
            x = augment(x)
        return torch.tensor(x, dtype=torch.float32), label


# ── Training & Evaluation ────────────────────────────────────────────────────
def train_and_evaluate(model, name, train_loader, test_loader):
    model = model.to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())

    print()
    print("=" * 65)
    print(f"  {name}")
    print(f"  Parameters: {n_params:,}  |  Device: {DEVICE}")
    print(f"  Epochs: {EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LR}")
    print(f"  Signal length: {TARGET_LEN} ({TARGET_LEN/TARGET_SR:.1f}s @ {TARGET_SR} Hz)")
    print("=" * 65)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    best_state = None
    patience_counter = 0
    PATIENCE = 12
    n_batches = len(train_loader)
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        # ── Train ────────────────────────────────────────────────────
        model.train()
        correct = total = 0
        for batch_idx, (xb, yb) in enumerate(train_loader):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            correct += (logits.argmax(1) == yb).sum().item()
            total += yb.size(0)
            if batch_idx % 50 == 0:
                print(f"\r    batch {batch_idx+1}/{n_batches}", end="", flush=True)
        print("\r" + " " * 40 + "\r", end="", flush=True)
        scheduler.step()
        train_acc = correct / total * 100

        # ── Eval every 5 epochs ──────────────────────────────────────
        if epoch % 5 == 0 or epoch == EPOCHS:
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for xb, yb in test_loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    logits = model(xb)
                    correct += (logits.argmax(1) == yb).sum().item()
                    total += yb.size(0)
            test_acc = correct / total * 100
            star = ""
            if test_acc > best_acc:
                best_acc = test_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                star = "  ★ best"
            else:
                patience_counter += 1

            lr_now = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch:3d}/{EPOCHS}  train_acc={train_acc:.1f}%"
                  f"  test_acc={test_acc:.1f}%  lr={lr_now:.6f}{star}")

            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch} (no improvement for {PATIENCE} evals)")
                break

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s.  Best test accuracy: {best_acc:.2f}%")

    return best_acc, best_state, n_params


def per_class_eval(model, state_dict, test_loader, class_names):
    """Detailed per-class accuracy breakdown."""
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    n_classes = len(class_names)
    correct_per_class = [0] * n_classes
    total_per_class = [0] * n_classes

    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            preds = model(xb).argmax(1)
            for p, t in zip(preds, yb):
                total_per_class[t.item()] += 1
                if p.item() == t.item():
                    correct_per_class[t.item()] += 1

    print(f"\n  Per-class accuracy:")
    for i, name in enumerate(class_names):
        c, t = correct_per_class[i], total_per_class[i]
        acc = c / t * 100 if t > 0 else 0
        bar = "█" * int(acc / 5) + "░" * (20 - int(acc / 5))
        print(f"    {name:20s}: {c:4d}/{t:4d}  ({acc:5.1f}%)  {bar}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  ARNN v1 vs v3 — UrbanSound8K (Environmental Sounds)")
    print("=" * 65)

    # Load full dataset
    full_ds = UrbanSoundDataset(DATA_DIR, CLASS_NAMES, train=True)
    print(f"\n  Dataset: {len(full_ds)} samples, {NUM_CLASSES} classes")
    print(f"  Classes: {', '.join(CLASS_NAMES)}")

    # Split 80/20
    n_train = int(len(full_ds) * TRAIN_SPLIT)
    n_test = len(full_ds) - n_train
    train_ds, test_ds = random_split(
        full_ds, [n_train, n_test],
        generator=torch.Generator().manual_seed(42),
    )
    # Disable augmentation for test set samples
    test_ds.dataset = UrbanSoundDataset(DATA_DIR, CLASS_NAMES, train=False)
    # Rebuild test loader from the same indices but with train=False dataset
    test_indices = test_ds.indices
    test_ds_eval = torch.utils.data.Subset(
        UrbanSoundDataset(DATA_DIR, CLASS_NAMES, train=False), test_indices
    )

    pin = DEVICE.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds_eval, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=pin)

    print(f"  Train: {n_train}  |  Test: {n_test}")
    print(f"  Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # ── Models to compare ────────────────────────────────────────────
    results = []

    # 1. ARNN v1 tiny (baseline)
    model_v1 = arnn_tiny(TARGET_LEN, NUM_CLASSES)
    acc_v1, state_v1, p_v1 = train_and_evaluate(
        model_v1, "ARNN v1 tiny   (baseline)", train_loader, test_loader
    )
    results.append(("ARNN v1 tiny   (baseline)", p_v1, acc_v1))

    # 2. ARNN v3 tiny (multi-scale)
    model_v3t = arnn_v3_tiny(TARGET_LEN, NUM_CLASSES)
    acc_v3t, state_v3t, p_v3t = train_and_evaluate(
        model_v3t, "ARNN v3 tiny   (multi-scale)", train_loader, test_loader
    )
    results.append(("ARNN v3 tiny   (multi-scale)", p_v3t, acc_v3t))

    # 3. ARNN v3 small (multi-scale)
    model_v3s = arnn_v3_small(TARGET_LEN, NUM_CLASSES)
    acc_v3s, state_v3s, p_v3s = train_and_evaluate(
        model_v3s, "ARNN v3 small  (multi-scale)", train_loader, test_loader
    )
    results.append(("ARNN v3 small  (multi-scale)", p_v3s, acc_v3s))

    # ── Summary ──────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  RESULTS — UrbanSound8K (9-class environmental sounds)")
    print("=" * 70)
    print(f"  {'Model':<45s} {'Params':>9s}  {'Accuracy':>8s}")
    print(f"  {'─' * 62}")
    for name, params, acc in results:
        print(f"  {name:<45s} {params:>9,d}  {acc:>7.2f}%")

    # Best model per-class
    best_idx = max(range(len(results)), key=lambda i: results[i][2])
    best_name = results[best_idx][0]
    best_acc = results[best_idx][2]
    print(f"\n  Best model: {best_name} ({best_acc:.2f}%)")

    # Per-class breakdown for best v3 model
    if state_v3s is not None:
        model_v3s_eval = arnn_v3_small(TARGET_LEN, NUM_CLASSES)
        per_class_eval(model_v3s_eval, state_v3s, test_loader, CLASS_NAMES)

    # Improvement
    v3_best = max(acc_v3t, acc_v3s) if state_v3s is not None else acc_v3t
    if acc_v1 > 0:
        delta = v3_best - acc_v1
        print(f"\n  v1 best: {acc_v1:.2f}%  →  v3 best: {v3_best:.2f}%  (Δ = {delta:+.2f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()
