"""
ARNN v1 vs v3 — Improved Comparison on FSDD

Key differences from the basic test:
  • Trains v1_small vs v3_small (multi-scale + spectral excitation)
  • Audio augmentation (time-shift, speed perturbation, noise injection)
  • GPU training with 50 epochs
  • Detailed per-class analysis

FSDD: Free Spoken Digit Dataset — digits 0-9, 6 speakers, 3000 recordings @ 8 kHz.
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

from arnn_core import arnn_tiny, arnn_small, arnn_v3_tiny, arnn_v3_small
from download_fsdd import download_fsdd

# ── Config ───────────────────────────────────────────────────────────────────
TARGET_SR = 8000
EPOCHS = 50
BATCH_SIZE = 32
LR = 0.001
TRAIN_SPLIT = 0.8
TARGET_LEN = 8000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data/fsdd")


# ── Audio preprocessing ─────────────────────────────────────────────────────
def preprocess(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    if sr != TARGET_SR and sr > 0:
        n = int(len(audio) * TARGET_SR / sr)
        audio = resample(audio, n).astype(np.float32)
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])
    threshold = 0.02 * np.max(np.abs(audio) + 1e-8)
    above = np.where(np.abs(audio) > threshold)[0]
    if len(above) > 0:
        audio = audio[above[0]: above[-1] + 1]
    peak = np.max(np.abs(audio)) + 1e-8
    audio = audio / peak
    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]
    return audio.astype(np.float32)


# ── Augmentation ─────────────────────────────────────────────────────────────
def augment(signal: np.ndarray) -> np.ndarray:
    """Apply random augmentations to a processed audio signal."""
    # 1. Random time shift (±10% of length)
    shift = np.random.randint(-TARGET_LEN // 10, TARGET_LEN // 10)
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

    # 3. Additive noise (SNR 20-40 dB)
    snr_db = np.random.uniform(20, 40)
    sig_power = np.mean(signal ** 2) + 1e-8
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.random.randn(len(signal)).astype(np.float32) * np.sqrt(noise_power)
    signal = signal + noise

    # 4. Random gain (±3 dB)
    gain_db = np.random.uniform(-3, 3)
    signal = signal * (10 ** (gain_db / 20))

    return signal


# ── Dataset ──────────────────────────────────────────────────────────────────
class FSDDDataset(Dataset):
    def __init__(self, root: Path, augment_fn=None):
        self.samples = []
        self.augment_fn = augment_fn
        self.class_names = sorted([d.name for d in root.iterdir() if d.is_dir()])
        for idx, cls in enumerate(self.class_names):
            for wav_path in sorted((root / cls).glob("*.wav")):
                self.samples.append((wav_path, idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        sr, audio = wavfile.read(path)
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        else:
            audio = audio.astype(np.float32)
        signal = preprocess(audio, sr)
        if self.augment_fn is not None:
            signal = self.augment_fn(signal)
        return torch.tensor(signal, dtype=torch.float32), label


# ── Training ─────────────────────────────────────────────────────────────────
def train_model(model, train_loader, test_loader, model_name):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    best_state = None
    patience = 10
    no_improve = 0

    params = sum(p.numel() for p in model.parameters())
    print(f"\n{'═' * 65}")
    print(f"  {model_name}")
    print(f"  Parameters: {params:,}  |  Device: {DEVICE}")
    print(f"  Epochs: {EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LR}")
    print(f"{'═' * 65}")

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for signals, labels in train_loader:
            signals, labels = signals.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(signals)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item() * signals.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        train_acc = 100.0 * correct / total

        # Evaluate every 5 epochs
        if epoch % 5 == 0 or epoch == EPOCHS:
            test_loss, test_acc, _ = evaluate(model, test_loader)
            tag = ""
            if test_acc > best_acc:
                best_acc = test_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                tag = "  ★ best"
                no_improve = 0
            else:
                no_improve += 1
            lr_now = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch:3d}/{EPOCHS}  "
                  f"train_acc={train_acc:.1f}%  "
                  f"test_acc={test_acc:.1f}%  "
                  f"lr={lr_now:.6f}{tag}")

            if no_improve >= patience:
                print(f"  Early stop — no improvement for {patience} eval rounds")
                break

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s.  Best test accuracy: {best_acc:.2f}%\n")

    if best_state:
        model.load_state_dict(best_state)
        model = model.to(DEVICE)

    return best_acc, model


def evaluate(model, loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    cc, ct = {}, {}

    with torch.no_grad():
        for signals, labels in loader:
            signals, labels = signals.to(DEVICE), labels.to(DEVICE)
            logits = model(signals)
            loss = criterion(logits, labels)
            total_loss += loss.item() * signals.size(0)
            preds = logits.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            for p, l in zip(preds.cpu().tolist(), labels.cpu().tolist()):
                ct[l] = ct.get(l, 0) + 1
                if p == l:
                    cc[l] = cc.get(l, 0) + 1

    acc = 100.0 * correct / max(1, total)
    avg_loss = total_loss / max(1, total)
    return avg_loss, acc, (cc, ct)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  ARNN v1 vs v3 — FSDD with Augmentation")
    print("  v3 = SpectralExcitation + MultiScale + SR Gate + ModeCoupling")
    print("=" * 65)
    print(f"  Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")
    print()

    # 1. Download
    download_fsdd()

    # 2. Load datasets — train WITH augmentation, test WITHOUT
    print(f"\nLoading FSDD from {DATA_DIR}...")
    train_dataset = FSDDDataset(DATA_DIR, augment_fn=augment)
    test_dataset = FSDDDataset(DATA_DIR, augment_fn=None)
    class_names = train_dataset.class_names
    print(f"  Total samples: {len(train_dataset)}")
    print(f"  Classes: {class_names}")

    # 3. Split (same seed for both so indices match)
    train_size = int(len(train_dataset) * TRAIN_SPLIT)
    test_size = len(train_dataset) - train_size
    gen = torch.Generator().manual_seed(42)

    train_indices, test_indices = random_split(
        range(len(train_dataset)), [train_size, test_size], generator=gen
    )

    # Build subset datasets
    from torch.utils.data import Subset
    train_set = Subset(train_dataset, train_indices.indices)
    test_set = Subset(test_dataset, test_indices.indices)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=(DEVICE.type == "cuda"))
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=(DEVICE.type == "cuda"))
    print(f"  Train: {len(train_set)} (with augmentation)  |  Test: {len(test_set)}")

    # 4. Train models
    results = {}
    models_to_test = [
        ("ARNN v1 small  (baseline)",     arnn_small),
        ("ARNN v3 small  (multi-scale)",  arnn_v3_small),
        ("ARNN v3 tiny   (multi-scale)",  arnn_v3_tiny),
    ]

    for name, builder in models_to_test:
        model = builder(input_length=TARGET_LEN, num_classes=len(class_names))
        acc, trained = train_model(model, train_loader, test_loader, name)
        _, final_acc, (cc, ct) = evaluate(trained, test_loader)
        results[name] = {
            "accuracy": final_acc,
            "per_class": (cc, ct),
            "params": sum(p.numel() for p in trained.parameters()),
        }

    # 5. Summary
    print("\n" + "=" * 70)
    print("  RESULTS — FSDD (digits 0-9)")
    print("=" * 70)
    print(f"  {'Model':<40s} {'Params':>10s} {'Accuracy':>10s}")
    print("  " + "─" * 62)
    for name, info in results.items():
        print(f"  {name:<40s} {info['params']:>10,} {info['accuracy']:>9.2f}%")

    # Per-class for best
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best_info = results[best_name]
    cc, ct = best_info["per_class"]
    print(f"\n  Best model: {best_name}  ({best_info['accuracy']:.2f}%)")
    print(f"  Per-digit accuracy:")
    for idx, cls_name in enumerate(class_names):
        c = cc.get(idx, 0)
        t = ct.get(idx, 0)
        a = 100.0 * c / max(1, t)
        print(f"    Digit {cls_name}: {c}/{t}  ({a:.1f}%)")

    # Improvement summary
    v1_acc = [v["accuracy"] for k, v in results.items() if "v1" in k]
    v3_acc = [v["accuracy"] for k, v in results.items() if "v3" in k]
    if v1_acc and v3_acc:
        v1_best = max(v1_acc)
        v3_best = max(v3_acc)
        diff = v3_best - v1_best
        print(f"\n  v1 best: {v1_best:.2f}%  →  v3 best: {v3_best:.2f}%  (Δ = {diff:+.2f}%)")

    print("=" * 70)


if __name__ == "__main__":
    main()
