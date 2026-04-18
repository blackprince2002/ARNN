"""
ARNN v1 vs v3 on Custom Dataset (1234) — Your Own Voice Recordings

4 classes: digits 1, 2, 3, 4
80 samples per class, 320 total
8 kHz mono, 1-second clips

Small dataset → higher risk of overfitting, so we use:
  • Heavier augmentation
  • Smaller models (tiny)
  • More dropout via augmentation noise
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

from arnn_core import arnn_tiny, arnn_v3_tiny, arnn_v3_small

# ── Config ───────────────────────────────────────────────────────────────────
TARGET_SR = 8000
TARGET_LEN = 8000
EPOCHS = 60
BATCH_SIZE = 16
LR = 0.001
TRAIN_SPLIT = 0.75          # 75/25 split (small dataset needs more test samples)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data/custom_datasets/1234")

CLASS_NAMES = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
NUM_CLASSES = len(CLASS_NAMES)


# ── Preprocessing ────────────────────────────────────────────────────────────
def preprocess(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    if sr != TARGET_SR and sr > 0:
        n = int(len(audio) * TARGET_SR / sr)
        audio = resample(audio, n).astype(np.float32)
    # Pre-emphasis
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])
    # Normalize
    peak = np.max(np.abs(audio)) + 1e-8
    audio = audio / peak
    # Pad/truncate
    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]
    return audio.astype(np.float32)


# ── Augmentation (heavier for small dataset) ─────────────────────────────────
def augment(signal: np.ndarray) -> np.ndarray:
    # 1. Time shift (±15%)
    shift = np.random.randint(-TARGET_LEN // 7, TARGET_LEN // 7)
    signal = np.roll(signal, shift)

    # 2. Speed perturbation (0.85× – 1.15×)
    speed = np.random.uniform(0.85, 1.15)
    n_out = int(len(signal) / speed)
    if n_out != len(signal):
        signal = resample(signal, n_out).astype(np.float32)
        if len(signal) < TARGET_LEN:
            signal = np.pad(signal, (0, TARGET_LEN - len(signal)))
        else:
            signal = signal[:TARGET_LEN]

    # 3. Additive noise (SNR 15-35 dB)
    snr_db = np.random.uniform(15, 35)
    sig_power = np.mean(signal ** 2) + 1e-8
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.random.randn(len(signal)).astype(np.float32) * np.sqrt(noise_power)
    signal = signal + noise

    # 4. Random gain (±6 dB)
    gain_db = np.random.uniform(-6, 6)
    signal = signal * (10 ** (gain_db / 20))

    # 5. Random pitch shift via resampling (subtle)
    if np.random.rand() < 0.3:
        factor = np.random.uniform(0.95, 1.05)
        n_out = int(len(signal) * factor)
        signal = resample(signal, n_out).astype(np.float32)
        if len(signal) < TARGET_LEN:
            signal = np.pad(signal, (0, TARGET_LEN - len(signal)))
        else:
            signal = signal[:TARGET_LEN]

    # Re-normalize
    peak = np.max(np.abs(signal)) + 1e-8
    signal = signal / peak
    return signal


# ── Dataset ──────────────────────────────────────────────────────────────────
class CustomDataset(Dataset):
    def __init__(self, root: Path, class_names: list, train: bool = True):
        self.samples = []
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
            return torch.zeros(TARGET_LEN), label
        x = preprocess(audio, sr)
        if self.train:
            x = augment(x)
        return torch.tensor(x, dtype=torch.float32), label


# ── Training ─────────────────────────────────────────────────────────────────
def train_and_evaluate(model, name, train_loader, test_loader):
    model = model.to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())

    print()
    print("=" * 65)
    print(f"  {name}")
    print(f"  Parameters: {n_params:,}  |  Device: {DEVICE}")
    print(f"  Epochs: {EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LR}")
    print("=" * 65)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    best_state = None
    patience_counter = 0
    PATIENCE = 15
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        correct = total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            correct += (logits.argmax(1) == yb).sum().item()
            total += yb.size(0)
        scheduler.step()
        train_acc = correct / total * 100

        # Eval every 5 epochs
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
                print(f"  Early stopping at epoch {epoch}")
                break

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s.  Best test accuracy: {best_acc:.2f}%")
    return best_acc, best_state, n_params


def per_class_eval(model, state_dict, test_loader, class_names):
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    n_classes = len(class_names)
    correct_per = [0] * n_classes
    total_per = [0] * n_classes
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            preds = model(xb).argmax(1)
            for p, t in zip(preds, yb):
                total_per[t.item()] += 1
                if p.item() == t.item():
                    correct_per[t.item()] += 1
    print(f"\n  Per-class accuracy:")
    for i, name in enumerate(class_names):
        c, t = correct_per[i], total_per[i]
        acc = c / t * 100 if t > 0 else 0
        bar = "█" * int(acc / 5) + "░" * (20 - int(acc / 5))
        print(f"    Class '{name}': {c:3d}/{t:3d}  ({acc:5.1f}%)  {bar}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  ARNN v1 vs v3 — Custom Dataset (1234)")
    print("=" * 65)

    full_ds = CustomDataset(DATA_DIR, CLASS_NAMES, train=True)
    print(f"\n  Dataset: {len(full_ds)} samples, {NUM_CLASSES} classes")
    print(f"  Classes: {', '.join(CLASS_NAMES)}")

    n_train = int(len(full_ds) * TRAIN_SPLIT)
    n_test = len(full_ds) - n_train
    train_ds, test_ds = random_split(
        full_ds, [n_train, n_test],
        generator=torch.Generator().manual_seed(42),
    )
    test_indices = test_ds.indices
    test_ds_eval = torch.utils.data.Subset(
        CustomDataset(DATA_DIR, CLASS_NAMES, train=False), test_indices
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

    results = []

    # 1. v1 tiny
    m1 = arnn_tiny(TARGET_LEN, NUM_CLASSES)
    a1, s1, p1 = train_and_evaluate(m1, "ARNN v1 tiny   (baseline)", train_loader, test_loader)
    results.append(("ARNN v1 tiny   (baseline)", p1, a1))

    # 2. v3 tiny
    m2 = arnn_v3_tiny(TARGET_LEN, NUM_CLASSES)
    a2, s2, p2 = train_and_evaluate(m2, "ARNN v3 tiny   (multi-scale)", train_loader, test_loader)
    results.append(("ARNN v3 tiny   (multi-scale)", p2, a2))

    # 3. v3 small
    m3 = arnn_v3_small(TARGET_LEN, NUM_CLASSES)
    a3, s3, p3 = train_and_evaluate(m3, "ARNN v3 small  (multi-scale)", train_loader, test_loader)
    results.append(("ARNN v3 small  (multi-scale)", p3, a3))

    # ── Summary ──────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  RESULTS — Custom 1234 Dataset (your voice, 4 classes)")
    print("=" * 70)
    print(f"  {'Model':<45s} {'Params':>9s}  {'Accuracy':>8s}")
    print(f"  {'─' * 62}")
    for name, params, acc in results:
        print(f"  {name:<45s} {params:>9,d}  {acc:>7.2f}%")

    best_idx = max(range(len(results)), key=lambda i: results[i][2])
    best_name = results[best_idx][0]
    best_acc = results[best_idx][2]
    print(f"\n  Best model: {best_name} ({best_acc:.2f}%)")

    # Per-class for best v3
    best_v3_acc = max(a2, a3)
    if best_v3_acc == a3 and s3 is not None:
        ev = arnn_v3_small(TARGET_LEN, NUM_CLASSES)
        per_class_eval(ev, s3, test_loader, CLASS_NAMES)
    elif s2 is not None:
        ev = arnn_v3_tiny(TARGET_LEN, NUM_CLASSES)
        per_class_eval(ev, s2, test_loader, CLASS_NAMES)

    v3_best = max(a2, a3)
    delta = v3_best - a1
    print(f"\n  v1 best: {a1:.2f}%  →  v3 best: {v3_best:.2f}%  (Δ = {delta:+.2f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()
