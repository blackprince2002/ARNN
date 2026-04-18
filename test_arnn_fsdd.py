"""
ARNN v1 vs v2 Comparison on Free Spoken Digit Dataset (FSDD)

This script:
1. Downloads FSDD (digits 0-9, 6 speakers, ~3000 recordings at 8 kHz)
2. Trains ARNN v1 (tiny + small)
3. Trains ARNN v2 (tiny + small) — with novel StochasticResonanceGate + NonlinearModeCoupling
4. Reports per-class accuracy and compares all four models

New dataset — not previously tested with ARNN.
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

from arnn_core import arnn_tiny, arnn_small, arnn_v2_tiny, arnn_v2_small
from download_fsdd import download_fsdd

# ── Config ───────────────────────────────────────────────────────────────────
TARGET_SR = 8000
TARGET_LEN = 8000          # 1 second at 8 kHz
EPOCHS = 30
BATCH_SIZE = 16
LR = 0.001
TRAIN_SPLIT = 0.8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data/fsdd")


# ── Audio preprocessing (same pipeline as app.py) ────────────────────────────
def preprocess(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)

    # Resample to target
    if sr != TARGET_SR and sr > 0:
        n_samples = int(len(audio) * TARGET_SR / sr)
        audio = resample(audio, n_samples).astype(np.float32)

    # Pre-emphasis
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])

    # Trim silence
    threshold = 0.02 * np.max(np.abs(audio) + 1e-8)
    above = np.where(np.abs(audio) > threshold)[0]
    if len(above) > 0:
        audio = audio[above[0]: above[-1] + 1]

    # Peak normalize
    peak = np.max(np.abs(audio)) + 1e-8
    audio = audio / peak

    # Pad / truncate
    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]

    return audio.astype(np.float32)


# ── Dataset ──────────────────────────────────────────────────────────────────
class FSDDDataset(Dataset):
    def __init__(self, root: Path):
        self.samples = []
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
        return torch.tensor(signal, dtype=torch.float32), label


# ── Training ─────────────────────────────────────────────────────────────────
def train_model(model, train_loader, test_loader, model_name):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    best_state = None

    print(f"\n{'═'*60}")
    print(f"  Training: {model_name}")
    params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {params:,}  |  Device: {DEVICE}")
    print(f"{'═'*60}")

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
            optimizer.step()

            running_loss += loss.item() * signals.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        train_acc = 100.0 * correct / total
        train_loss = running_loss / total

        # Evaluate every 5 epochs or on last
        if epoch % 5 == 0 or epoch == EPOCHS:
            test_loss, test_acc, per_class = evaluate(model, test_loader)
            tag = ""
            if test_acc > best_acc:
                best_acc = test_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                tag = "  ★ best"
            print(f"  Epoch {epoch:3d}/{EPOCHS}  "
                  f"train_loss={train_loss:.4f}  train_acc={train_acc:.1f}%  "
                  f"test_acc={test_acc:.1f}%{tag}")

    elapsed = time.time() - t0
    print(f"  Finished in {elapsed:.1f}s.  Best test accuracy: {best_acc:.2f}%")

    # Restore best weights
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
    class_correct = {}
    class_total = {}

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
                class_total[l] = class_total.get(l, 0) + 1
                if p == l:
                    class_correct[l] = class_correct.get(l, 0) + 1

    acc = 100.0 * correct / max(1, total)
    avg_loss = total_loss / max(1, total)
    return avg_loss, acc, (class_correct, class_total)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  ARNN v1 vs v2 — Free Spoken Digit Dataset (FSDD)")
    print("  New dataset: digits 0-9, 6 speakers, ~3000 recordings")
    print("=" * 60)

    # 1. Download
    download_fsdd()

    # 2. Load dataset
    print(f"\nLoading FSDD from {DATA_DIR}...")
    dataset = FSDDDataset(DATA_DIR)
    print(f"  Total samples: {len(dataset)}")
    print(f"  Classes: {dataset.class_names}")

    # 3. Split
    train_size = int(len(dataset) * TRAIN_SPLIT)
    test_size = len(dataset) - train_size
    train_set, test_set = random_split(
        dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    print(f"  Train: {train_size}  |  Test: {test_size}")

    # 4. Train all four models
    results = {}
    models_to_test = [
        ("ARNN v1 tiny",  arnn_tiny),
        ("ARNN v1 small", arnn_small),
        ("ARNN v2 tiny  (novel layers)", arnn_v2_tiny),
        ("ARNN v2 small (novel layers)", arnn_v2_small),
    ]

    for name, builder in models_to_test:
        model = builder(input_length=TARGET_LEN, num_classes=len(dataset.class_names))
        acc, trained = train_model(model, train_loader, test_loader, name)

        # Final per-class eval
        _, final_acc, (cc, ct) = evaluate(trained, test_loader)
        results[name] = {
            "accuracy": final_acc,
            "per_class": (cc, ct),
            "params": sum(p.numel() for p in trained.parameters()),
        }

    # 5. Summary
    print("\n" + "=" * 70)
    print("  COMPARISON RESULTS — FSDD (digits 0-9)")
    print("=" * 70)
    print(f"  {'Model':<40s} {'Params':>10s} {'Accuracy':>10s}")
    print("  " + "─" * 62)
    for name, info in results.items():
        print(f"  {name:<40s} {info['params']:>10,} {info['accuracy']:>9.2f}%")

    print()

    # Per-class breakdown for best model
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best_info = results[best_name]
    cc, ct = best_info["per_class"]
    print(f"  Best model: {best_name}  ({best_info['accuracy']:.2f}%)")
    print(f"  Per-class accuracy:")
    for idx, cls_name in enumerate(dataset.class_names):
        c = cc.get(idx, 0)
        t = ct.get(idx, 0)
        a = 100.0 * c / max(1, t)
        print(f"    Digit {cls_name}: {c}/{t}  ({a:.1f}%)")

    print("\n" + "=" * 70)
    # v2 improvement
    v1_best = max(results[n]["accuracy"] for n in results if "v1" in n)
    v2_best = max(results[n]["accuracy"] for n in results if "v2" in n)
    diff = v2_best - v1_best
    print(f"  v1 best: {v1_best:.2f}%  |  v2 best: {v2_best:.2f}%  |  Δ = {diff:+.2f}%")
    print("=" * 70)


if __name__ == "__main__":
    main()
