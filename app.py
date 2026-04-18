"""Flask backend for end-to-end ARNN workflow controlled from frontend."""

from __future__ import annotations

import io
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from scipy.io import wavfile
from scipy.signal import resample
from torch.utils.data import DataLoader, Dataset, random_split

from arnn_core import arnn_small, arnn_tiny, arnn_v2_small, arnn_v2_tiny, arnn_v3_small, arnn_v3_tiny
from arnn_inference import ARNNClassifier, create_dummy_weights


app = Flask(__name__)
CORS(app)

DATA_ROOT = Path("data")
USER_DATASETS_ROOT = DATA_ROOT / "custom_datasets"
MODEL_ROOT = Path("models")
TARGET_SAMPLE_RATE = 8000
TARGET_SIGNAL_LENGTH = 8000  # 1 second at 8kHz - raw waveform input to ARNN

USER_DATASETS_ROOT.mkdir(parents=True, exist_ok=True)
MODEL_ROOT.mkdir(parents=True, exist_ok=True)


state_lock = threading.Lock()
APP_STATE = {
    "active_train_job": None,
    "train_log": [],
    "train_result": None,
    "loaded_models": {},
}


arnn_fallback = ARNNClassifier()
arnn_fallback.load_weights(create_dummy_weights())


class FolderAudioDataset(Dataset):
    """Generic dataset loader for class folders containing WAV files."""

    def __init__(self, dataset_path: Path, class_names: list[str], target_length: int = TARGET_SIGNAL_LENGTH):
        self.samples: list[np.ndarray] = []
        self.labels: list[int] = []
        self.class_names = class_names
        self.target_length = target_length

        for class_index, class_name in enumerate(class_names):
            class_dir = dataset_path / class_name
            if not class_dir.exists():
                continue

            wav_files = sorted(class_dir.glob("*.wav"))
            for wav_file in wav_files:
                sr, audio = wavfile.read(wav_file)
                audio = self._to_float(audio)
                audio = preprocess_audio(audio, sr)
                self.samples.append(audio)
                self.labels.append(class_index)

    @staticmethod
    def _to_float(audio: np.ndarray) -> np.ndarray:
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if audio.dtype == np.int16:
            return audio.astype(np.float32) / 32768.0
        if audio.dtype == np.int32:
            return audio.astype(np.float32) / 2147483648.0
        return audio.astype(np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        signal = torch.tensor(self.samples[idx], dtype=torch.float32)
        label = self.labels[idx]
        return signal, label




def trim_silence(audio: np.ndarray, threshold: float = 0.02, pad_samples: int = 400) -> np.ndarray:
    """Trim leading/trailing silence so the ARNN focuses on the actual spoken word."""
    energy = np.abs(audio)
    above = np.where(energy > threshold)[0]
    if len(above) == 0:
        return audio  # no speech found, return as-is
    start = max(0, above[0] - pad_samples)
    end = min(len(audio), above[-1] + pad_samples)
    return audio[start:end]


def preprocess_audio(audio: np.ndarray, fs_orig: int, target_length: int = TARGET_SIGNAL_LENGTH) -> np.ndarray:
    """Resample, pre-emphasize, trim silence, pad/trim to fixed length, normalize."""
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if fs_orig != TARGET_SAMPLE_RATE:
        num_samples = int(len(audio) * TARGET_SAMPLE_RATE / fs_orig)
        audio = resample(audio, num_samples)

    # Pre-emphasis filter: boost high-frequency consonant details
    # y[n] = x[n] - 0.97 * x[n-1]  (standard speech preprocessing)
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])

    # Trim silence so ARNN processes the actual spoken word
    audio = trim_silence(audio, threshold=0.02, pad_samples=400)

    if len(audio) > target_length:
        audio = audio[:target_length]
    elif len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))

    # Normalize to peak amplitude
    peak = np.max(np.abs(audio)) + 1e-8
    audio = (audio / peak).astype(np.float32)
    return audio


def resolve_dataset_path(dataset_name: str) -> Path:
    direct = DATA_ROOT / dataset_name
    custom = USER_DATASETS_ROOT / dataset_name
    if direct.exists():
        return direct
    if custom.exists():
        return custom
    return custom


def collect_dataset_meta(dataset_path: Path) -> dict:
    class_names = sorted([d.name for d in dataset_path.iterdir() if d.is_dir()])
    classes = []
    total = 0
    for class_name in class_names:
        count = len(list((dataset_path / class_name).glob("*.wav")))
        total += count
        classes.append({"name": class_name, "samples": count})
    return {
        "name": dataset_path.name,
        "path": str(dataset_path),
        "classes": classes,
        "total_samples": total,
    }


def list_all_datasets() -> list[dict]:
    datasets = []

    if DATA_ROOT.exists():
        for item in sorted(DATA_ROOT.iterdir()):
            if not item.is_dir() or item.name == "custom_datasets":
                continue
            class_dirs = [d for d in item.iterdir() if d.is_dir()]
            if class_dirs:
                datasets.append(collect_dataset_meta(item))

    if USER_DATASETS_ROOT.exists():
        for item in sorted(USER_DATASETS_ROOT.iterdir()):
            if not item.is_dir():
                continue
            class_dirs = [d for d in item.iterdir() if d.is_dir()]
            if class_dirs:
                datasets.append(collect_dataset_meta(item))

    return datasets


def get_model_builder(model_size: str):
    builders = {
        "tiny": arnn_tiny,
        "small": arnn_small,
        "v2_tiny": arnn_v2_tiny,
        "v2_small": arnn_v2_small,
        "v3_tiny": arnn_v3_tiny,
        "v3_small": arnn_v3_small,
    }
    return builders.get(model_size, arnn_tiny)


def evaluate_model(model, data_loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    per_class_correct: dict[int, int] = {}
    per_class_total: dict[int, int] = {}

    with torch.no_grad():
        for signals, labels in data_loader:
            signals = signals.to(device)
            labels = labels.to(device)
            outputs = model(signals)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            for i in range(labels.size(0)):
                label = int(labels[i].item())
                is_correct = int(predicted[i] == labels[i])
                per_class_correct[label] = per_class_correct.get(label, 0) + is_correct
                per_class_total[label] = per_class_total.get(label, 0) + 1

    avg_loss = total_loss / max(1, len(data_loader))
    accuracy = 100.0 * correct / max(1, total)
    return avg_loss, accuracy, per_class_correct, per_class_total


def run_train_job(config: dict):
    dataset_name = config["dataset"]
    dataset_path = resolve_dataset_path(dataset_name)
    model_size = config["model_size"]
    epochs = config["epochs"]
    batch_size = config["batch_size"]
    learning_rate = config["learning_rate"]
    train_split = config["train_split"]

    with state_lock:
        APP_STATE["train_log"] = []
        APP_STATE["train_result"] = None

    def log(message: str):
        with state_lock:
            APP_STATE["train_log"].append(message)

    try:
        class_names = sorted([d.name for d in dataset_path.iterdir() if d.is_dir()])
        if len(class_names) < 2:
            raise ValueError("Dataset must contain at least 2 class folders.")

        dataset = FolderAudioDataset(dataset_path, class_names, target_length=TARGET_SIGNAL_LENGTH)
        if len(dataset) < 8:
            raise ValueError("Dataset is too small. Add at least 8 samples.")

        train_size = int(len(dataset) * train_split)
        test_size = len(dataset) - train_size
        if train_size < 2 or test_size < 1:
            raise ValueError("Split produced invalid train/test sizes.")

        train_dataset, test_dataset = random_split(
            dataset,
            [train_size, test_size],
            generator=torch.Generator().manual_seed(42),
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        model_builder = get_model_builder(model_size)
        model = model_builder(input_length=TARGET_SIGNAL_LENGTH, num_classes=len(class_names)).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        # Cosine annealing: smoothly decays LR over all epochs, never kills it early
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=learning_rate * 0.05)

        best_acc = 0.0
        best_state = None
        patience = 15  # early stopping patience
        epochs_no_improve = 0
        log(
            f"Training started on {device_name}. samples={len(dataset)} train={train_size} test={test_size} "
            f"epochs={epochs} batch={batch_size} (early stop patience={patience})"
        )

        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            correct = 0
            total = 0

            for signals, labels in train_loader:
                signals = signals.to(device)
                labels = labels.to(device)

                # Mild augmentation: enough to generalise, not enough to destroy signal
                B, L = signals.shape

                # 1. Amplitude scaling ±20%
                scale = 0.8 + torch.rand(B, 1, device=device) * 0.4
                signals = signals * scale

                # 2. Light Gaussian noise
                noise = torch.randn_like(signals) * 0.015
                signals = signals + noise

                # Re-normalize after augmentation
                peak = signals.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8)
                signals = signals / peak

                optimizer.zero_grad()
                outputs = model(signals)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

            train_loss = total_loss / max(1, len(train_loader))
            train_acc = 100.0 * correct / max(1, total)

            test_loss, test_acc, _, _ = evaluate_model(model, test_loader, device)
            if test_acc > best_acc:
                best_acc = test_acc
                best_state = model.state_dict()
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']

            log(
                f"Epoch {epoch + 1}/{epochs} - "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% "
                f"test_loss={test_loss:.4f} test_acc={test_acc:.2f}% lr={current_lr:.6f}"
            )

            with state_lock:
                if APP_STATE["active_train_job"]:
                    APP_STATE["active_train_job"]["progress"] = round(((epoch + 1) / epochs) * 100.0, 1)

            # Early stopping: stop if test accuracy hasn't improved
            if epochs_no_improve >= patience:
                log(f"Early stopping at epoch {epoch + 1}. No improvement for {patience} epochs. Best test_acc={best_acc:.2f}%")
                break

        if best_state is None:
            best_state = model.state_dict()

        model.load_state_dict(best_state)

        model_path = MODEL_ROOT / f"arnn_{dataset_name}_{model_size}.pth"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "input_length": TARGET_SIGNAL_LENGTH,
                "sample_rate": TARGET_SAMPLE_RATE,
                "model_size": model_size,
                "dataset": dataset_name,
                "best_test_acc": best_acc,
            },
            model_path,
        )

        final_test_loss, final_test_acc, class_correct, class_total = evaluate_model(model, test_loader, device)
        per_class = []
        for idx, class_name in enumerate(class_names):
            total_samples = class_total.get(idx, 0)
            correct_samples = class_correct.get(idx, 0)
            accuracy = 100.0 * correct_samples / max(1, total_samples)
            per_class.append(
                {
                    "class": class_name,
                    "accuracy": round(accuracy, 2),
                    "correct": int(correct_samples),
                    "total": int(total_samples),
                }
            )

        trained_entry = {
            "model_path": str(model_path),
            "dataset": dataset_name,
            "model_size": model_size,
            "class_names": class_names,
            "input_length": TARGET_SIGNAL_LENGTH,
            "sample_rate": TARGET_SAMPLE_RATE,
            "state_dict": model.state_dict(),
        }

        with state_lock:
            APP_STATE["loaded_models"][dataset_name] = trained_entry
            APP_STATE["train_result"] = {
                "dataset": dataset_name,
                "model_size": model_size,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "best_test_accuracy": round(best_acc, 2),
                "final_test_accuracy": round(final_test_acc, 2),
                "final_test_loss": round(final_test_loss, 4),
                "per_class": per_class,
                "model_path": str(model_path),
            }
            APP_STATE["active_train_job"] = None

        log(f"Training finished. best_test_acc={best_acc:.2f}% model={model_path}")

    except Exception as exc:
        with state_lock:
            APP_STATE["active_train_job"] = None
            APP_STATE["train_result"] = {"error": str(exc)}
            APP_STATE["train_log"].append(f"Training failed: {exc}")


def get_model_for_file(model_filename: str):
    """Load a model by exact filename from MODEL_ROOT (e.g. 'arnn_1234_tiny.pth')."""
    model_path = MODEL_ROOT / model_filename
    if not model_path.exists():
        return None, None, None
    cache_key = f"__file__{model_filename}"
    with state_lock:
        cached = APP_STATE["loaded_models"].get(cache_key)
    if cached:
        builder = get_model_builder(cached["model_size"])
        model = builder(input_length=cached["input_length"], num_classes=len(cached["class_names"]))
        model.load_state_dict(cached["state_dict"])
        model.eval()
        return model, cached["class_names"], cached["sample_rate"], cached["input_length"]
    checkpoint = torch.load(model_path, map_location="cpu")
    model_size = checkpoint.get("model_size", "tiny")
    class_names = checkpoint.get("class_names", ["class_0", "class_1"])
    sample_rate = checkpoint.get("sample_rate", TARGET_SAMPLE_RATE)
    input_length = checkpoint.get("input_length", TARGET_SIGNAL_LENGTH)
    builder = get_model_builder(model_size)
    model = builder(input_length=input_length, num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()
    with state_lock:
        APP_STATE["loaded_models"][cache_key] = {
            "model_size": model_size,
            "class_names": class_names,
            "input_length": input_length,
            "sample_rate": sample_rate,
            "state_dict": model.state_dict(),
        }
    return model, class_names, sample_rate, input_length


def get_model_for_dataset(dataset_name: str):
    with state_lock:
        cached = APP_STATE["loaded_models"].get(dataset_name)

    if cached:
        builder = get_model_builder(cached["model_size"])
        model = builder(input_length=cached["input_length"], num_classes=len(cached["class_names"]))
        model.load_state_dict(cached["state_dict"])
        return model, cached["class_names"], cached["sample_rate"], cached["input_length"]

    model_candidates = sorted(MODEL_ROOT.glob(f"arnn_{dataset_name}_*.pth"))
    if not model_candidates:
        return None, None, None

    checkpoint = torch.load(model_candidates[-1], map_location="cpu")
    model_size = checkpoint.get("model_size", "tiny")
    class_names = checkpoint.get("class_names", ["class_0", "class_1"])
    sample_rate = checkpoint.get("sample_rate", TARGET_SAMPLE_RATE)
    input_length = checkpoint.get("input_length", TARGET_SIGNAL_LENGTH)

    builder = get_model_builder(model_size)
    model = builder(input_length=input_length, num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()

    with state_lock:
        APP_STATE["loaded_models"][dataset_name] = {
            "model_path": str(model_candidates[-1]),
            "dataset": dataset_name,
            "model_size": model_size,
            "class_names": class_names,
            "input_length": input_length,
            "sample_rate": sample_rate,
            "state_dict": model.state_dict(),
        }

    return model, class_names, sample_rate, input_length


def parse_audio_payload():
    if request.is_json:
        data = request.get_json(force=True)
        audio = np.array(data.get("audio", []), dtype=np.float32)
        sample_rate = int(data.get("sample_rate", 16000))
        return audio, sample_rate, data

    if "audio" in request.files:
        raw = request.files["audio"].read()
        sample_rate, audio = wavfile.read(io.BytesIO(raw))
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        else:
            audio = audio.astype(np.float32)
        form_data = {key: request.form.get(key) for key in request.form.keys()}
        return audio, int(sample_rate), form_data

    raise ValueError("Missing audio payload. Send JSON {audio, sample_rate} or multipart with audio file.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    with state_lock:
        active_job = APP_STATE["active_train_job"]
    return jsonify(
        {
            "status": "healthy",
            "api": "ARNN End-to-End Workflow",
            "version": "2.0",
            "active_train_job": active_job,
        }
    )


@app.route("/api/datasets", methods=["GET"])
def datasets_list():
    return jsonify({"datasets": list_all_datasets()})


@app.route("/api/datasets/create", methods=["POST"])
def datasets_create():
    data = request.get_json(force=True)
    name = str(data.get("name", "")).strip()
    classes = data.get("classes", [])
    classes = [str(c).strip() for c in classes if str(c).strip()]

    if not name:
        return jsonify({"error": "Dataset name is required."}), 400
    if len(classes) < 2:
        return jsonify({"error": "Provide at least 2 classes."}), 400

    dataset_path = USER_DATASETS_ROOT / name
    dataset_path.mkdir(parents=True, exist_ok=True)
    for class_name in classes:
        (dataset_path / class_name).mkdir(parents=True, exist_ok=True)

    return jsonify({"message": "Dataset created", "dataset": collect_dataset_meta(dataset_path)})


@app.route("/api/datasets/sample", methods=["POST"])
def datasets_add_sample():
    audio, sample_rate, data = parse_audio_payload()
    dataset_name = str(data.get("dataset", "")).strip()
    class_name = str(data.get("class_name", "")).strip()

    if not dataset_name or not class_name:
        return jsonify({"error": "dataset and class_name are required."}), 400

    dataset_path = resolve_dataset_path(dataset_name)
    class_dir = dataset_path / class_name
    class_dir.mkdir(parents=True, exist_ok=True)

    processed = preprocess_audio(audio, sample_rate)
    count = len(list(class_dir.glob("*.wav"))) + 1
    output_path = class_dir / f"{class_name}_{count:04d}.wav"
    wavfile.write(output_path, TARGET_SAMPLE_RATE, (processed * 32767).astype(np.int16))

    # Also save original quality copy for human playback/verification
    playback_dir = class_dir / "_playback"
    playback_dir.mkdir(exist_ok=True)
    raw_audio = np.array(audio, dtype=np.float32)
    if raw_audio.ndim > 1:
        raw_audio = np.mean(raw_audio, axis=1)
    peak = np.max(np.abs(raw_audio)) + 1e-8
    raw_audio = raw_audio / peak
    wavfile.write(playback_dir / f"{class_name}_{count:04d}.wav", sample_rate, (raw_audio * 32767).astype(np.int16))

    return jsonify(
        {
            "message": "Sample saved",
            "dataset": dataset_name,
            "class_name": class_name,
            "file": str(output_path),
            "samples_in_class": count,
        }
    )


@app.route("/api/models", methods=["GET"])
def models_list():
    models = []
    for model_file in sorted(MODEL_ROOT.glob("arnn_*.pth")):
        # Parse dataset and size from filename pattern: arnn_<dataset>_<size>.pth
        stem = model_file.stem  # e.g. "arnn_1234_tiny"
        parts = stem.split("_", 2)  # ["arnn", "<dataset>", "<size>"]
        dataset = "_".join(parts[1:-1]) if len(parts) >= 3 else stem
        size = parts[-1] if len(parts) >= 3 else "unknown"
        try:
            checkpoint = torch.load(model_file, map_location="cpu")
            class_names = checkpoint.get("class_names", [])
        except Exception:
            class_names = []
        models.append({
            "name": model_file.name,
            "label": f"{dataset} ({size})",
            "dataset": dataset,
            "size": size,
            "class_names": class_names,
        })
    return jsonify({"models": models})


@app.route("/api/train/start", methods=["POST"])
def train_start():
    data = request.get_json(force=True)

    dataset = str(data.get("dataset", "")).strip()
    epochs = int(data.get("epochs", 30))
    batch_size = int(data.get("batch_size", 8))
    learning_rate = float(data.get("learning_rate", 0.001))
    model_size = str(data.get("model_size", "tiny")).strip().lower()
    train_split = float(data.get("train_split", 0.8))

    if not dataset:
        return jsonify({"error": "dataset is required."}), 400
    if model_size not in {"tiny", "small", "v2_tiny", "v2_small", "v3_tiny", "v3_small"}:
        return jsonify({"error": "model_size must be tiny, small, v2_tiny, v2_small, v3_tiny, or v3_small."}), 400
    if epochs < 1 or epochs > 1000:
        return jsonify({"error": "epochs must be between 1 and 1000."}), 400
    if batch_size < 1 or batch_size > 1024:
        return jsonify({"error": "batch_size must be between 1 and 1024."}), 400
    if not (0.1 <= train_split <= 0.95):
        return jsonify({"error": "train_split must be in [0.1, 0.95]."}), 400

    dataset_path = resolve_dataset_path(dataset)
    if not dataset_path.exists():
        return jsonify({"error": f"Dataset not found: {dataset}"}), 404

    with state_lock:
        if APP_STATE["active_train_job"] is not None:
            return jsonify({"error": "A training job is already running."}), 409

        job = {
            "dataset": dataset,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "model_size": model_size,
            "train_split": train_split,
            "started_at": time.time(),
            "progress": 0.0,
        }
        APP_STATE["active_train_job"] = job
        APP_STATE["train_log"] = []
        APP_STATE["train_result"] = None

    worker = threading.Thread(
        target=run_train_job,
        kwargs={"config": job},
        daemon=True,
    )
    worker.start()

    return jsonify({"message": "Training started", "job": job})


@app.route("/api/train/status", methods=["GET"])
def train_status():
    with state_lock:
        return jsonify(
            {
                "active_job": APP_STATE["active_train_job"],
                "log": APP_STATE["train_log"][-100:],
                "result": APP_STATE["train_result"],
            }
        )


@app.route("/api/test/run", methods=["POST"])
def test_run():
    data = request.get_json(force=True)
    dataset = str(data.get("dataset", "")).strip()
    batch_size = int(data.get("batch_size", 8))
    train_split = float(data.get("train_split", 0.8))

    if not dataset:
        return jsonify({"error": "dataset is required."}), 400

    dataset_path = resolve_dataset_path(dataset)
    if not dataset_path.exists():
        return jsonify({"error": f"Dataset not found: {dataset}"}), 404

    class_names = sorted([d.name for d in dataset_path.iterdir() if d.is_dir()])
    if len(class_names) < 2:
        return jsonify({"error": "Dataset must include at least 2 classes."}), 400

    dataset_obj = FolderAudioDataset(dataset_path, class_names, target_length=TARGET_SIGNAL_LENGTH)
    if len(dataset_obj) < 4:
        return jsonify({"error": "Dataset too small for test split."}), 400

    train_size = int(len(dataset_obj) * train_split)
    test_size = len(dataset_obj) - train_size
    if test_size < 1:
        return jsonify({"error": "Invalid train/test split."}), 400

    _, test_dataset = random_split(
        dataset_obj,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model, loaded_class_names, _, _input_len = get_model_for_dataset(dataset)
    if model is None:
        return jsonify({"error": "No trained model found for this dataset."}), 404

    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    test_loss, test_acc, class_correct, class_total = evaluate_model(model, test_loader, device)

    per_class = []
    for idx, class_name in enumerate(loaded_class_names):
        total_samples = class_total.get(idx, 0)
        correct_samples = class_correct.get(idx, 0)
        acc = 100.0 * correct_samples / max(1, total_samples)
        per_class.append(
            {
                "class": class_name,
                "accuracy": round(acc, 2),
                "correct": int(correct_samples),
                "total": int(total_samples),
            }
        )

    return jsonify(
        {
            "dataset": dataset,
            "loss": round(test_loss, 4),
            "accuracy": round(test_acc, 2),
            "samples": len(test_dataset),
            "per_class": per_class,
        }
    )


@app.route("/api/classify", methods=["POST"])
def classify_audio():
    try:
        start_time = time.time()
        audio, sample_rate, data = parse_audio_payload()
        dataset_name = str(data.get("dataset", "")).strip()
        model_file = str(data.get("model_file", "")).strip()

        if model_file:
            model, class_names, model_sr, model_input_len = get_model_for_file(model_file)
            if model is None:
                return jsonify({"error": f"Model file not found: {model_file}"}), 404
        elif dataset_name:
            model, class_names, model_sr, model_input_len = get_model_for_dataset(dataset_name)
            if model is None:
                return jsonify({"error": f"No trained model found for dataset: {dataset_name}"}), 404
        else:
            model, class_names, model_sr, model_input_len = None, None, None, TARGET_SIGNAL_LENGTH

        if model is not None:
            signal = preprocess_audio(audio, sample_rate if sample_rate else model_sr, target_length=model_input_len)
            tensor = torch.tensor(signal, dtype=torch.float32).unsqueeze(0)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            model.eval()
            tensor = tensor.to(device)

            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])
            prediction = class_names[pred_idx]

            result = {
                "prediction": prediction,
                "confidence": confidence,
                "class_probabilities": {
                    class_names[i]: float(probs[i]) for i in range(len(class_names))
                },
                "features": [float(np.mean(np.abs(signal))), float(np.std(signal)), 0.0, 0.0, 0.0],
                "resonance_spectrum": {},
            }
        else:
            result = arnn_fallback.predict(audio, fs_orig=sample_rate)

        processing_time_ms = (time.time() - start_time) * 1000.0
        result["processing_time_ms"] = round(processing_time_ms, 2)
        return jsonify(result)

    except Exception as exc:
        return jsonify({"error": str(exc), "prediction": "ERROR", "confidence": 0.0}), 500


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("ARNN End-to-End API")
    print("Dataset control + train + test + inference")
    print("=" * 60)
    print("Open frontend at http://localhost:3000")
    print("API at http://localhost:5000")
    print("=" * 60 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5000)
