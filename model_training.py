
import os
import json
import pickle
import random
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from skopt import gp_minimize
from skopt.space import Real, Categorical
from skopt.utils import use_named_args
from architecture import SpectralCNNEncoder, TemporalCNNEncoder, EncoderTrainingHead, reset_random
from feature_extraction import extract_mel_spectrogram, extract_acoustic_features
from speech_augmentation import augment_audio

SOURCE_DIR = Path("Data/Processed")
MODEL_DIR = Path("model")
SAMPLE_RATE = 16000
AUDIO_LENGTH = 48000
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
FEATURE_DIM = 128
DROPOUT = 0.3
PATIENCE = 10
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_recordings():
    recordings = []
    labels = []
    class_names = sorted([folder.name for folder in SOURCE_DIR.iterdir() if folder.is_dir()])
    if len(class_names) != 2:
        raise ValueError("Expected exactly two class folders: Parkinson and Healthy")
    class_to_index = {name: index for index, name in enumerate(class_names)}
    for class_name in class_names:
        for file_path in (SOURCE_DIR / class_name).rglob("*.wav"):
            signal, sample_rate = sf.read(file_path, dtype="float32")
            if signal.ndim == 2:
                signal = np.mean(signal, axis=1)
            if sample_rate != SAMPLE_RATE:
                raise ValueError(f"Unexpected sample rate in {file_path}")
            if len(signal) == 0:
                continue
            recordings.append(np.nan_to_num(signal).astype(np.float32))
            labels.append(class_to_index[class_name])
    if not recordings:
        raise ValueError("No processed recordings found")
    return recordings, np.asarray(labels, dtype=np.int64), class_names

def prepare_waveform(signal, augment=False):
    signal = np.asarray(signal, dtype=np.float32)
    if augment:
        signal = augment_audio(signal, SAMPLE_RATE)
    if len(signal) > AUDIO_LENGTH:
        start = (len(signal) - AUDIO_LENGTH) // 2
        signal = signal[start:start + AUDIO_LENGTH]
    elif len(signal) < AUDIO_LENGTH:
        signal = np.pad(signal, (0, AUDIO_LENGTH - len(signal)))
    peak = np.max(np.abs(signal))
    if peak > 1e-8:
        signal = signal / peak
    return signal.astype(np.float32)

def prepare_mel(signal):
    mel = extract_mel_spectrogram(signal, SAMPLE_RATE)
    mel = (mel - np.mean(mel)) / (np.std(mel) + 1e-8)
    return mel.astype(np.float32)

class SpeechDataset(Dataset):
    def __init__(self, recordings, labels, augment=False):
        self.recordings = recordings
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.recordings)

    def __getitem__(self, index):
        signal = prepare_waveform(self.recordings[index], self.augment)
        mel = prepare_mel(signal)
        waveform = torch.tensor(signal, dtype=torch.float32).unsqueeze(0)
        mel = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return mel, waveform, label

class DualEncoderTrainingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectral_encoder = SpectralCNNEncoder(FEATURE_DIM, FEATURE_DIM, DROPOUT)
        self.temporal_encoder = TemporalCNNEncoder(FEATURE_DIM, FEATURE_DIM, DROPOUT)
        self.spectral_classifier = nn.Linear(FEATURE_DIM, 2)
        self.temporal_classifier = nn.Linear(FEATURE_DIM, 2)

    def forward(self, mel, waveform):
        spectral = self.spectral_encoder(mel)
        temporal = self.temporal_encoder(waveform)
        spectral_output = self.spectral_classifier(spectral)
        temporal_output = self.temporal_classifier(temporal)
        return spectral_output, temporal_output

def train_encoders(train_recordings, train_labels):
    training_recordings, validation_recordings, training_labels, validation_labels = train_test_split(
        train_recordings,
        train_labels,
        test_size=0.15,
        random_state=SEED,
        stratify=train_labels
    )
    train_dataset = SpeechDataset(training_recordings, training_labels, augment=True)
    validation_dataset = SpeechDataset(validation_recordings, validation_labels, augment=False)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = DualEncoderTrainingModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    history = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": []
    }
    best_loss = float("inf")
    patience_counter = 0
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for mel, waveform, labels in train_loader:
            mel = mel.to(DEVICE)
            waveform = waveform.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad()
            spectral_output, temporal_output = model(mel, waveform)
            spectral_loss = criterion(spectral_output, labels)
            temporal_loss = criterion(temporal_output, labels)
            loss = (spectral_loss + temporal_loss) / 2
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            predictions = (spectral_output + temporal_output).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
        train_loss = running_loss / max(total, 1)
        train_accuracy = correct / max(total, 1)
        model.eval()
        validation_loss = 0.0
        validation_correct = 0
        validation_total = 0
        with torch.no_grad():
            for mel, waveform, labels in validation_loader:
                mel = mel.to(DEVICE)
                waveform = waveform.to(DEVICE)
                labels = labels.to(DEVICE)
                spectral_output, temporal_output = model(mel, waveform)
                loss = (
                    criterion(spectral_output, labels) +
                    criterion(temporal_output, labels)
                ) / 2
                validation_loss += loss.item() * labels.size(0)
                predictions = (spectral_output + temporal_output).argmax(dim=1)
                validation_correct += (predictions == labels).sum().item()
                validation_total += labels.size(0)
        validation_loss /= max(validation_total, 1)
        validation_accuracy = validation_correct / max(validation_total, 1)
        scheduler.step(validation_loss)
        history["train_loss"].append(float(train_loss))
        history["validation_loss"].append(float(validation_loss))
        history["train_accuracy"].append(float(train_accuracy))
        history["validation_accuracy"].append(float(validation_accuracy))
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {validation_loss:.4f} "
            f"Validation Accuracy: {validation_accuracy:.4f}"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            patience_counter = 0
            torch.save(model.spectral_encoder.state_dict(), MODEL_DIR / "spectral_encoder.pth")
            torch.save(model.temporal_encoder.state_dict(), MODEL_DIR / "temporal_encoder.pth")
        else:
            patience_counter += 1
        if patience_counter >= PATIENCE:
            print("Early stopping activated")
            break
    with open(MODEL_DIR / "history.json", "w") as file:
        json.dump(history, file, indent=4)
    return history

def load_best_encoders():
    spectral_encoder = SpectralCNNEncoder(FEATURE_DIM, FEATURE_DIM, DROPOUT).to(DEVICE)
    temporal_encoder = TemporalCNNEncoder(FEATURE_DIM, FEATURE_DIM, DROPOUT).to(DEVICE)
    spectral_encoder.load_state_dict(
        torch.load(MODEL_DIR / "spectral_encoder.pth", map_location=DEVICE, weights_only=True)
    )
    temporal_encoder.load_state_dict(
        torch.load(MODEL_DIR / "temporal_encoder.pth", map_location=DEVICE, weights_only=True)
    )
    spectral_encoder.eval()
    temporal_encoder.eval()
    return spectral_encoder, temporal_encoder

def extract_fused_features(recordings, spectral_encoder, temporal_encoder):
    spectral_features = []
    temporal_features = []
    acoustic_features = []
    for signal in recordings:
        waveform = prepare_waveform(signal)
        mel = prepare_mel(waveform)
        mel_tensor = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
        waveform_tensor = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            spectral = spectral_encoder(mel_tensor).squeeze(0).cpu().numpy()
            temporal = temporal_encoder(waveform_tensor).squeeze(0).cpu().numpy()
        acoustic = extract_acoustic_features(waveform, SAMPLE_RATE)
        spectral_features.append(spectral)
        temporal_features.append(temporal)
        acoustic_features.append(acoustic)
    spectral_features = np.asarray(spectral_features, dtype=np.float32)
    temporal_features = np.asarray(temporal_features, dtype=np.float32)
    acoustic_features = np.asarray(acoustic_features, dtype=np.float32)
    fused_features = np.concatenate(
        [spectral_features, temporal_features, acoustic_features],
        axis=1
    )
    return np.nan_to_num(fused_features, nan=0.0, posinf=0.0, neginf=0.0)

def optimize_svm(features, labels):
    search_space = [
        Real(1e-3, 1e3, prior="log-uniform", name="C"),
        Real(1e-4, 1e1, prior="log-uniform", name="gamma"),
        Categorical(["rbf", "linear", "poly"], name="kernel")
    ]
    class_counts = np.bincount(labels)
    folds = min(5, int(np.min(class_counts)))
    if folds < 2:
        raise ValueError("Insufficient samples per class for Bayesian optimization")
    cross_validation = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=SEED
    )

    @use_named_args(search_space)
    def objective(**parameters):
        classifier = SVC(
            C=parameters["C"],
            gamma=parameters["gamma"],
            kernel=parameters["kernel"],
            class_weight="balanced"
        )
        scores = cross_val_score(
            classifier,
            features,
            labels,
            cv=cross_validation,
            scoring="f1_macro",
            n_jobs=-1
        )
        return -float(np.mean(scores))

    result = gp_minimize(
        objective,
        search_space,
        n_calls=25,
        n_initial_points=8,
        random_state=SEED,
        acq_func="EI"
    )
    best_parameters = {
        "C": float(result.x[0]),
        "gamma": float(result.x[1]),
        "kernel": result.x[2],
        "cross_validation_f1": float(-result.fun)
    }
    return best_parameters

def calculate_metrics(classifier, features, labels):
    predictions = classifier.predict(features)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1_score": float(f1_score(labels, predictions, zero_division=0))
    }

def train_model():
    reset_random(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    recordings, labels, class_names = load_recordings()
    train_recordings, test_recordings, train_labels, test_labels = train_test_split(
        recordings,
        labels,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )
    print(f"Training recordings: {len(train_recordings)}")
    print(f"Testing recordings: {len(test_recordings)}")
    print(f"Classes: {class_names}")
    history = train_encoders(train_recordings, train_labels)
    spectral_encoder, temporal_encoder = load_best_encoders()
    train_features = extract_fused_features(
        train_recordings, spectral_encoder, temporal_encoder
    )
    test_features = extract_fused_features(
        test_recordings, spectral_encoder, temporal_encoder
    )
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    best_parameters = optimize_svm(train_features, train_labels)
    classifier = SVC(
        C=best_parameters["C"],
        gamma=best_parameters["gamma"],
        kernel=best_parameters["kernel"],
        class_weight="balanced",
        probability=True,
        random_state=SEED
    )
    classifier.fit(train_features, train_labels)
    train_metrics = calculate_metrics(classifier, train_features, train_labels)
    test_metrics = calculate_metrics(classifier, test_features, test_labels)
    with open(MODEL_DIR / "best_model.pkl", "wb") as file:
        pickle.dump(classifier, file)
    with open(MODEL_DIR / "feature_scaler.pkl", "wb") as file:
        pickle.dump(scaler, file)
    with open(MODEL_DIR / "best_parameters.json", "w") as file:
        json.dump(best_parameters, file, indent=4)
    with open(MODEL_DIR / "class_names.json", "w") as file:
        json.dump(class_names, file, indent=4)
    with open(MODEL_DIR / "training_metrics.json", "w") as file:
        json.dump(train_metrics, file, indent=4)
    with open(MODEL_DIR / "testing_metrics.json", "w") as file:
        json.dump(test_metrics, file, indent=4)
    print("Best SVM parameters:", best_parameters)
    print("Training metrics:", train_metrics)
    print("Testing metrics:", test_metrics)
    print("Training completed successfully")

if __name__ == "__main__":
    train_model()
