
import numpy as np
import librosa
import torch
from scipy.stats import skew, kurtosis

SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128
N_MFCC = 13
EPSILON = 1e-8

def load_signal(signal):
    signal = np.asarray(signal, dtype=np.float32)
    signal = np.nan_to_num(signal)
    if signal.ndim != 1:
        raise ValueError("Expected a mono audio waveform")
    if len(signal) == 0:
        raise ValueError("Empty audio signal")
    return signal

def extract_mel_spectrogram(signal, sample_rate=SAMPLE_RATE):
    signal = load_signal(signal)
    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.astype(np.float32)

def extract_spectral_features(signal, spectral_encoder, device, sample_rate=SAMPLE_RATE):
    mel = extract_mel_spectrogram(signal, sample_rate)
    mel = (mel - np.mean(mel)) / (np.std(mel) + EPSILON)
    mel_tensor = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    spectral_encoder.eval()
    with torch.no_grad():
        features = spectral_encoder(mel_tensor)
        features = features.reshape(features.size(0), -1)
    return features.squeeze(0).cpu().numpy().astype(np.float32)

def extract_temporal_features(signal, temporal_encoder, device):
    signal = load_signal(signal)
    waveform = torch.tensor(signal, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    temporal_encoder.eval()
    with torch.no_grad():
        features = temporal_encoder(waveform)
        features = features.reshape(features.size(0), -1)
    return features.squeeze(0).cpu().numpy().astype(np.float32)

def extract_mfcc_features(signal, sample_rate=SAMPLE_RATE):
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )
    return np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1)
    ])

def extract_pitch_features(signal, sample_rate=SAMPLE_RATE):
    f0 = librosa.yin(
        signal,
        fmin=60,
        fmax=500,
        sr=sample_rate,
        frame_length=2048,
        hop_length=HOP_LENGTH
    )
    f0 = f0[np.isfinite(f0)]
    if len(f0) == 0:
        return np.zeros(6, dtype=np.float32)
    return np.array([
        np.mean(f0),
        np.std(f0),
        np.min(f0),
        np.max(f0),
        np.median(f0),
        np.ptp(f0)
    ], dtype=np.float32)

def extract_jitter(signal, sample_rate=SAMPLE_RATE):
    f0 = librosa.yin(
        signal,
        fmin=60,
        fmax=500,
        sr=sample_rate,
        frame_length=2048,
        hop_length=HOP_LENGTH
    )
    periods = 1.0 / np.maximum(f0, EPSILON)
    if len(periods) < 2:
        return np.zeros(2, dtype=np.float32)
    differences = np.abs(np.diff(periods))
    jitter_local = np.mean(differences) / (np.mean(periods) + EPSILON)
    return np.array([
        jitter_local,
        np.mean(differences)
    ], dtype=np.float32)

def extract_shimmer(signal, sample_rate=SAMPLE_RATE):
    rms = librosa.feature.rms(
        y=signal,
        frame_length=2048,
        hop_length=HOP_LENGTH
    )[0]
    if len(rms) < 2:
        return np.zeros(2, dtype=np.float32)
    differences = np.abs(np.diff(rms))
    shimmer_local = np.mean(differences) / (np.mean(rms) + EPSILON)
    return np.array([
        shimmer_local,
        np.mean(differences)
    ], dtype=np.float32)

def extract_hnr(signal, sample_rate=SAMPLE_RATE):
    harmonic = librosa.effects.harmonic(signal)
    residual = signal - harmonic
    harmonic_power = np.mean(harmonic ** 2)
    noise_power = np.mean(residual ** 2)
    hnr = 10 * np.log10((harmonic_power + EPSILON) / (noise_power + EPSILON))
    return np.array([hnr], dtype=np.float32)

def extract_energy_features(signal):
    rms = librosa.feature.rms(
        y=signal,
        frame_length=2048,
        hop_length=HOP_LENGTH
    )[0]
    return np.array([
        np.mean(rms),
        np.std(rms),
        np.max(rms),
        np.min(rms),
        np.mean(rms ** 2)
    ], dtype=np.float32)

def extract_spectral_descriptors(signal, sample_rate=SAMPLE_RATE):
    centroid = librosa.feature.spectral_centroid(
        y=signal, sr=sample_rate, n_fft=N_FFT, hop_length=HOP_LENGTH
    )[0]
    bandwidth = librosa.feature.spectral_bandwidth(
        y=signal, sr=sample_rate, n_fft=N_FFT, hop_length=HOP_LENGTH
    )[0]
    rolloff = librosa.feature.spectral_rolloff(
        y=signal, sr=sample_rate, n_fft=N_FFT, hop_length=HOP_LENGTH
    )[0]
    flatness = librosa.feature.spectral_flatness(
        y=signal, n_fft=N_FFT, hop_length=HOP_LENGTH
    )[0]
    zcr = librosa.feature.zero_crossing_rate(
        y=signal, frame_length=2048, hop_length=HOP_LENGTH
    )[0]
    features = []
    for descriptor in [centroid, bandwidth, rolloff, flatness, zcr]:
        features.extend([
            np.mean(descriptor),
            np.std(descriptor)
        ])
    return np.asarray(features, dtype=np.float32)

def extract_acoustic_features(signal, sample_rate=SAMPLE_RATE):
    signal = load_signal(signal)
    features = np.concatenate([
        extract_mfcc_features(signal, sample_rate),
        extract_pitch_features(signal, sample_rate),
        extract_jitter(signal, sample_rate),
        extract_shimmer(signal, sample_rate),
        extract_hnr(signal, sample_rate),
        extract_energy_features(signal),
        extract_spectral_descriptors(signal, sample_rate)
    ])
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def extract_all_features(signal, spectral_encoder, temporal_encoder, device, sample_rate=SAMPLE_RATE):
    signal = load_signal(signal)
    spectral_features = extract_spectral_features(
        signal, spectral_encoder, device, sample_rate
    )
    temporal_features = extract_temporal_features(
        signal, temporal_encoder, device
    )
    acoustic_features = extract_acoustic_features(
        signal, sample_rate
    )
    return {
        "spectral": spectral_features,
        "temporal": temporal_features,
        "acoustic": acoustic_features
    }

def extract_dataset_features(recordings, spectral_encoder, temporal_encoder, device, sample_rate=SAMPLE_RATE):
    spectral_features = []
    temporal_features = []
    acoustic_features = []
    for signal in recordings:
        features = extract_all_features(
            signal, spectral_encoder, temporal_encoder, device, sample_rate
        )
        spectral_features.append(features["spectral"])
        temporal_features.append(features["temporal"])
        acoustic_features.append(features["acoustic"])
    return {
        "spectral": np.asarray(spectral_features, dtype=np.float32),
        "temporal": np.asarray(temporal_features, dtype=np.float32),
        "acoustic": np.asarray(acoustic_features, dtype=np.float32)
    }
