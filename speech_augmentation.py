
import numpy as np
import librosa
import random

SAMPLE_RATE = 16000
TIME_STRETCH_RANGE = (0.85, 1.15)
PITCH_SHIFT_RANGE = (-2.0, 2.0)
TIME_SHIFT_RANGE = (0.05, 0.15)
GAIN_RANGE_DB = (-6.0, 6.0)

def reset_random(seed=42):
    random.seed(seed)
    np.random.seed(seed)

def fix_length(signal, target_length):
    if len(signal) > target_length:
        signal = signal[:target_length]
    elif len(signal) < target_length:
        signal = np.pad(signal, (0, target_length - len(signal)))
    return signal.astype(np.float32)

def time_stretch(signal, rate=None):
    if rate is None:
        rate = random.uniform(*TIME_STRETCH_RANGE)
    stretched = librosa.effects.time_stretch(signal, rate=rate)
    return fix_length(stretched, len(signal))

def pitch_shift(signal, sample_rate=SAMPLE_RATE, steps=None):
    if steps is None:
        steps = random.uniform(*PITCH_SHIFT_RANGE)
    shifted = librosa.effects.pitch_shift(signal, sr=sample_rate, n_steps=steps)
    return fix_length(shifted, len(signal))

def time_shift(signal, shift_fraction=None):
    if shift_fraction is None:
        shift_fraction = random.uniform(*TIME_SHIFT_RANGE)
        shift_fraction *= random.choice([-1, 1])
    shift_samples = int(len(signal) * shift_fraction)
    shifted = np.zeros_like(signal)
    if shift_samples > 0:
        shifted[shift_samples:] = signal[:-shift_samples]
    elif shift_samples < 0:
        shifted[:shift_samples] = signal[-shift_samples:]
    else:
        shifted = signal.copy()
    return shifted.astype(np.float32)

def gain_scaling(signal, gain_db=None):
    if gain_db is None:
        gain_db = random.uniform(*GAIN_RANGE_DB)
    gain = 10 ** (gain_db / 20.0)
    augmented = signal * gain
    return np.clip(augmented, -1.0, 1.0).astype(np.float32)

def augment_audio(signal, sample_rate=SAMPLE_RATE):
    augmentation = random.choice([
        "time_stretch",
        "pitch_shift",
        "time_shift",
        "gain_scaling"
    ])
    if augmentation == "time_stretch":
        augmented = time_stretch(signal)
    elif augmentation == "pitch_shift":
        augmented = pitch_shift(signal, sample_rate)
    elif augmentation == "time_shift":
        augmented = time_shift(signal)
    else:
        augmented = gain_scaling(signal)
    return augmented

def augment_training_recordings(recordings, labels, augmentations_per_recording=1, seed=42):
    if len(recordings) != len(labels):
        raise ValueError("Recordings and labels must have equal lengths")
    if augmentations_per_recording < 0:
        raise ValueError("Augmentation count cannot be negative")
    reset_random(seed)
    augmented_recordings = [np.asarray(signal, dtype=np.float32) for signal in recordings]
    augmented_labels = list(labels)
    for signal, label in zip(recordings, labels):
        for _ in range(augmentations_per_recording):
            augmented_signal = augment_audio(np.asarray(signal, dtype=np.float32))
            augmented_recordings.append(augmented_signal)
            augmented_labels.append(label)
    return augmented_recordings, np.asarray(augmented_labels)

def generate_augmented_samples(signal, count=4, sample_rate=SAMPLE_RATE):
    augmented_samples = []
    for _ in range(count):
        augmented_samples.append(augment_audio(signal, sample_rate))
    return augmented_samples
