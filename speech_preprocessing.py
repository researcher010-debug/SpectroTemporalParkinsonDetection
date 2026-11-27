
import os
import numpy as np
import soundfile as sf
import webrtcvad
from pathlib import Path
from scipy.signal import resample_poly, lfilter
from math import gcd

SOURCE_DIR = Path("Data/Source")
OUTPUT_DIR = Path("Data/Processed")
SAMPLE_RATE = 16000
PREEMPHASIS_COEFFICIENT = 0.97
VAD_MODE = 2
FRAME_DURATION = 30
SUPPORTED_FORMATS = {".wav", ".flac", ".ogg", ".mp3"}

def load_audio(file_path):
    signal, sample_rate = sf.read(file_path, dtype="float32")
    if signal.ndim == 2:
        signal = np.mean(signal, axis=1)
    signal = np.nan_to_num(signal)
    return signal, sample_rate

def resample_audio(signal, original_rate, target_rate=SAMPLE_RATE):
    if original_rate != target_rate:
        factor = gcd(original_rate, target_rate)
        signal = resample_poly(signal, target_rate // factor, original_rate // factor)
    return signal.astype(np.float32)

def normalize_amplitude(signal):
    peak = np.max(np.abs(signal))
    if peak > 1e-8:
        signal = signal / peak
    return signal.astype(np.float32)

def remove_silence_vad(signal, sample_rate=SAMPLE_RATE):
    vad = webrtcvad.Vad(VAD_MODE)
    frame_size = int(sample_rate * FRAME_DURATION / 1000)
    pcm_signal = np.clip(signal * 32767, -32768, 32767).astype(np.int16)
    speech_frames = []
    for start in range(0, len(pcm_signal) - frame_size + 1, frame_size):
        frame = pcm_signal[start:start + frame_size]
        if vad.is_speech(frame.tobytes(), sample_rate):
            speech_frames.append(frame)
    if not speech_frames:
        return signal.astype(np.float32)
    cleaned_signal = np.concatenate(speech_frames).astype(np.float32) / 32768.0
    return cleaned_signal

def apply_preemphasis(signal, coefficient=PREEMPHASIS_COEFFICIENT):
    return lfilter([1.0, -coefficient], [1.0], signal).astype(np.float32)

def preprocess_audio(file_path):
    signal, original_rate = load_audio(file_path)
    if len(signal) == 0:
        raise ValueError("Empty audio recording")
    signal = resample_audio(signal, original_rate)
    signal = remove_silence_vad(signal)
    signal = normalize_amplitude(signal)
    signal = apply_preemphasis(signal)
    signal = normalize_amplitude(signal)
    return signal

def process_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    processed_count = 0
    failed_files = []
    for file_path in SOURCE_DIR.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_FORMATS:
            continue
        relative_path = file_path.relative_to(SOURCE_DIR)
        output_path = OUTPUT_DIR / relative_path.with_suffix(".wav")
        try:
            signal = preprocess_audio(file_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, signal, SAMPLE_RATE, subtype="PCM_16")
            processed_count += 1
        except Exception as error:
            failed_files.append((str(file_path), str(error)))
    print(f"Successfully processed: {processed_count}")
    print(f"Failed recordings: {len(failed_files)}")
    for file_path, error in failed_files:
        print(f"{file_path}: {error}")

if __name__ == "__main__":
    process_dataset()
