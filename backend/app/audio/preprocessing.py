"""
Shared audio preprocessing used identically in both training (notebooks/train_local.py)
and live inference (backend/app/audio/classifier.py).
"""

from pathlib import Path
import numpy as np
import soundfile as sf

TARGET_SAMPLE_RATE = 16000
EXPECTED_DURATION_SEC = 1.0
EXPECTED_SAMPLES = int(TARGET_SAMPLE_RATE * EXPECTED_DURATION_SEC)

# Cap maximum peak-normalization gain so ultra-quiet room/mic floor (-48 dBFS, peak ~0.004)
# is not amplified 200x into full-scale static, while real horns (peak >= 0.04) still
# normalize cleanly into [-0.95, 0.95].
MAX_NORM_GAIN = 10.0
TARGET_PEAK = 0.95


def preprocess_waveform(
    waveform: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
) -> np.ndarray:
    """
    Converts a waveform to mono 16 kHz float32, applies gain-capped peak
    normalization, and pads/trims to exactly EXPECTED_SAMPLES (1.0 s).
    """
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = np.mean(waveform, axis=1)

    if sample_rate != TARGET_SAMPLE_RATE:
        import librosa

        waveform = librosa.resample(
            waveform, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE
        )

    peak = float(np.max(np.abs(waveform))) if waveform.size > 0 else 0.0
    if peak > 0.0:
        gain = min(TARGET_PEAK / peak, MAX_NORM_GAIN)
        waveform = waveform * gain

    if len(waveform) < EXPECTED_SAMPLES:
        waveform = np.pad(
            waveform, (0, EXPECTED_SAMPLES - len(waveform)), mode="constant"
        )
    elif len(waveform) > EXPECTED_SAMPLES:
        waveform = waveform[:EXPECTED_SAMPLES]

    return waveform.astype(np.float32)


def load_and_preprocess_audio(
    file_path: str | Path, target_sr: int = TARGET_SAMPLE_RATE
) -> np.ndarray:
    """Loads an audio file from disk and applies preprocess_waveform()."""
    waveform, sr = sf.read(str(file_path), dtype="float32")
    return preprocess_waveform(waveform, sample_rate=int(sr))
