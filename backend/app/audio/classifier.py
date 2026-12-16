import io
import json
import logging
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

from backend.app.schemas.event import SoundClass
from backend.app.audio.preprocessing import (
    EXPECTED_SAMPLES,
    TARGET_SAMPLE_RATE,
    preprocess_waveform,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SAVED_MODEL_DIR = PROJECT_ROOT / "models" / "osai_horn_yamnet_savedmodel"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
DEFAULT_DEBUG_DIR = PROJECT_ROOT / "data" / "debug_chunks"


def is_audio_debug_enabled() -> bool:
    return os.getenv("OSAI_AUDIO_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


class BaseClassifier(ABC):
    """Abstract interface for audio sound classification."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name or architecture identifier of the classifier."""
        pass

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Indicates whether a trained weight model is loaded and ready."""
        pass

    @abstractmethod
    def classify(self, audio_chunk: bytes) -> Tuple[SoundClass, float]:
        """
        Classifies an audio chunk (WAV bytes or 16 kHz mono int16 PCM bytes).
        Returns:
            Tuple[SoundClass, float]: (predicted_sound_class, confidence_score [0.0 - 1.0])
        """
        pass


class PlaceholderClassifier(BaseClassifier):
    """
    Explicit placeholder classifier used before trained weights are provided.
    Returns ('unknown', 0.0) safely without fabricating inference.
    """

    @property
    def name(self) -> str:
        return "UnconfiguredPlaceholderClassifier (No trained weights loaded)"

    @property
    def is_available(self) -> bool:
        return False

    def classify(self, audio_chunk: bytes) -> Tuple[SoundClass, float]:
        return "unknown", 0.0


class YAMNetHornClassifier(BaseClassifier):
    """
    Production TensorFlow SavedModel classifier combining frozen YAMNet (AudioSet)
    with the OSAI HornBase neural classification head.
    """

    def __init__(
        self,
        model_dir: Path = DEFAULT_SAVED_MODEL_DIR,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        threshold: Optional[float] = None,
    ):
        import tensorflow as tf

        self._tf = tf
        self.model_dir = Path(model_dir)
        self.metadata: Dict = {}
        if Path(metadata_path).exists():
            self.metadata = json.loads(Path(metadata_path).read_text())

        self.threshold: float = (
            float(threshold)
            if threshold is not None
            else float(self.metadata.get("decision_threshold", 0.5))
        )
        self.default_threshold: float = self.threshold
        self._model = tf.saved_model.load(str(self.model_dir))
        self._infer = self._model.signatures.get("serving_default")
        self._model_name = self.metadata.get("model_name", "OSAI-YAMNet-Horn-Classifier")
        self._version = self.metadata.get("version", "1.0.0")
        logger.info(
            "Loaded %s v%s from %s (threshold=%.4f)",
            self._model_name,
            self._version,
            self.model_dir,
            self.threshold,
        )

    @property
    def name(self) -> str:
        return f"{self._model_name} v{self._version}"

    @property
    def is_available(self) -> bool:
        return self._model is not None

    def set_threshold(self, value: float) -> float:
        """Update runtime detection threshold in memory (does not modify model files on disk)."""
        self.threshold = max(0.01, min(0.99, float(value)))
        return self.threshold

    def _preprocess_waveform(self, waveform, sample_rate: int = TARGET_SAMPLE_RATE):
        return preprocess_waveform(waveform, sample_rate=sample_rate)

    def _decode_raw_waveform(self, audio_chunk: bytes, sample_rate: int = TARGET_SAMPLE_RATE):
        """
        Decodes incoming WAV/FLAC/OGG or raw 16-bit little-endian PCM bytes into
        a mono float32 waveform BEFORE normalization or trimming.
        Returns (raw_waveform, decoded_sample_rate).
        """
        import numpy as np

        if not audio_chunk:
            return np.zeros(EXPECTED_SAMPLES, dtype=np.float32), sample_rate

        # Detect WAV/FLAC/OGG container via magic bytes or fallback to raw int16 PCM
        if audio_chunk[:4] in (b"RIFF", b"fLaC", b"OggS"):
            import soundfile as sf

            waveform, sr = sf.read(io.BytesIO(audio_chunk), dtype="float32")
            waveform = np.asarray(waveform, dtype=np.float32)
            if waveform.ndim > 1:
                waveform = np.mean(waveform, axis=1)
            return waveform, int(sr)

        # Raw 16-bit signed little-endian PCM (standard ESP32 I2S / mic stream format)
        usable_len = (len(audio_chunk) // 2) * 2
        pcm = np.frombuffer(audio_chunk[:usable_len], dtype="<i2").astype(np.float32) / 32768.0
        return pcm, int(sample_rate)

    def _decode_audio_bytes(self, audio_chunk: bytes, sample_rate: int = TARGET_SAMPLE_RATE):
        raw_waveform, sr = self._decode_raw_waveform(audio_chunk, sample_rate=sample_rate)
        return self._preprocess_waveform(raw_waveform, sample_rate=sr)

    def _log_and_save_debug(
        self,
        raw_waveform,
        raw_sr: int,
        horn_prob: float,
        debug_label: Optional[str] = None,
    ) -> Dict[str, object]:
        import numpy as np
        import soundfile as sf

        sample_count = int(raw_waveform.shape[0])
        rms = float(np.sqrt(np.mean(np.square(raw_waveform)))) if sample_count > 0 else 0.0
        peak = float(np.max(np.abs(raw_waveform))) if sample_count > 0 else 0.0

        debug_dir = Path(os.getenv("OSAI_AUDIO_DEBUG_DIR", str(DEFAULT_DEBUG_DIR)))
        debug_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:-3]
        prefix = f"{debug_label}_" if debug_label else ""
        wav_path = debug_dir / f"{prefix}chunk_{ts}_p{horn_prob:.4f}.wav"
        sf.write(str(wav_path), raw_waveform, raw_sr, subtype="PCM_16")

        msg = (
            f"[AUDIO_DEBUG] samples={sample_count} sr={raw_sr} "
            f"rms={rms:.5f} peak={peak:.5f} horn_prob={horn_prob:.4f} "
            f"wav={wav_path}"
        )
        logger.info(msg)
        print(msg, flush=True)
        return {
            "samples": sample_count,
            "sample_rate": raw_sr,
            "rms": round(rms, 6),
            "peak": round(peak, 6),
            "saved_wav": str(wav_path),
        }

    def predict_horn_probability(
        self, audio_chunk: bytes, sample_rate: int = TARGET_SAMPLE_RATE
    ) -> float:
        waveform = self._decode_audio_bytes(audio_chunk, sample_rate=sample_rate)
        tensor = self._tf.constant(waveform, dtype=self._tf.float32)
        if self._infer is not None:
            out = self._infer(audio_waveform=tensor)
        else:
            out = self._model(tensor)
        return float(out["horn_probability"].numpy())

    def classify_with_details(
        self,
        audio_chunk: bytes,
        sample_rate: int = TARGET_SAMPLE_RATE,
        debug: Optional[bool] = None,
        debug_label: Optional[str] = None,
    ) -> Dict[str, object]:
        raw_waveform, raw_sr = self._decode_raw_waveform(audio_chunk, sample_rate=sample_rate)
        waveform = self._preprocess_waveform(raw_waveform, sample_rate=raw_sr)
        tensor = self._tf.constant(waveform, dtype=self._tf.float32)
        if self._infer is not None:
            out = self._infer(audio_waveform=tensor)
        else:
            out = self._model(tensor)
        horn_prob = float(out["horn_probability"].numpy())

        debug_info = None
        should_debug = is_audio_debug_enabled() if debug is None else bool(debug)
        if should_debug:
            debug_info = self._log_and_save_debug(
                raw_waveform=raw_waveform,
                raw_sr=raw_sr,
                horn_prob=horn_prob,
                debug_label=debug_label,
            )

        if horn_prob >= self.threshold:
            sound_class: SoundClass = "horn"
            confidence = horn_prob
        else:
            sound_class = "other"
            confidence = 1.0 - horn_prob
        result: Dict[str, object] = {
            "sound_class": sound_class,
            "confidence": round(float(confidence), 4),
            "horn_probability": round(float(horn_prob), 4),
            "threshold": round(float(self.threshold), 4),
        }
        if debug_info is not None:
            result["debug"] = debug_info
        return result

    def classify(self, audio_chunk: bytes) -> Tuple[SoundClass, float]:
        details = self.classify_with_details(audio_chunk)
        return details["sound_class"], float(details["confidence"])  # type: ignore[return-value]


def load_default_classifier() -> BaseClassifier:
    """
    Loads the trained YAMNetHornClassifier when SavedModel weights and TensorFlow
    are available; otherwise falls back safely to PlaceholderClassifier.
    """
    if not DEFAULT_SAVED_MODEL_DIR.exists():
        return PlaceholderClassifier()
    try:
        return YAMNetHornClassifier(
            model_dir=DEFAULT_SAVED_MODEL_DIR,
            metadata_path=DEFAULT_METADATA_PATH,
        )
    except Exception as exc:
        logger.warning(
            "Could not load YAMNetHornClassifier (%s); falling back to PlaceholderClassifier.",
            exc,
        )
        return PlaceholderClassifier()
