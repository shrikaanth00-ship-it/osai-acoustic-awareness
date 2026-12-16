from abc import ABC, abstractmethod
import math
from typing import Dict, Optional, Tuple
import numpy as np

from backend.app.schemas.event import Direction

SPEED_OF_SOUND_M_S = 343.0


class BaseLocalization(ABC):
    """Abstract interface for acoustic direction of arrival (DoA) estimation."""

    @property
    @abstractmethod
    def method_name(self) -> str:
        """Name of the localization algorithm (e.g. GCC-PHAT, MUSIC, SRP-PHAT)."""
        pass

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Indicates whether valid multichannel synchronized stream is connected."""
        pass

    @abstractmethod
    def estimate_direction(
        self, multichannel_audio_chunk: bytes, num_channels: int
    ) -> Tuple[Direction, Optional[float]]:
        """
        Estimates the acoustic angle/sector of arrival.
        Returns:
            Tuple[Direction, Optional[float]]: (direction_sector, direction_confidence)
        """
        pass


class PlaceholderLocalization(BaseLocalization):
    """
    Explicit placeholder localization adapter.
    Reports direction as 'unknown' with None confidence unless synchronized
    multichannel hardware is connected.
    """

    @property
    def method_name(self) -> str:
        return "None (Multichannel Array Pending Hardware Confirmation)"

    @property
    def is_available(self) -> bool:
        return False

    def estimate_direction(
        self, multichannel_audio_chunk: bytes, num_channels: int
    ) -> Tuple[Direction, Optional[float]]:
        return "unknown", None


class StereoGCCPHATLocalization(BaseLocalization):
    """
    2-Microphone Left-Center-Right Direction of Arrival (DoA) estimator using
    band-limited GCC-PHAT (300-4000 Hz) with parabolic sub-sample interpolation.

    Physics note:
      A 2-microphone linear array resolves the 180-degree front/lateral hemisphere
      (left, front_left, front, front_right, right) and cannot distinguish front
      from rear. Channel 0 is Left, Channel 1 is Right.
    """

    def __init__(
        self,
        mic_spacing_m: float = 0.18,
        sample_rate: int = 16000,
        min_freq_hz: float = 300.0,
        max_freq_hz: float = 4000.0,
        min_confidence: float = 0.25,
    ):
        self.mic_spacing_m = float(mic_spacing_m)
        self.sample_rate = int(sample_rate)
        self.min_freq_hz = float(min_freq_hz)
        self.max_freq_hz = float(max_freq_hz)
        self.min_confidence = float(min_confidence)

    @property
    def method_name(self) -> str:
        return f"Stereo GCC-PHAT (2-mic linear, d={self.mic_spacing_m * 100:.1f} cm)"

    @property
    def is_available(self) -> bool:
        return True

    def estimate_angle_and_direction(
        self, left: np.ndarray, right: np.ndarray
    ) -> Tuple[Direction, Optional[float], Optional[float]]:
        """
        Returns (direction_sector, confidence [0..1], angle_deg [-90..+90]).
        Negative angle = Left, 0 = Front/Center, Positive angle = Right.
        """
        n = min(len(left), len(right))
        if n < 256:
            return "unknown", None, None

        x1 = np.asarray(left[:n], dtype=np.float32) - float(np.mean(left[:n]))
        x2 = np.asarray(right[:n], dtype=np.float32) - float(np.mean(right[:n]))

        # Check signal energy
        if float(np.max(np.abs(x1))) < 1e-4 or float(np.max(np.abs(x2))) < 1e-4:
            return "unknown", None, None

        # Next power-of-2 FFT length for linear cross-correlation
        n_fft = 1 << (2 * n - 1).bit_length()
        X1 = np.fft.rfft(x1, n=n_fft)
        X2 = np.fft.rfft(x2, n=n_fft)

        # Cross-power spectrum with PHAT weighting, band-limited to horn frequencies
        R = X1 * np.conj(X2)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate)
        band_mask = (freqs >= self.min_freq_hz) & (freqs <= self.max_freq_hz)
        mag = np.abs(R)
        R_phat = np.zeros_like(R)
        valid = band_mask & (mag > 1e-10)
        R_phat[valid] = R[valid] / mag[valid]

        cc = np.fft.irfft(R_phat, n=n_fft)

        # Maximum physically possible lag in samples: d / c * sr
        max_tau_sec = self.mic_spacing_m / SPEED_OF_SOUND_M_S
        max_shift = max(1, int(math.ceil(max_tau_sec * self.sample_rate)) + 1)

        # Shift zero-lag to center of [-max_shift .. +max_shift]
        cc_window = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
        peak_idx = int(np.argmax(cc_window))
        peak_val = float(cc_window[peak_idx])

        # Parabolic sub-sample refinement around peak
        delta = 0.0
        if 0 < peak_idx < len(cc_window) - 1:
            y0, y1, y2 = (
                float(cc_window[peak_idx - 1]),
                float(cc_window[peak_idx]),
                float(cc_window[peak_idx + 1]),
            )
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                delta = max(-0.5, min(0.5, delta))

        # Positive shift => x1 (left) is delayed relative to x2 (right) => sound came from RIGHT (+)
        # Negative shift => x1 (left) leads x2 (right) => sound came from LEFT (-)
        lag_samples = (peak_idx - max_shift) + delta
        tau_sec = lag_samples / self.sample_rate

        # Confidence from peak-to-sidelobe SNR
        sidelobes = np.abs(np.delete(cc_window, peak_idx))
        noise_floor = float(np.median(sidelobes)) + 1e-9
        psr = max(0.0, peak_val / noise_floor)
        # Map PSR ~ [1.5 .. 8.0] smoothly into [0.0 .. 1.0]
        confidence = max(0.0, min(1.0, (psr - 1.5) / 6.5))

        if confidence < self.min_confidence:
            return "unknown", None, None

        sin_theta = max(-1.0, min(1.0, (tau_sec * SPEED_OF_SOUND_M_S) / self.mic_spacing_m))
        angle_deg = math.degrees(math.asin(sin_theta))

        if angle_deg < -50.0:
            direction: Direction = "left"
        elif angle_deg < -15.0:
            direction = "front_left"
        elif angle_deg <= 15.0:
            direction = "front"
        elif angle_deg <= 50.0:
            direction = "front_right"
        else:
            direction = "right"

        return direction, round(confidence, 3), round(angle_deg, 1)

    def estimate_direction(
        self, multichannel_audio_chunk: bytes, num_channels: int = 2
    ) -> Tuple[Direction, Optional[float]]:
        if num_channels != 2 or not multichannel_audio_chunk:
            return "unknown", None
        usable = (len(multichannel_audio_chunk) // 4) * 4
        if usable < 1024:
            return "unknown", None
        interleaved = np.frombuffer(multichannel_audio_chunk[:usable], dtype="<i2").astype(np.float32) / 32768.0
        left = interleaved[0::2]
        right = interleaved[1::2]
        direction, confidence, _ = self.estimate_angle_and_direction(left, right)
        return direction, confidence


def estimate_proximity(
    raw_rms: float,
    near_rms: float = 0.08,
    medium_rms: float = 0.02,
) -> Tuple[str, float]:
    """
    Estimates approximate proximity tier ('near', 'medium', 'far') from raw
    pre-normalization RMS level. Explicitly SPL-based (not exact meters).
    """
    db_fs = 20.0 * math.log10(max(raw_rms, 1e-6))
    if raw_rms >= near_rms:
        return "near", round(db_fs, 1)
    if raw_rms >= medium_rms:
        return "medium", round(db_fs, 1)
    return "far", round(db_fs, 1)


def compute_haptic_command(direction: Direction, proximity: str = "medium") -> Dict[str, int]:
    """
    Maps a detected horn direction + proximity band to Left/Right PWM vibration
    motor intensities (0-255) and pulse duration (ms) for the ESP32-S3.
    """
    scale = 1.0 if proximity == "near" else (0.75 if proximity == "medium" else 0.55)
    dur_ms = 500 if proximity == "near" else (380 if proximity == "medium" else 260)

    if direction == "left":
        l_pwm, r_pwm = int(255 * scale), 0
    elif direction == "front_left":
        l_pwm, r_pwm = int(255 * scale), int(90 * scale)
    elif direction == "right":
        l_pwm, r_pwm = 0, int(255 * scale)
    elif direction == "front_right":
        l_pwm, r_pwm = int(90 * scale), int(255 * scale)
    else:
        # 'front' or 'unknown' -> balanced pulse on both motors
        l_pwm, r_pwm = int(220 * scale), int(220 * scale)

    return {"left_pwm": l_pwm, "right_pwm": r_pwm, "duration_ms": dur_ms}
