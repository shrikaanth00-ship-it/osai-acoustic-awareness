import math
import numpy as np
import pytest

from backend.app.audio.localization import (
    SPEED_OF_SOUND_M_S,
    StereoGCCPHATLocalization,
    compute_haptic_command,
    estimate_proximity,
)


def _make_delayed_stereo(angle_deg: float, mic_spacing_m: float = 0.18, sr: int = 16000):
    """Generates a broadband horn-band signal with exact physical TDoA for `angle_deg`."""
    rng = np.random.default_rng(123)
    n = sr  # 1.0 s
    t = np.arange(n, dtype=np.float32) / sr
    # Rich harmonic horn-like tone + broadband component in 400-3500 Hz
    sig = (
        0.4 * np.sin(2 * np.pi * 520 * t)
        + 0.3 * np.sin(2 * np.pi * 1040 * t)
        + 0.2 * np.sin(2 * np.pi * 1560 * t)
        + 0.25 * rng.standard_normal(n).astype(np.float32)
    )
    tau_sec = (mic_spacing_m * math.sin(math.radians(angle_deg))) / SPEED_OF_SOUND_M_S
    delay_samples = tau_sec * sr

    # Positive angle_deg => sound from RIGHT => left channel delayed relative to right channel
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    S = np.fft.rfft(sig)
    left = np.fft.irfft(S * np.exp(-2j * np.pi * freqs * delay_samples / sr), n=n).astype(np.float32)
    right = sig.astype(np.float32)
    return left, right


@pytest.mark.parametrize(
    "angle_deg,expected_sector",
    [
        (-75.0, "left"),
        (-30.0, "front_left"),
        (0.0, "front"),
        (30.0, "front_right"),
        (75.0, "right"),
    ],
)
def test_stereo_gcc_phat_sectors(angle_deg, expected_sector):
    loc = StereoGCCPHATLocalization(mic_spacing_m=0.18, sample_rate=16000)
    left, right = _make_delayed_stereo(angle_deg, mic_spacing_m=0.18, sr=16000)
    direction, conf, est_angle = loc.estimate_angle_and_direction(left, right)
    assert direction == expected_sector
    assert conf is not None and conf > 0.5
    assert est_angle is not None and abs(est_angle - angle_deg) < 6.0


def test_proximity_and_haptics():
    assert estimate_proximity(0.12)[0] == "near"
    assert estimate_proximity(0.04)[0] == "medium"
    assert estimate_proximity(0.005)[0] == "far"

    h_left = compute_haptic_command("left", "near")
    assert h_left["left_pwm"] == 255 and h_left["right_pwm"] == 0

    h_right = compute_haptic_command("right", "medium")
    assert h_right["left_pwm"] == 0 and h_right["right_pwm"] > 0

    h_front = compute_haptic_command("front", "near")
    assert h_front["left_pwm"] == h_front["right_pwm"] and h_front["left_pwm"] > 0
