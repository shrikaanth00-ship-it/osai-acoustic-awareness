"""
Quick interactive recorder for Phase 2 live-mic sessions (16 kHz mono 16-bit WAV).
Uses PipeWire (`pw-record`) or ALSA (`arecord`) so you can record clean 20-second
labeled sessions (fan, voices, typing, radio/music, rain, and live horns) in ~2 minutes.
"""

import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIVE_ROOT = PROJECT_ROOT / "data" / "live_recordings"

SESSIONS = [
    ("negatives/session_fan_01.wav", 20, "NEGATIVE: Room idle + fan noise (stay quiet)"),
    ("negatives/session_voices_01.wav", 20, "NEGATIVE: Talk normally / play speech"),
    ("negatives/session_typing_01.wav", 20, "NEGATIVE: Keyboard typing + mouse clicks + desk taps"),
    ("negatives/session_radio_rain_01.wav", 20, "NEGATIVE: Play radio / music / rain / engine rev on phone"),
    ("test_horns/session_horns_01.wav", 20, "POSITIVE (TEST ONLY): Play car horns from phone (keep horns playing!)"),
]


def record_wav(out_path: Path, seconds: int):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("pw-record"):
        cmd = [
            "pw-record",
            "--rate", "16000",
            "--channels", "1",
            "--format", "s16",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd)
        try:
            for remaining in range(seconds, 0, -1):
                print(f"\r  Recording... {remaining:2d}s remaining ", end="", flush=True)
                time.sleep(1)
        finally:
            proc.terminate()
            proc.wait(timeout=5)
        print("\r  Saved!                      ")
    elif shutil.which("arecord"):
        cmd = [
            "arecord",
            "-f", "S16_LE",
            "-r", "16000",
            "-c", "1",
            "-d", str(seconds),
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
    else:
        raise RuntimeError("Neither pw-record nor arecord found.")


def main():
    print("=== OSAI Phase 2 Live-Mic Session Recorder ===")
    print(f"Saving to: {LIVE_ROOT}\n")
    for rel_path, secs, desc in SESSIONS:
        out_path = LIVE_ROOT / rel_path
        print(f"\n[{desc}] ({secs}s) -> {rel_path}")
        ans = input("  Press ENTER to record (or type 's' to skip): ").strip().lower()
        if ans == "s":
            print("  Skipped.")
            continue
        record_wav(out_path, secs)
    print("\nAll done! Now run: .venv-train/bin/python notebooks/train_local.py")


if __name__ == "__main__":
    main()
