"""
OSAI — USB Serial Bridge for ESP32-S3 Stereo Analog MEMS + Directional Haptics.

Reads framed 16 kHz stereo int16 PCM packets from the ESP32-S3 over USB Serial
([0xAA, 0x55, len_lo, len_hi, payload...]), streams them to the FastAPI backend
(`ws://127.0.0.1:8000/ws/audio?sample_rate=16000&channels=2`), and sends any
returned haptic commands (`H:<left_pwm>,<right_pwm>,<duration_ms>\n`) right back
to the ESP32-S3.

Usage:
  # 1) Test vibration motor wiring first (buzzes Left -> Right -> Both):
  .venv-train/bin/python hardware/serial_bridge.py --test-haptics

  # 2) Run live stereo audio + GCC-PHAT DoA + haptic feedback:
  .venv-train/bin/python hardware/serial_bridge.py --mic-spacing-cm 18
"""

import argparse
import asyncio
import glob
import json
import struct
import sys
import time
from typing import Optional

import serial
import websockets

SYNC_BYTES = b"\xAA\x55"
MAX_PAYLOAD_BYTES = 4096


def auto_detect_serial_port() -> Optional[str]:
    candidates = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    return candidates[0] if candidates else None


def test_haptics(port: str, baud: int):
    print(f"Opening {port} @ {baud} baud for haptic motor test...")
    with serial.Serial(port, baud, timeout=1) as ser:
        time.sleep(0.5)
        for label, cmd in [
            ("LEFT motor", "H:220,0,450\n"),
            ("RIGHT motor", "H:0,220,450\n"),
            ("BOTH motors (Center)", "H:220,220,450\n"),
        ]:
            print(f"  Triggering {label}: {cmd.strip()}")
            ser.write(cmd.encode("ascii"))
            ser.flush()
            time.sleep(0.9)
    print("Haptic test complete!")


def read_next_packet(ser: serial.Serial, rx_buf: bytearray) -> Optional[bytes]:
    """Synchronizes on 0xAA 0x55 header and returns one stereo PCM payload."""
    waiting = ser.in_waiting
    chunk = ser.read(max(waiting, 64))
    if chunk:
        rx_buf.extend(chunk)

    while True:
        idx = rx_buf.find(SYNC_BYTES)
        if idx == -1:
            if len(rx_buf) > 1:
                del rx_buf[:-1]
            return None
        if idx > 0:
            del rx_buf[:idx]
        if len(rx_buf) < 4:
            return None

        payload_len = struct.unpack_from("<H", rx_buf, 2)[0]
        if payload_len == 0 or payload_len > MAX_PAYLOAD_BYTES or (payload_len % 4) != 0:
            # Corrupt length -> skip sync byte and resync
            del rx_buf[:2]
            continue

        total_len = 4 + payload_len
        if len(rx_buf) < total_len:
            return None

        payload = bytes(rx_buf[4:total_len])
        del rx_buf[:total_len]
        return payload


async def run_bridge(
    port: str,
    baud: int,
    ws_url: str,
    debug: bool = False,
):
    print(f"Opening USB serial {port} @ {baud} baud...")
    ser = serial.Serial(port, baud, timeout=0.02)
    rx_buf = bytearray()

    full_url = f"{ws_url}&debug=true" if debug else ws_url
    print(f"Connecting to OSAI backend: {full_url}")

    try:
        async with websockets.connect(full_url, max_size=None) as ws:
            print("Connected! Streaming stereo audio -> YAMNet + GCC-PHAT -> Haptics (Ctrl+C to stop)")

            async def reader_loop():
                while True:
                    payload = await asyncio.to_thread(read_next_packet, ser, rx_buf)
                    if payload:
                        await ws.send(payload)
                    else:
                        await asyncio.sleep(0.002)

            async def response_loop():
                async for raw_msg in ws:
                    try:
                        msg = json.loads(raw_msg)
                    except Exception:
                        continue
                    if msg.get("type") != "CLASSIFICATION":
                        continue

                    cls = msg.get("sound_class", "unknown")
                    prob = msg.get("horn_probability", 0.0)
                    direction = msg.get("direction", "unknown")
                    angle = msg.get("angle_deg")
                    prox = msg.get("proximity", "—")
                    db_fs = msg.get("db_fs")
                    haptic = msg.get("haptic")

                    ang_str = f"{angle:+5.1f}°" if angle is not None else "  n/a "
                    db_str = f"{db_fs:5.1f} dBFS" if db_fs is not None else "   n/a"
                    tag = "HORN!" if cls == "horn" else "clear"
                    print(
                        f"[{tag:5s}] prob={prob:.3f} | dir={direction:11s} ({ang_str}) | "
                        f"prox={str(prox):6s} ({db_str})"
                    )

                    if haptic:
                        cmd = f"H:{haptic['left_pwm']},{haptic['right_pwm']},{haptic['duration_ms']}\n"
                        ser.write(cmd.encode("ascii"))
                        ser.flush()

            await asyncio.gather(reader_loop(), response_loop())
    finally:
        ser.close()


def main():
    parser = argparse.ArgumentParser(description="OSAI ESP32-S3 USB Serial Bridge")
    parser.add_argument("--port", default=None, help="Serial port (default: auto-detect /dev/ttyACM0 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=921600, help="Serial baud rate (default: 921600)")
    parser.add_argument("--host", default="127.0.0.1", help="FastAPI backend host")
    parser.add_argument("--backend-port", type=int, default=8000, help="FastAPI backend port")
    parser.add_argument("--mic-spacing-cm", type=float, default=18.0, help="Distance between Left and Right mics in cm")
    parser.add_argument("--debug", action="store_true", help="Enable backend debug WAV saving")
    parser.add_argument("--test-haptics", action="store_true", help="Run quick Left/Right/Both vibration motor test and exit")
    args = parser.parse_args()

    port = args.port or auto_detect_serial_port()
    if not port:
        print("Error: No /dev/ttyACM* or /dev/ttyUSB* device found. Plug in your ESP32-S3 or pass --port.", file=sys.stderr)
        sys.exit(1)

    if args.test_haptics:
        test_haptics(port, args.baud)
        return

    ws_url = (
        f"ws://{args.host}:{args.backend_port}/ws/audio"
        f"?sample_rate=16000&channels=2&mic_spacing_cm={args.mic_spacing_cm}"
    )
    try:
        asyncio.run(run_bridge(port, args.baud, ws_url, debug=args.debug))
    except KeyboardInterrupt:
        print("\nStopped USB bridge.")


if __name__ == "__main__":
    main()
