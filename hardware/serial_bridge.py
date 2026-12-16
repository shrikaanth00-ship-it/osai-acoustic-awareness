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

  # 3) Hybrid mode: laptop mic / HUD detects horns -> buzzes ESP32-S3 motor over USB:
  .venv-train/bin/python hardware/serial_bridge.py --haptics-only
"""

import argparse
import asyncio
import glob
import json
import struct
import sys
import time
import urllib.request
from collections import deque
from typing import Optional

import numpy as np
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


def _post_direction_sync(url: str, direction: str, confidence: float) -> None:
    body = json.dumps({"direction": direction, "confidence": confidence}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=0.5):
            pass
    except Exception:
        pass


async def run_haptics_listener(
    port: str,
    baud: int,
    events_ws_url: str,
    direction_api_url: str,
    hardware_ws_url: str,
    duration_ms: int = 450,
    cooldown_s: float = 0.6,
    right_gain: float = 2.15,
):
    print(f"Opening USB serial {port} @ {baud} baud for Hybrid Mode (ESP32-S3 L/R Direction + Haptics)...")
    ser = serial.Serial(port, baud, timeout=0.02)
    rx_buf = bytearray()
    last_buzz = 0.0

    # Rolling 1.2s RMS-energy tracker for Left (GPIO 4) vs Right (GPIO 5) red mics
    history: deque[tuple[float, float, float]] = deque()
    noise_l = 120.0
    noise_r = 120.0
    latest_l = 0.0
    latest_r = 0.0
    latest_dir = "unknown"
    latest_conf = 0.0

    print(f"Connecting to OSAI events stream: {events_ws_url}")
    try:
        async with websockets.connect(events_ws_url) as ws, websockets.connect(hardware_ws_url) as hw_ws:
            print(
                "Hybrid Mode LIVE!\n"
                "  • Laptop Mic (HUD http://127.0.0.1:5173) -> YAMNet AI horn detection\n"
                "  • ESP32-S3 Red Mics (GPIO 4 & 5)         -> Left / Front / Right direction\n"
                "  • ESP32-S3 Motor (GPIO 17)               -> Instant physical vibration alert\n"
                "(Ctrl+C to stop)"
            )

            async def track_esp32_direction():
                nonlocal noise_l, noise_r, latest_l, latest_r, latest_dir, latest_conf
                last_post = 0.0
                last_rx = time.monotonic()
                while True:
                    try:
                        payload = await asyncio.to_thread(read_next_packet, ser, rx_buf)
                    except (serial.SerialException, OSError) as exc:
                        print(f"\nESP32-S3 USB disconnected ({exc})!")
                        raise RuntimeError("ESP32_DISCONNECTED") from exc

                    now = time.monotonic()
                    if payload:
                        last_rx = now
                        samples = np.frombuffer(payload, dtype="<i2").astype(np.float32)
                        left_rms = float(np.sqrt(np.mean(np.square(samples[0::2]))))
                        right_rms = float(np.sqrt(np.mean(np.square(samples[1::2]))))
                        # Adapt slow noise floor only when quiet
                        if left_rms < noise_l * 2.0:
                            noise_l = 0.985 * noise_l + 0.015 * left_rms
                        if right_rms < noise_r * 2.0:
                            noise_r = 0.985 * noise_r + 0.015 * right_rms
                        history.append((now, left_rms, right_rms))
                        while history and (now - history[0][0]) > 1.2:
                            history.popleft()
                    else:
                        if (now - last_rx) > 1.5:
                            print("\nESP32-S3 USB stream lost (no data for 1.5s)!")
                            raise RuntimeError("ESP32_DISCONNECTED")
                        await asyncio.sleep(0.005)

                    if now - last_post >= 0.15 and history:
                        last_post = now
                        arr_l = np.array([x[1] for x in history], dtype=np.float32)
                        arr_r = np.array([x[2] for x in history], dtype=np.float32)
                        sig_l = float(np.percentile(arr_l, 90))
                        sig_r = float(np.percentile(arr_r, 90))
                        ex_l = max(0.0, sig_l - noise_l * 1.15)
                        ex_r = max(0.0, sig_r - noise_r * 1.15)
                        # Normalize by baseline + right_gain calibration to balance Left vs Right red mics
                        snr_l = ex_l / max(noise_l, 20.0)
                        snr_r = (ex_r / max(noise_r, 20.0)) * right_gain
                        latest_l, latest_r = snr_l * 100.0, snr_r * 100.0

                        if max(ex_l, ex_r) < 12.0 or max(snr_l, snr_r) < 0.15:
                            cur_dir, cur_conf = "unknown", 0.0
                        else:
                            ratio = (snr_l + 0.05) / (snr_r + 0.05)
                            if ratio > 1.35:
                                cur_dir = "left"
                                cur_conf = min(0.95, 0.65 + 0.15 * min(ratio - 1.35, 2.0))
                            elif ratio < (1.0 / 1.35):
                                cur_dir = "right"
                                inv = (snr_r + 0.05) / (snr_l + 0.05)
                                cur_conf = min(0.95, 0.65 + 0.15 * min(inv - 1.35, 2.0))
                            else:
                                cur_dir = "front"
                                cur_conf = 0.78

                        if cur_dir != "unknown":
                            latest_dir, latest_conf = cur_dir, cur_conf
                            await asyncio.to_thread(
                                _post_direction_sync, direction_api_url, cur_dir, cur_conf
                            )

            async def listen_events():
                nonlocal last_buzz
                async for raw_msg in ws:
                    try:
                        msg = json.loads(raw_msg)
                    except Exception:
                        continue
                    if msg.get("type") != "EVENT":
                        continue
                    evt = msg.get("event") or {}
                    cls = evt.get("sound_class", "")
                    if cls not in ("horn", "siren"):
                        continue
                    now = time.monotonic()
                    if now - last_buzz < cooldown_s:
                        continue
                    last_buzz = now
                    conf = float(evt.get("confidence", 0.0))
                    direction = evt.get("direction", "unknown")
                    cmd = f"H:255,255,{duration_ms}\n"
                    try:
                        ser.write(cmd.encode("ascii"))
                        ser.flush()
                    except (serial.SerialException, OSError) as exc:
                        print(f"\nESP32-S3 USB write failed ({exc})!")
                        raise RuntimeError("ESP32_DISCONNECTED") from exc
                    print(
                        f"[BUZZ!] {cls.upper()} (conf={conf:.2f}, dir={direction.upper():7s}, "
                        f"L={latest_l:6.0f}, R={latest_r:6.0f}) -> sent {cmd.strip()}"
                    )

            dir_task = asyncio.create_task(track_esp32_direction())
            evt_task = asyncio.create_task(listen_events())
            done, pending = await asyncio.wait(
                [dir_task, evt_task], return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
            for d in done:
                exc = d.exception()
                if exc and str(exc) != "ESP32_DISCONNECTED":
                    raise exc
            await hw_ws.close()
    finally:
        try:
            ser.close()
        except Exception:
            pass


async def run_hybrid_forever(
    explicit_port: Optional[str],
    baud: int,
    events_ws_url: str,
    direction_api_url: str,
    hardware_ws_url: str,
    right_gain: float = 2.15,
):
    print("Hybrid Auto-Reconnect Bridge started (Ctrl+C to stop)...")
    waiting_logged = False
    while True:
        port = explicit_port or auto_detect_serial_port()
        if not port:
            if not waiting_logged:
                print("Waiting for ESP32-S3 USB connection (/dev/ttyACM* or /dev/ttyUSB*)...")
                waiting_logged = True
            await asyncio.sleep(1.0)
            continue

        waiting_logged = False
        try:
            await run_haptics_listener(
                port,
                baud,
                events_ws_url,
                direction_api_url,
                hardware_ws_url,
                right_gain=right_gain,
            )
        except (serial.SerialException, OSError) as exc:
            print(f"ESP32-S3 serial error ({exc}) — will auto-reconnect when plugged back in...")
        except Exception as exc:
            print(f"Bridge connection interrupted ({exc}) — retrying in 1.5s...")

        await asyncio.sleep(1.2)


def main():
    parser = argparse.ArgumentParser(description="OSAI ESP32-S3 USB Serial Bridge")
    parser.add_argument("--port", default=None, help="Serial port (default: auto-detect /dev/ttyACM0 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=921600, help="Serial baud rate (default: 921600)")
    parser.add_argument("--host", default="127.0.0.1", help="FastAPI backend host")
    parser.add_argument("--backend-port", type=int, default=8000, help="FastAPI backend port")
    parser.add_argument("--mic-spacing-cm", type=float, default=18.0, help="Distance between Left and Right mics in cm")
    parser.add_argument("--debug", action="store_true", help="Enable backend debug WAV saving")
    parser.add_argument("--test-haptics", action="store_true", help="Run quick Left/Right/Both vibration motor test and exit")
    parser.add_argument("--haptics-only", "--hybrid", dest="hybrid", action="store_true", help="Hybrid mode: laptop mic runs YAMNet AI, ESP32-S3 red mics estimate L/F/R direction, and ESP32-S3 motor buzzes on horns")
    parser.add_argument("--right-gain", type=float, default=2.15, help="Gain balance multiplier for Right red mic in hybrid mode (default: 2.15)")
    args = parser.parse_args()

    if args.hybrid:
        events_ws_url = f"ws://{args.host}:{args.backend_port}/ws/events"
        hardware_ws_url = f"ws://{args.host}:{args.backend_port}/ws/hardware"
        direction_api_url = f"http://{args.host}:{args.backend_port}/api/hardware/direction"
        try:
            asyncio.run(
                run_hybrid_forever(
                    args.port,
                    args.baud,
                    events_ws_url,
                    direction_api_url,
                    hardware_ws_url,
                    right_gain=args.right_gain,
                )
            )
        except KeyboardInterrupt:
            print("\nStopped hybrid bridge.")
        return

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
