from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import json
import numpy as np

from backend.app.api.endpoints import router as api_router
from backend.app.audio.localization import (
    StereoGCCPHATLocalization,
    compute_haptic_command,
    estimate_proximity,
)
from backend.app.core.event_manager import event_manager

app = FastAPI(
    title="OSAI Acoustic Awareness API",
    description="Backend API and WebSocket stream for vehicle acoustic awareness and visual directional alerts.",
    version="0.1.0-prototype",
)

# Enable CORS for local Vite dev server and web dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")


@app.websocket("/ws/events")
async def websocket_events_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time acoustic event streaming.
    Clients receive an initial SNAPSHOT with system status and recent events,
    followed by real-time EVENT broadcasts.
    """
    await event_manager.connect_client(websocket)
    try:
        while True:
            # Keep connection alive and accept incoming messages (such as ping/heartbeat)
            data = await websocket.receive_text()
            # If client sends a ping or echo, reply
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        event_manager.disconnect_client(websocket)
    except Exception:
        event_manager.disconnect_client(websocket)


@app.websocket("/ws/hardware")
async def websocket_hardware_presence(websocket: WebSocket):
    """
    Persistent presence channel held open by hardware/serial_bridge.py while
    the ESP32-S3 is actively connected over USB. Closing immediately notifies
    all HUD clients that the ESP32-S3 disconnected.
    """
    await websocket.accept()
    await event_manager.set_hardware_connected(True)
    try:
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        await event_manager.set_hardware_connected(False)


@app.websocket("/ws/audio")
async def websocket_audio_stream(
    websocket: WebSocket,
    sample_rate: int = Query(16000, ge=8000, le=48000),
    channels: int = Query(1, ge=1, le=2),
    mic_spacing_cm: float = Query(18.0, ge=5.0, le=100.0),
    broadcast_all: bool = Query(False),
    debug: bool | None = Query(None),
    debug_label: str | None = Query(None),
):
    """
    Real-time binary audio ingestion WebSocket for hardware devices (ESP32-S3
    USB bridge, Raspberry Pi) or browser microphones.

    Protocol:
      - Client sends binary frames of signed 16-bit little-endian PCM at
        `sample_rate` Hz (`channels=1` mono, or `channels=2` interleaved L/R stereo).
      - Server buffers 1.0 s windows (with 0.5 s hop), classifies the mono mix
        using the trained YAMNet horn classifier, runs Stereo GCC-PHAT DoA +
        proximity + haptic command generation when `channels=2`, returns a JSON
        prediction to the sender, and broadcasts horn alerts to `/ws/events`.
    """
    await websocket.accept()
    bytes_per_sample_frame = channels * 2  # int16 = 2 bytes per channel
    bytes_per_second = sample_rate * bytes_per_sample_frame
    hop_bytes = bytes_per_second // 2      # 0.5 s sliding hop
    pcm_buffer = bytearray()

    localizer = (
        StereoGCCPHATLocalization(
            mic_spacing_m=mic_spacing_cm / 100.0, sample_rate=sample_rate
        )
        if channels == 2
        else None
    )

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            chunk = msg.get("bytes")
            if not chunk:
                continue

            pcm_buffer.extend(chunk)
            while len(pcm_buffer) >= bytes_per_second:
                window = bytes(pcm_buffer[:bytes_per_second])
                del pcm_buffer[:hop_bytes]

                direction = "unknown"
                direction_confidence = None
                angle_deg = None
                proximity = None
                db_fs = None

                if channels == 2 and localizer is not None:
                    interleaved = (
                        np.frombuffer(window, dtype="<i2").astype(np.float32) / 32768.0
                    )
                    left = interleaved[0::2]
                    right = interleaved[1::2]
                    mono_f32 = 0.5 * (left + right)
                    raw_rms = float(np.sqrt(np.mean(np.square(mono_f32))))
                    proximity, db_fs = estimate_proximity(raw_rms)
                    direction, direction_confidence, angle_deg = (
                        localizer.estimate_angle_and_direction(left, right)
                    )
                    mono_pcm = np.clip(mono_f32 * 32767.0, -32768, 32767).astype("<i2").tobytes()
                else:
                    mono_pcm = window
                    mono_f32 = (
                        np.frombuffer(window, dtype="<i2").astype(np.float32) / 32768.0
                    )
                    # Use peak 100 ms sub-frame RMS so short honks aren't diluted by quiet padding
                    frame_len = max(1, sample_rate // 10)
                    usable = (len(mono_f32) // frame_len) * frame_len
                    if usable >= frame_len:
                        frames = mono_f32[:usable].reshape(-1, frame_len)
                        peak_frame_rms = float(np.max(np.sqrt(np.mean(np.square(frames), axis=1))))
                    else:
                        peak_frame_rms = float(np.sqrt(np.mean(np.square(mono_f32))))
                    proximity, db_fs = estimate_proximity(
                        peak_frame_rms, near_rms=0.045, medium_rms=0.022
                    )
                    hw_dir, hw_conf = event_manager.get_fresh_hardware_direction(max_age_s=1.5)
                    if hw_dir != "unknown":
                        direction = hw_dir
                        direction_confidence = hw_conf

                result = await event_manager.classify_and_record_audio(
                    audio_bytes=mono_pcm,
                    sample_rate=sample_rate,
                    source="hardware",
                    direction=direction,
                    direction_confidence=direction_confidence,
                    proximity=proximity or "unknown",
                    db_fs=db_fs,
                    broadcast_non_horn=broadcast_all,
                    debug=debug,
                    debug_label=debug_label,
                )

                haptic = None
                if channels == 2 and result["sound_class"] in ("horn", "siren"):
                    haptic = compute_haptic_command(direction, proximity or "medium")

                payload = {
                    "type": "CLASSIFICATION",
                    **result,
                    "direction": direction,
                    "direction_confidence": direction_confidence,
                    "angle_deg": angle_deg,
                    "proximity": proximity,
                    "db_fs": db_fs,
                    "haptic": haptic,
                }
                await websocket.send_text(json.dumps(payload))
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
