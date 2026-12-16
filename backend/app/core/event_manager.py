import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from typing import List, Optional, Set
from fastapi import WebSocket

from backend.app.schemas.event import (
    AcousticEvent,
    EventCreateRequest,
    EventSource,
    SystemStatus,
    SoundClass,
    Direction,
    AlertState,
    Proximity,
)
from backend.app.audio.classifier import (
    BaseClassifier,
    PlaceholderClassifier,
    YAMNetHornClassifier,
    load_default_classifier,
)
from backend.app.audio.localization import BaseLocalization, PlaceholderLocalization
from backend.app.adapters.input_adapter import (
    BaseInputAdapter,
    SimulationAdapter,
    HardwareStreamAdapterStub,
)


class EventManager:
    """Core event processing, alert lifecycle, and WebSocket broadcast manager."""

    def __init__(
        self,
        classifier: Optional[BaseClassifier] = None,
        localization: Optional[BaseLocalization] = None,
        input_adapter: Optional[BaseInputAdapter] = None,
        max_history: int = 100,
    ):
        self.classifier: BaseClassifier = classifier or load_default_classifier()
        self.localization: BaseLocalization = localization or PlaceholderLocalization()
        self.input_adapter: BaseInputAdapter = input_adapter or SimulationAdapter()
        self.max_history = max_history

        self._events: List[AcousticEvent] = []
        self._active_connections: Set[WebSocket] = set()
        self._total_events_processed: int = 0
        self._lock = asyncio.Lock()
        self._hw_direction: Optional[tuple[Direction, float, float]] = None
        self._hardware_connected: bool = False

    async def set_hardware_connected(self, connected: bool) -> None:
        """Update ESP32-S3 USB bridge connection state and broadcast immediately to HUD clients."""
        self._hardware_connected = connected
        if not connected:
            self._hw_direction = None
        payload = json.dumps({"type": "HARDWARE_STATUS", "hardware_connected": connected})
        disconnected: Set[WebSocket] = set()
        for connection in list(self._active_connections):
            try:
                await connection.send_text(payload)
            except Exception:
                disconnected.add(connection)
        for dc in disconnected:
            self._active_connections.discard(dc)

    def update_hardware_direction(self, direction: Direction, confidence: float) -> None:
        """Store the latest Left/Center/Right direction estimate from ESP32-S3 mics."""
        self._hw_direction = (direction, float(confidence), time.monotonic())

    def get_fresh_hardware_direction(
        self, max_age_s: float = 1.5
    ) -> tuple[Direction, Optional[float]]:
        """Return latest hardware direction if updated within `max_age_s`, else unknown."""
        if self._hw_direction is None:
            return "unknown", None
        direction, confidence, ts = self._hw_direction
        if (time.monotonic() - ts) > max_age_s:
            return "unknown", None
        return direction, confidence

    async def connect_client(self, websocket: WebSocket):
        """Register a new WebSocket client and send initial snapshot."""
        await websocket.accept()
        self._active_connections.add(websocket)
        # Send initial status & most recent events
        try:
            snapshot = {
                "type": "SNAPSHOT",
                "status": self.get_system_status().model_dump(),
                "recent_events": [e.model_dump() for e in self._events[-10:]],
            }
            await websocket.send_text(json.dumps(snapshot))
        except Exception:
            self._active_connections.discard(websocket)

    def disconnect_client(self, websocket: WebSocket):
        """Unregister a disconnected WebSocket client."""
        self._active_connections.discard(websocket)

    async def broadcast_event(self, event: AcousticEvent):
        """Broadcast an event to all connected WebSocket clients."""
        payload = json.dumps({"type": "EVENT", "event": event.model_dump()})
        disconnected: Set[WebSocket] = set()
        for connection in list(self._active_connections):
            try:
                await connection.send_text(payload)
            except Exception:
                disconnected.add(connection)
        for dc in disconnected:
            self._active_connections.discard(dc)

    async def record_event(self, event: AcousticEvent) -> AcousticEvent:
        """Store an event and notify active subscribers."""
        async with self._lock:
            self._events.append(event)
            if len(self._events) > self.max_history:
                self._events.pop(0)
            self._total_events_processed += 1

        await self.broadcast_event(event)
        return event

    async def create_event(self, req: EventCreateRequest) -> AcousticEvent:
        """Create and ingest a validated event."""
        event_id = f"evt_{uuid.uuid4().hex[:10]}"
        timestamp = datetime.now(timezone.utc).isoformat()
        event = AcousticEvent(
            event_id=event_id,
            timestamp=timestamp,
            sound_class=req.sound_class,
            confidence=req.confidence,
            direction=req.direction,
            direction_confidence=req.direction_confidence,
            source=req.source,
            alert_state=req.alert_state,
            proximity=req.proximity,
            db_fs=req.db_fs,
        )
        return await self.record_event(event)

    def get_events(self, limit: int = 50) -> List[AcousticEvent]:
        """Retrieve recent events in reverse chronological order."""
        return list(reversed(self._events[-limit:]))

    def get_system_status(self) -> SystemStatus:
        """Return truthful current system diagnostics and availability."""
        is_yamnet = isinstance(self.classifier, YAMNetHornClassifier)
        return SystemStatus(
            status="operational",
            backend_version="0.1.0-prototype",
            input_mode=self.input_adapter.source_type,
            classifier_available=self.classifier.is_available,
            classifier_model=self.classifier.name,
            classifier_threshold=self.classifier.threshold if is_yamnet else None,
            classifier_default_threshold=self.classifier.default_threshold if is_yamnet else None,
            localization_available=self.localization.is_available,
            localization_method=self.localization.method_name,
            active_websocket_connections=len(self._active_connections),
            total_events_processed=self._total_events_processed,
            hardware_connected=self._hardware_connected,
        )

    def set_classifier_threshold(self, threshold: float) -> dict:
        """Update the active classifier's runtime decision threshold in memory."""
        if not isinstance(self.classifier, YAMNetHornClassifier):
            raise RuntimeError("Active classifier does not support runtime threshold adjustment.")
        updated = self.classifier.set_threshold(threshold)
        return {
            "threshold": updated,
            "default_threshold": self.classifier.default_threshold,
        }

    async def trigger_simulation_preset(self, preset: str) -> AcousticEvent:
        """
        Generate explicit simulation presets:
        - horn_front_left
        - horn_rear
        - siren_front_right
        - non_horn_traffic
        - uncertain_classification
        - unknown_direction
        """
        if preset == "horn_front_left":
            req = EventCreateRequest(
                sound_class="horn",
                confidence=0.92,
                direction="front_left",
                direction_confidence=0.88,
                source="simulation",
                alert_state="active",
            )
        elif preset == "horn_rear":
            req = EventCreateRequest(
                sound_class="horn",
                confidence=0.89,
                direction="rear",
                direction_confidence=0.82,
                source="simulation",
                alert_state="active",
            )
        elif preset == "siren_front_right":
            req = EventCreateRequest(
                sound_class="siren",
                confidence=0.95,
                direction="front_right",
                direction_confidence=0.91,
                source="simulation",
                alert_state="active",
            )
        elif preset == "non_horn_sound":
            req = EventCreateRequest(
                sound_class="other",
                confidence=0.74,
                direction="left",
                direction_confidence=0.65,
                source="simulation",
                alert_state="cleared",
            )
        elif preset == "uncertain_classification":
            req = EventCreateRequest(
                sound_class="unknown",
                confidence=0.48,
                direction="front",
                direction_confidence=0.52,
                source="simulation",
                alert_state="uncertain",
            )
        elif preset == "unknown_direction":
            req = EventCreateRequest(
                sound_class="horn",
                confidence=0.91,
                direction="unknown",
                direction_confidence=None,
                source="simulation",
                alert_state="active",
            )
        else:
            req = EventCreateRequest(
                sound_class="horn",
                confidence=0.85,
                direction="front",
                direction_confidence=0.80,
                source="simulation",
                alert_state="active",
            )

        return await self.create_event(req)

    async def classify_and_record_audio(
        self,
        audio_bytes: bytes,
        sample_rate: int = 16000,
        source: EventSource = "audio_replay",
        direction: Direction = "unknown",
        direction_confidence: Optional[float] = None,
        proximity: Proximity = "unknown",
        db_fs: Optional[float] = None,
        broadcast_non_horn: bool = True,
        debug: Optional[bool] = None,
        debug_label: Optional[str] = None,
    ) -> dict:
        """
        Runs the active classifier on raw WAV or 16 kHz int16 PCM bytes,
        records an AcousticEvent, and broadcasts it to connected HUD clients.
        """
        debug_info = None
        if isinstance(self.classifier, YAMNetHornClassifier):
            details = await asyncio.to_thread(
                self.classifier.classify_with_details,
                audio_bytes,
                sample_rate,
                debug,
                debug_label,
            )
            sound_class: SoundClass = details["sound_class"]  # type: ignore[assignment]
            confidence = float(details["confidence"])
            horn_probability = float(details["horn_probability"])
            threshold = float(details["threshold"])
            debug_info = details.get("debug")
        else:
            sound_class, confidence = await asyncio.to_thread(
                self.classifier.classify, audio_bytes
            )
            horn_probability = confidence if sound_class == "horn" else 0.0
            threshold = 0.5

        alert_state: AlertState = (
            "active"
            if sound_class in ("horn", "siren")
            else ("uncertain" if sound_class == "unknown" else "cleared")
        )

        event = None
        if sound_class in ("horn", "siren") or broadcast_non_horn:
            req = EventCreateRequest(
                sound_class=sound_class,
                confidence=max(0.0, min(1.0, confidence)),
                direction=direction,
                direction_confidence=direction_confidence,
                source=source,
                alert_state=alert_state,
                proximity=proximity,
                db_fs=db_fs,
            )
            event = await self.create_event(req)

        response = {
            "sound_class": sound_class,
            "confidence": confidence,
            "horn_probability": horn_probability,
            "threshold": threshold,
            "classifier_model": self.classifier.name,
            "event": event.model_dump() if event else None,
        }
        if debug_info is not None:
            response["debug"] = debug_info
        return response


# Global singleton instance for application lifecycle
event_manager = EventManager()
