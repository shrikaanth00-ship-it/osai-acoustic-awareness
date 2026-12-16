from typing import List, Optional
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field

from backend.app.schemas.event import (
    AcousticEvent,
    Direction,
    EventCreateRequest,
    EventSource,
    SystemStatus,
)
from backend.app.core.event_manager import event_manager

router = APIRouter()


class SimulationTriggerRequest(BaseModel):
    preset: str = "horn_front_left"


class HardwareDirectionUpdate(BaseModel):
    direction: Direction
    confidence: float = 0.75


class ThresholdUpdateRequest(BaseModel):
    threshold: float = Field(..., ge=0.01, le=0.99)


@router.get("/health", status_code=status.HTTP_200_OK)
async def get_health():
    """Healthcheck endpoint for orchestrators and local uptime checks."""
    return {"status": "healthy", "service": "osai-backend"}


@router.get("/status", response_model=SystemStatus)
async def get_status():
    """Returns runtime diagnostics, adapter connection status, and model availability."""
    return event_manager.get_system_status()


@router.get("/events", response_model=List[AcousticEvent])
async def list_events(limit: int = Query(50, ge=1, le=100)):
    """Retrieve historical acoustic events in reverse chronological order."""
    return event_manager.get_events(limit=limit)


@router.post("/events", response_model=AcousticEvent, status_code=status.HTTP_201_CREATED)
async def create_event(req: EventCreateRequest):
    """
    Ingests a new acoustic event into the system.
    Broadcasts the event to all connected WebSocket clients.
    """
    return await event_manager.create_event(req)


@router.post("/hardware/direction", status_code=status.HTTP_200_OK)
async def update_hardware_direction(req: HardwareDirectionUpdate):
    """Receives live Left/Front/Right direction hints from the ESP32-S3 stereo mic bridge."""
    event_manager.update_hardware_direction(req.direction, req.confidence)
    return {"status": "ok", "direction": req.direction, "confidence": req.confidence}


@router.post("/classifier/threshold", status_code=status.HTTP_200_OK)
async def update_classifier_threshold(req: ThresholdUpdateRequest):
    """Adjusts the active horn classifier's runtime decision threshold in memory."""
    if not event_manager.classifier.is_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained audio classifier is not loaded.",
        )
    try:
        result = event_manager.set_classifier_threshold(req.threshold)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return {"status": "ok", **result}


@router.post("/simulation/trigger", response_model=AcousticEvent)
async def trigger_simulation(req: SimulationTriggerRequest):
    """
    Triggers an explicit simulation preset event.
    Available presets:
      - horn_front_left
      - horn_rear
      - siren_front_right
      - non_horn_sound
      - uncertain_classification
      - unknown_direction
    """
    return await event_manager.trigger_simulation_preset(req.preset)


@router.post("/audio/classify")
async def classify_audio_clip(
    file: UploadFile = File(...),
    source: EventSource = Form("audio_replay"),
    direction: Direction = Form("unknown"),
    direction_confidence: Optional[float] = Form(None),
    debug: Optional[bool] = Query(None),
    debug_label: Optional[str] = Query(None),
):
    """
    Classifies an uploaded WAV (or 16 kHz mono int16 PCM) audio clip using the
    loaded YAMNet horn classifier and broadcasts the resulting event to the HUD.
    """
    if not event_manager.classifier.is_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained audio classifier is not loaded.",
        )

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    return await event_manager.classify_and_record_audio(
        audio_bytes=audio_bytes,
        source=source,
        direction=direction,
        direction_confidence=direction_confidence,
        broadcast_non_horn=True,
        debug=debug,
        debug_label=debug_label,
    )
