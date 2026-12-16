import type { AcousticEvent, SystemStatus, EventCreateRequest } from '../types';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export async function checkHealth(): Promise<{ status: string; service: string }> {
  const res = await fetch(`${API_BASE_URL}/api/health`);
  if (!res.ok) throw new Error(`Healthcheck failed: ${res.statusText}`);
  return res.json();
}

export async function fetchSystemStatus(): Promise<SystemStatus> {
  const res = await fetch(`${API_BASE_URL}/api/status`);
  if (!res.ok) throw new Error(`Failed to fetch status: ${res.statusText}`);
  return res.json();
}

export async function fetchEvents(limit: number = 50): Promise<AcousticEvent[]> {
  const res = await fetch(`${API_BASE_URL}/api/events?limit=${limit}`);
  if (!res.ok) throw new Error(`Failed to fetch events: ${res.statusText}`);
  return res.json();
}

export async function postEvent(data: EventCreateRequest): Promise<AcousticEvent> {
  const res = await fetch(`${API_BASE_URL}/api/events`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  if (!res.ok) throw new Error(`Failed to create event: ${res.statusText}`);
  return res.json();
}

export async function triggerSimulationPreset(preset: string): Promise<AcousticEvent> {
  const res = await fetch(`${API_BASE_URL}/api/simulation/trigger`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ preset }),
  });
  if (!res.ok) throw new Error(`Failed to trigger simulation: ${res.statusText}`);
  return res.json();
}

export interface AudioClassificationResponse {
  sound_class: AcousticEvent['sound_class'];
  confidence: number;
  horn_probability: number;
  threshold: number;
  classifier_model: string;
  event: AcousticEvent | null;
}

export async function classifyAudioFile(file: File): Promise<AudioClassificationResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('source', 'audio_replay');
  formData.append('direction', 'unknown');

  const res = await fetch(`${API_BASE_URL}/api/audio/classify`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`Audio classification failed: ${detail}`);
  }
  return res.json();
}

export async function updateClassifierThreshold(
  threshold: number
): Promise<{ status: string; threshold: number; default_threshold: number }> {
  const res = await fetch(`${API_BASE_URL}/api/classifier/threshold`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ threshold }),
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`Failed to update threshold: ${detail}`);
  }
  return res.json();
}

export function getAudioStreamWsUrl(sampleRate: number = 16000): string {
  const wsBase = import.meta.env.VITE_WS_URL
    ? import.meta.env.VITE_WS_URL.replace(/\/ws\/events\/?$/, '')
    : API_BASE_URL.replace(/^http/, 'ws');
  return `${wsBase}/ws/audio?sample_rate=${sampleRate}&broadcast_all=false`;
}
