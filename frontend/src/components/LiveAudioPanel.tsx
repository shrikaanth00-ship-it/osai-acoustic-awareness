import React, { useEffect, useRef, useState } from 'react';
import { Mic, MicOff, Upload, Activity, AlertTriangle, CheckCircle2, Waves } from 'lucide-react';
import {
  classifyAudioFile,
  getAudioStreamWsUrl,
  updateClassifierThreshold,
  type AudioClassificationResponse,
} from '../services/api';

interface LiveAudioPanelProps {
  isBackendConnected: boolean;
  classifierAvailable: boolean;
  classifierModel?: string;
  classifierThreshold?: number;
  classifierDefaultThreshold?: number;
}

const TARGET_SAMPLE_RATE = 16000;
const FALLBACK_LPF_CUTOFF_HZ = 7200; // Below 8 kHz Nyquist for 16 kHz output

function floatToInt16(input: Float32Array): Int16Array {
  const out = new Int16Array(input.length);
  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

/**
 * Fallback resampler used ONLY if the browser refuses AudioContext({ sampleRate: 16000 }).
 * Assumes the input has already passed through the anti-aliasing low-pass filter node
 * in the Web Audio graph, and preserves fractional phase across buffers to prevent drift.
 */
function createFilteredFallbackResampler(inputSampleRate: number) {
  const ratio = inputSampleRate / TARGET_SAMPLE_RATE;
  let phase = 0;
  let prevSample = 0;

  return (input: Float32Array): Int16Array => {
    const outSamples: number[] = [];
    let pos = phase;
    while (pos < input.length) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = idx === 0 && pos < 0 ? prevSample : (input[idx] ?? prevSample);
      const s1 = input[idx + 1] ?? s0;
      const sample = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
      outSamples.push(sample < 0 ? sample * 0x8000 : sample * 0x7fff);
      pos += ratio;
    }
    phase = pos - input.length;
    if (input.length > 0) {
      prevSample = input[input.length - 1];
    }
    return Int16Array.from(outSamples);
  };
}

export const LiveAudioPanel: React.FC<LiveAudioPanelProps> = ({
  isBackendConnected,
  classifierAvailable,
  classifierModel,
  classifierThreshold,
  classifierDefaultThreshold,
}) => {
  const [isListening, setIsListening] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [lastResult, setLastResult] = useState<AudioClassificationResponse | null>(null);
  const [lastSourceLabel, setLastSourceLabel] = useState<string>('');
  const [isUploading, setIsUploading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [threshold, setThreshold] = useState<number>(classifierThreshold ?? 0.0707);
  const defaultThreshold = classifierDefaultThreshold ?? 0.0707;
  const thresholdSyncTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (typeof classifierThreshold === 'number') {
      setThreshold(classifierThreshold);
    }
  }, [classifierThreshold]);

  const handleThresholdChange = (nextVal: number, immediate: boolean = false) => {
    const clamped = Math.max(0.01, Math.min(0.95, nextVal));
    setThreshold(clamped);
    if (!isBackendConnected || !classifierAvailable) return;
    if (thresholdSyncTimerRef.current) {
      window.clearTimeout(thresholdSyncTimerRef.current);
    }
    const pushUpdate = () => {
      updateClassifierThreshold(clamped).catch((err) => {
        setErrorMsg(err instanceof Error ? err.message : 'Failed to update threshold.');
      });
    };
    if (immediate) {
      pushUpdate();
    } else {
      thresholdSyncTimerRef.current = window.setTimeout(pushUpdate, 120);
    }
  };

  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const stopMic = () => {
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current.onaudioprocess = null;
      processorRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setIsListening(false);
    setMicLevel(0);
  };

  useEffect(() => {
    return () => {
      stopMic();
    };
  }, []);

  const startMic = async () => {
    setErrorMsg(null);
    if (!isBackendConnected) {
      setErrorMsg('FastAPI backend is not connected.');
      return;
    }
    if (!classifierAvailable) {
      setErrorMsg('Trained YAMNet classifier is not loaded on the backend.');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMsg('Microphone capture is not supported in this browser context.');
      return;
    }

    try {
      // Disable browser DSP so horns are not suppressed or altered
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
      streamRef.current = stream;

      const audioTrack = stream.getAudioTracks()[0];
      const appliedSettings = audioTrack?.getSettings ? audioTrack.getSettings() : {};
      console.info('[OSAI Audio] Requested mic constraints: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false }');
      console.info('[OSAI Audio] Browser-applied mic track settings:', appliedSettings);

      const ws = new WebSocket(getAudioStreamWsUrl(TARGET_SAMPLE_RATE));
      ws.binaryType = 'arraybuffer';
      wsRef.current = ws;

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          if (msg.type === 'CLASSIFICATION') {
            setLastResult({
              sound_class: msg.sound_class,
              confidence: msg.confidence,
              horn_probability: msg.horn_probability,
              threshold: msg.threshold,
              classifier_model: msg.classifier_model,
              event: msg.event ?? null,
            });
            setLastSourceLabel('Live Microphone (1.0 s window)');
          }
        } catch {
          // ignore malformed messages
        }
      };

      ws.onerror = () => {
        setErrorMsg('Audio WebSocket connection error. Check that the backend is running.');
        stopMic();
      };

      ws.onclose = () => {
        setIsListening(false);
        setMicLevel(0);
      };

      ws.onopen = () => {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        let audioCtx: AudioContext;
        try {
          audioCtx = new AudioCtx({ sampleRate: TARGET_SAMPLE_RATE });
        } catch {
          audioCtx = new AudioCtx();
        }
        audioCtxRef.current = audioCtx;

        const source = audioCtx.createMediaStreamSource(stream);
        const processor = audioCtx.createScriptProcessor(4096, 1, 1);
        processorRef.current = processor;

        const needsFallbackResample = audioCtx.sampleRate !== TARGET_SAMPLE_RATE;
        const fallbackResampler = needsFallbackResample
          ? createFilteredFallbackResampler(audioCtx.sampleRate)
          : null;

        if (needsFallbackResample) {
          // 4th-order Butterworth anti-aliasing low-pass filter before decimation
          const lpf1 = audioCtx.createBiquadFilter();
          lpf1.type = 'lowpass';
          lpf1.frequency.value = FALLBACK_LPF_CUTOFF_HZ;
          lpf1.Q.value = 0.5412;

          const lpf2 = audioCtx.createBiquadFilter();
          lpf2.type = 'lowpass';
          lpf2.frequency.value = FALLBACK_LPF_CUTOFF_HZ;
          lpf2.Q.value = 1.3066;

          source.connect(lpf1);
          lpf1.connect(lpf2);
          lpf2.connect(processor);
          console.info(
            `[OSAI Audio] AudioContext rate is ${audioCtx.sampleRate} Hz; using 4th-order ${FALLBACK_LPF_CUTOFF_HZ} Hz LPF + filtered fallback resampler -> ${TARGET_SAMPLE_RATE} Hz`
          );
        } else {
          source.connect(processor);
          console.info(
            `[OSAI Audio] Using native browser-resampled AudioContext at ${audioCtx.sampleRate} Hz`
          );
        }

        processor.onaudioprocess = (e) => {
          const input = e.inputBuffer.getChannelData(0);
          let sumSq = 0;
          for (let i = 0; i < input.length; i++) {
            sumSq += input[i] * input[i];
          }
          const rms = Math.sqrt(sumSq / input.length);
          setMicLevel(Math.min(100, Math.round(rms * 320)));

          if (ws.readyState === WebSocket.OPEN) {
            const pcm16 = fallbackResampler ? fallbackResampler(input) : floatToInt16(input);
            ws.send(pcm16.buffer as ArrayBuffer);
          }
        };

        processor.connect(audioCtx.destination);
        setIsListening(true);
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to access microphone.';
      setErrorMsg(msg);
      stopMic();
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    setIsUploading(true);
    try {
      const res = await classifyAudioFile(file);
      setLastResult(res);
      setLastSourceLabel(`File: ${file.name}`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Classification failed.');
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const hornPct = lastResult ? Math.round(lastResult.horn_probability * 100) : 0;
  const thresholdPct = Math.round(threshold * 1000) / 10;
  const defaultThresholdPct = Math.round(defaultThreshold * 1000) / 10;
  const isCustomThreshold = Math.abs(threshold - defaultThreshold) > 0.004;
  const isHorn = lastResult?.sound_class === 'horn';

  return (
    <section
      className="glass-panel"
      style={{
        padding: '20px 24px',
        display: 'flex',
        flexDirection: 'column',
        gap: '16px',
        border: isHorn
          ? '1px solid rgba(255, 51, 75, 0.6)'
          : '1px solid rgba(0, 240, 255, 0.25)',
        boxShadow: isHorn ? '0 0 24px rgba(255, 51, 75, 0.18)' : undefined,
      }}
    >
      {/* Header Row */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '12px',
        }}
      >
        <div>
          <h2
            style={{
              fontSize: '1.05rem',
              fontWeight: 700,
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              color: '#fff',
            }}
          >
            <Waves size={18} color="var(--accent-cyan)" />
            Live YAMNet AI Acoustic Inference
          </h2>
          <p style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: 2 }}>
            {classifierAvailable
              ? `Model ready: ${classifierModel ?? 'OSAI-YAMNet-Horn-Classifier'} • Stream live mic audio or upload a .WAV clip`
              : 'Waiting for backend YAMNet classifier to come online'}
          </p>
        </div>

        {/* Action Buttons */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
          <button
            type="button"
            onClick={isListening ? stopMic : startMic}
            disabled={!isBackendConnected || !classifierAvailable}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '8px',
              padding: '9px 16px',
              borderRadius: '8px',
              border: isListening ? '1px solid #ff334b' : '1px solid var(--accent-cyan)',
              background: isListening
                ? 'rgba(255, 51, 75, 0.2)'
                : 'rgba(0, 240, 255, 0.14)',
              color: isListening ? '#ff6b7d' : 'var(--accent-cyan)',
              fontWeight: 700,
              fontSize: '0.82rem',
              cursor: !isBackendConnected || !classifierAvailable ? 'not-allowed' : 'pointer',
              opacity: !isBackendConnected || !classifierAvailable ? 0.5 : 1,
            }}
          >
            {isListening ? <MicOff size={16} /> : <Mic size={16} />}
            {isListening ? 'Stop Live Mic' : 'Start Live Mic'}
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*,.wav,.flac,.ogg"
            onChange={handleFileChange}
            style={{ display: 'none' }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={!isBackendConnected || !classifierAvailable || isUploading}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '8px',
              padding: '9px 16px',
              borderRadius: '8px',
              border: '1px solid rgba(255, 255, 255, 0.18)',
              background: 'rgba(255, 255, 255, 0.06)',
              color: '#e2e8f0',
              fontWeight: 600,
              fontSize: '0.82rem',
              cursor:
                !isBackendConnected || !classifierAvailable || isUploading
                  ? 'not-allowed'
                  : 'pointer',
              opacity: !isBackendConnected || !classifierAvailable || isUploading ? 0.5 : 1,
            }}
          >
            <Upload size={16} />
            {isUploading ? 'Classifying…' : 'Test .WAV File'}
          </button>
        </div>
      </div>

      {errorMsg && (
        <div
          role="alert"
          style={{
            padding: '10px 14px',
            borderRadius: '8px',
            background: 'rgba(255, 51, 75, 0.14)',
            border: '1px solid rgba(255, 51, 75, 0.4)',
            color: '#fda4af',
            fontSize: '0.8rem',
          }}
        >
          {errorMsg}
        </div>
      )}

      {/* Live Meters Row */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
          gap: '16px',
          alignItems: 'center',
        }}
      >
        {/* Horn Probability Bar */}
        <div
          style={{
            background: 'rgba(0, 0, 0, 0.3)',
            padding: '14px 16px',
            borderRadius: '10px',
            border: '1px solid rgba(255, 255, 255, 0.08)',
          }}
        >
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              marginBottom: '8px',
              fontSize: '0.78rem',
            }}
          >
            <span style={{ color: 'var(--text-muted)', fontWeight: 600 }}>
              YAMNet Horn Probability
            </span>
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontWeight: 800,
                fontSize: '0.92rem',
                color: isHorn ? '#ff334b' : '#38bdf8',
              }}
            >
              {lastResult ? `${hornPct}%` : '—'}
            </span>
          </div>

          {/* Interactive Horn Probability Bar + Draggable Threshold Slider */}
          <div
            style={{
              position: 'relative',
              height: '22px',
              display: 'flex',
              alignItems: 'center',
            }}
          >
            {/* Probability Track + Live Fill */}
            <div
              style={{
                position: 'relative',
                width: '100%',
                height: '12px',
                borderRadius: '999px',
                background: 'rgba(255, 255, 255, 0.08)',
                overflow: 'hidden',
                pointerEvents: 'none',
              }}
            >
              <div
                style={{
                  width: `${hornPct}%`,
                  height: '100%',
                  borderRadius: '999px',
                  background: isHorn
                    ? 'linear-gradient(90deg, #f59e0b, #ff334b)'
                    : 'linear-gradient(90deg, #0ea5e9, #10b981)',
                  transition: 'width 0.2s ease',
                }}
              />
            </div>

            {/* Draggable Threshold Slider Overlaid Directly on the Probability Bar */}
            <input
              type="range"
              min={1}
              max={95}
              step={1}
              value={Math.round(threshold * 100)}
              disabled={!isBackendConnected || !classifierAvailable}
              aria-label="Horn detection threshold percentage"
              title={`Drag to adjust horn detection threshold (${thresholdPct}%)`}
              onChange={(e) => handleThresholdChange(Number(e.target.value) / 100)}
              className="osai-threshold-slider"
              style={{
                position: 'absolute',
                inset: 0,
                width: '100%',
                height: '100%',
                margin: 0,
                background: 'transparent',
                cursor: !isBackendConnected || !classifierAvailable ? 'not-allowed' : 'ew-resize',
              }}
            />
          </div>

          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              marginTop: '6px',
              fontSize: '0.7rem',
              color: 'var(--text-subtle)',
              fontFamily: 'var(--font-mono)',
              gap: '8px',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span style={{ color: '#e2e8f0', fontWeight: 700 }}>
                Threshold: {thresholdPct}%
              </span>
              {isCustomThreshold && (
                <button
                  type="button"
                  onClick={() => handleThresholdChange(defaultThreshold, true)}
                  style={{
                    fontSize: '0.65rem',
                    fontFamily: 'var(--font-mono)',
                    padding: '2px 6px',
                    borderRadius: '4px',
                    border: '1px solid rgba(0, 240, 255, 0.35)',
                    background: 'rgba(0, 240, 255, 0.1)',
                    color: 'var(--accent-cyan)',
                    cursor: 'pointer',
                  }}
                >
                  Reset ({defaultThresholdPct}%)
                </button>
              )}
            </div>
            <span>{lastSourceLabel || 'Drag slider to tune sensitivity'}</span>
          </div>
          <style>{`
            .osai-threshold-slider {
              -webkit-appearance: none;
              appearance: none;
            }
            .osai-threshold-slider::-webkit-slider-runnable-track {
              background: transparent;
              height: 12px;
            }
            .osai-threshold-slider::-webkit-slider-thumb {
              -webkit-appearance: none;
              appearance: none;
              width: 10px;
              height: 20px;
              margin-top: -4px;
              border-radius: 4px;
              background: #ffffff;
              border: 2px solid #0ea5e9;
              box-shadow: 0 0 8px rgba(0, 240, 255, 0.75);
              cursor: ew-resize;
            }
            .osai-threshold-slider::-moz-range-track {
              background: transparent;
              height: 12px;
            }
            .osai-threshold-slider::-moz-range-thumb {
              width: 10px;
              height: 20px;
              border-radius: 4px;
              background: #ffffff;
              border: 2px solid #0ea5e9;
              box-shadow: 0 0 8px rgba(0, 240, 255, 0.75);
              cursor: ew-resize;
            }
          `}</style>
        </div>

        {/* Live Mic Input Level & Verdict Pill */}
        <div
          style={{
            background: 'rgba(0, 0, 0, 0.3)',
            padding: '14px 16px',
            borderRadius: '10px',
            border: '1px solid rgba(255, 255, 255, 0.08)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '14px',
          }}
        >
          <div style={{ flex: 1 }}>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '6px',
                fontSize: '0.76rem',
                color: 'var(--text-muted)',
                marginBottom: '8px',
              }}
            >
              <Activity size={14} color={isListening ? '#10b981' : 'var(--text-subtle)'} />
              <span>{isListening ? 'Microphone Live (16 kHz PCM)' : 'Microphone Standby'}</span>
            </div>
            <div
              style={{
                height: '10px',
                borderRadius: '999px',
                background: 'rgba(255, 255, 255, 0.08)',
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  width: `${micLevel}%`,
                  height: '100%',
                  background: isListening ? '#10b981' : 'transparent',
                  transition: 'width 0.08s linear',
                }}
              />
            </div>
          </div>

          <div
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              padding: '8px 14px',
              borderRadius: '8px',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.78rem',
              fontWeight: 800,
              whiteSpace: 'nowrap',
              background: !lastResult
                ? 'rgba(255, 255, 255, 0.06)'
                : isHorn
                ? 'rgba(255, 51, 75, 0.22)'
                : 'rgba(16, 185, 129, 0.16)',
              color: !lastResult ? 'var(--text-muted)' : isHorn ? '#ff5568' : '#34d399',
              border: !lastResult
                ? '1px solid rgba(255, 255, 255, 0.1)'
                : isHorn
                ? '1px solid rgba(255, 51, 75, 0.5)'
                : '1px solid rgba(16, 185, 129, 0.4)',
            }}
          >
            {isHorn ? <AlertTriangle size={15} /> : <CheckCircle2 size={15} />}
            {!lastResult ? 'READY' : isHorn ? 'HORN DETECTED' : 'AMBIENT / CLEAR'}
          </div>
        </div>
      </div>
    </section>
  );
};
