import React, { useState, useEffect, useRef } from 'react';
import type { AcousticEvent } from '../types';
import { Play, Pause } from 'lucide-react';

interface RoadSceneHUDProps {
  currentEvent: AcousticEvent | null;
  onTriggerPreset?: (preset: string) => Promise<void>;
  isBackendConnected?: boolean;
}

interface ScenarioState {
  key: string;
  title: string;
  sub: string;
  chipTop: string;
  chipSub: string;
  actorType: 'auto' | 'amb' | null;
  actorX: number;
  actorY: number;
  rippleColor: string;
  rippleFast: boolean;
  isUnsure: boolean;
  statusBadge: string;
  badgeColor: string;
}

export const RoadSceneHUD: React.FC<RoadSceneHUDProps> = ({
  currentEvent,
  onTriggerPreset,
  isBackendConnected = true,
}) => {
  const [activeScenario, setActiveScenario] = useState<string>('quiet');
  const [subText, setSubText] = useState<string>('Nothing needs your attention.');
  const [actorProgress, setActorProgress] = useState<number>(0);
  const [isAutoLoop, setIsAutoLoop] = useState<boolean>(false);
  const [historyItems, setHistoryItems] = useState<{ label: string; time: number }[]>([]);
  const loopTimerRef = useRef<number | null>(null);
  const stepTimerRef = useRef<number | null>(null);

  // Scenarios mapping
  const SCENARIOS: Record<string, ScenarioState> = {
    quiet: {
      key: 'quiet',
      title: 'All quiet',
      sub: 'Nothing needs your attention.',
      chipTop: 'Road clear',
      chipSub: 'Acoustic monitoring active',
      actorType: null,
      actorX: 550,
      actorY: 430,
      rippleColor: '#2F7D4F',
      rippleFast: false,
      isUnsure: false,
      statusBadge: 'QUIET',
      badgeColor: '#10b981',
    },
    horn: {
      key: 'horn',
      title: 'Horn behind you',
      sub: 'Close, and getting closer.',
      chipTop: 'Vehicle honking',
      chipSub: 'Behind you, left lane',
      actorType: 'auto',
      actorX: 350,
      actorY: 560,
      rippleColor: '#FF8A3D',
      rippleFast: false,
      isUnsure: false,
      statusBadge: 'HORN DETECTED',
      badgeColor: '#f97316',
    },
    siren: {
      key: 'siren',
      title: 'Siren ahead, on the right',
      sub: 'Close. It may need the lane.',
      chipTop: 'Ambulance siren',
      chipSub: 'Ahead, right lane',
      actorType: 'amb',
      actorX: 750,
      actorY: 170,
      rippleColor: '#E03131',
      rippleFast: true,
      isUnsure: false,
      statusBadge: 'EMERGENCY SIREN',
      badgeColor: '#ef4444',
    },
    unsure: {
      key: 'unsure',
      title: 'Loud sound detected',
      sub: "I can't tell what it was, or where from.",
      chipTop: 'Uncertain acoustic event',
      chipSub: 'Direction unavailable',
      actorType: null,
      actorX: 550,
      actorY: 410,
      rippleColor: '#EAB308',
      rippleFast: false,
      isUnsure: true,
      statusBadge: 'UNCERTAIN',
      badgeColor: '#eab308',
    },
  };

  // Switch scenario
  const applyScenario = (key: string) => {
    if (stepTimerRef.current) clearTimeout(stepTimerRef.current);
    
    const sc = SCENARIOS[key] || SCENARIOS.quiet;
    setActiveScenario(key);
    setSubText(sc.sub);

    if (key !== 'quiet') {
      setHistoryItems((prev) => [
        { label: sc.title, time: Date.now() },
        ...prev.slice(0, 3),
      ]);
    }

    // Two-step approach simulation for dynamic feeling
    if (key === 'horn') {
      setActorProgress(0); // far off (y=620)
      setSubText('Behind you, a little way off');
      stepTimerRef.current = window.setTimeout(() => {
        setActorProgress(1); // closer (y=560)
        setSubText('Close, and getting closer.');
      }, 1800);
    } else if (key === 'siren') {
      setActorProgress(0); // far off ahead (y=50)
      setSubText('Far off, ahead of you in right lane');
      stepTimerRef.current = window.setTimeout(() => {
        setActorProgress(1); // closer ahead (y=160)
        setSubText('Approaching fast. It may need the lane.');
      }, 1600);
    }
  };

  // Sync with incoming WebSocket events from backend
  useEffect(() => {
    if (!currentEvent) return;
    if (currentEvent.sound_class === 'horn') {
      applyScenario('horn');
    } else if (currentEvent.sound_class === 'siren') {
      applyScenario('siren');
    } else if (currentEvent.sound_class === 'unknown' || currentEvent.alert_state === 'uncertain') {
      applyScenario('unsure');
    } else {
      applyScenario('quiet');
    }
  }, [currentEvent]);

  // Handle Demo Loop
  useEffect(() => {
    if (loopTimerRef.current) clearInterval(loopTimerRef.current);
    if (!isAutoLoop) return;

    const sequence = ['horn', 'quiet', 'siren', 'unsure', 'quiet'];
    let idx = 0;
    applyScenario(sequence[idx]);

    loopTimerRef.current = window.setInterval(() => {
      idx = (idx + 1) % sequence.length;
      applyScenario(sequence[idx]);
    }, 8000);

    return () => {
      if (loopTimerRef.current) clearInterval(loopTimerRef.current);
    };
  }, [isAutoLoop]);

  const currentSc = SCENARIOS[activeScenario] || SCENARIOS.quiet;

  // Compute animated actor coordinates (lane-locked)
  const currentAutoY = actorProgress === 0 ? 630 : 550;
  const currentAmbY = actorProgress === 0 ? 60 : 170;

  // Format time ago
  const formatAgo = (timestamp: number) => {
    const s = Math.floor((Date.now() - timestamp) / 1000);
    if (s < 5) return 'just now';
    if (s < 60) return `${s}s ago`;
    return `${Math.floor(s / 60)}m ago`;
  };

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: '16px',
        width: '100%',
        maxWidth: '1100px',
        margin: '0 auto',
      }}
    >
      {/* 1. TOP NARRATIVE HEADER (Clean layout - text NEVER overlaps with road canvas) */}
      <div
        className="glass-panel"
        style={{
          padding: '20px 28px',
          background: 'rgba(18, 22, 31, 0.95)',
          borderLeft: `5px solid ${currentSc.badgeColor}`,
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '16px',
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '4px' }}>
            <span
              className="badge"
              style={{
                background: `${currentSc.badgeColor}22`,
                color: currentSc.badgeColor,
                border: `1px solid ${currentSc.badgeColor}55`,
                fontWeight: 700,
              }}
            >
              {currentSc.statusBadge}
            </span>
            <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
              OSAI Top-Down Acoustic Road Scene {isBackendConnected ? '• Live Stream' : '• Standalone Simulator'}
            </span>
          </div>

          <h2
            style={{
              fontSize: 'clamp(1.6rem, 3vw, 2.2rem)',
              fontWeight: 800,
              letterSpacing: '-0.02em',
              color: '#ffffff',
              margin: '2px 0 6px',
            }}
          >
            {currentSc.title}
          </h2>

          <p
            style={{
              fontSize: 'clamp(0.95rem, 1.8vw, 1.15rem)',
              color: '#cbd5e1',
              margin: 0,
              fontWeight: 500,
            }}
          >
            {subText}
          </p>
        </div>

        {/* Right Info Pill */}
        <div style={{ textAlign: 'right', display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <div
            style={{
              padding: '8px 16px',
              borderRadius: '12px',
              background: 'rgba(255, 255, 255, 0.05)',
              border: '1px solid rgba(255, 255, 255, 0.1)',
            }}
          >
            <div style={{ fontSize: '0.7rem', color: 'var(--text-subtle)', fontFamily: 'var(--font-mono)' }}>
              LOCALIZATION
            </div>
            <div style={{ fontSize: '0.95rem', fontWeight: 700, color: currentSc.badgeColor }}>
              {currentSc.chipSub}
            </div>
          </div>
        </div>
      </div>

      {/* 2. THE TOP-DOWN ROAD SCENE SVG STAGE */}
      <div
        className="glass-panel"
        style={{
          position: 'relative',
          overflow: 'hidden',
          borderRadius: '16px',
          boxShadow: '0 12px 40px rgba(0, 0, 0, 0.6)',
          background: '#CFE3C0',
        }}
      >
        <svg
          viewBox="0 0 1100 680"
          style={{ display: 'block', width: '100%', height: 'auto' }}
          role="img"
          aria-label="Top-down highway road with your car. The vehicle emitting sound is highlighted with radiating ripples."
        >
          <defs>
            {/* Road Asphalt Texture / Gradient */}
            <linearGradient id="roadAsphalt" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#3d424b" />
              <stop offset="50%" stopColor="#4A4F57" />
              <stop offset="100%" stopColor="#3d424b" />
            </linearGradient>

            {/* Grass texture */}
            <linearGradient id="grassGrad" x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor="#CFE3C0" />
              <stop offset="100%" stopColor="#bed6ac" />
            </linearGradient>
          </defs>

          {/* Side Green Shoulder / Landscape */}
          <rect width="1100" height="680" fill="url(#grassGrad)" />

          {/* 3-Lane Asphalt Road (x=250 to 850, width 600) */}
          <rect x="250" width="600" height="680" fill="url(#roadAsphalt)" />

          {/* Solid White Road Shoulder Boundaries */}
          <g stroke="#F3F1EA" strokeWidth="6" strokeLinecap="round">
            <line x1="260" y1="0" x2="260" y2="680" />
            <line x1="840" y1="0" x2="840" y2="680" />
          </g>

          {/* Dashed White Lane Dividers with Road Motion */}
          <g
            stroke="#F3F1EA"
            strokeWidth="6"
            strokeDasharray="48 40"
            style={{ animation: 'road-motion 0.9s linear infinite' }}
          >
            <line x1="450" y1="-88" x2="450" y2="680" />
            <line x1="650" y1="-88" x2="650" y2="680" />
          </g>

          {/* Ambient Traffic Vehicles (Lead Car & Left Truck) */}
          {/* Ambient Lead Car (Red) */}
          <g>
            <rect x="515" y="120" width="70" height="128" rx="28" fill="#C0392B" />
            <rect x="528" y="150" width="44" height="38" rx="12" fill="#E8D5D0" />
            {/* Tail lights */}
            <circle cx="527" cy="242" r="4" fill="#ff4d4d" />
            <circle cx="573" cy="242" r="4" fill="#ff4d4d" />
          </g>

          {/* Ambient Truck (Left Lane ahead) */}
          <g>
            <rect x="305" y="60" width="90" height="210" rx="16" fill="#717a86" />
            <rect x="315" y="72" width="70" height="56" rx="10" fill="#a4adb8" />
          </g>

          {/* YOUR CAR (Center Lane at x=515, y=365) */}
          <g>
            {/* Gentle vehicle shadow */}
            <rect x="510" y="362" width="80" height="140" rx="30" fill="rgba(0,0,0,0.25)" />
            {/* Chassis */}
            <rect x="515" y="365" width="70" height="132" rx="28" fill="#1E2A44" stroke="#00f0ff" strokeWidth="2" />
            {/* Windshield */}
            <rect x="528" y="395" width="44" height="40" rx="12" fill="#CFE3C0" />
            {/* Driver "You" Label */}
            <text x="550" y="473" fontSize="18" fontWeight="800" fill="#ffffff" textAnchor="middle" fontFamily="var(--font-hud)">
              YOU
            </text>
            {/* Front Headlights Beam */}
            <path d="M 520 365 L 490 280 L 550 280 Z" fill="rgba(255,255,255,0.08)" />
            <path d="M 580 365 L 550 280 L 610 280 Z" fill="rgba(255,255,255,0.08)" />
          </g>

          {/* UNCERTAIN LOUD SOUND (Center Lane above your car) */}
          {activeScenario === 'unsure' && (
            <g transform="translate(550, 410)" style={{ pointerEvents: 'none' }}>
              <circle cx="0" cy="0" r="60" stroke="#EAB308" strokeWidth="6" className="acoustic-ripple-circle ripple-1" />
              <circle cx="0" cy="0" r="60" stroke="#EAB308" strokeWidth="6" className="acoustic-ripple-circle ripple-2" />
              <circle cx="0" cy="0" r="60" stroke="#EAB308" strokeWidth="6" className="acoustic-ripple-circle ripple-3" />
              <text
                x="0"
                y="-65"
                fontSize="64"
                fontWeight="900"
                fill="#EAB308"
                textAnchor="middle"
                style={{ animation: 'bounce-pulse 1.2s ease-in-out infinite' }}
              >
                ?
              </text>
            </g>
          )}

          {/* ACTOR 1: AUTO RICKSHAW + HORN RIPPLES (Strictly locked to Left Lane x=350) */}
          <g
            transform={`translate(350, ${currentAutoY})`}
            style={{
              opacity: activeScenario === 'horn' ? 1 : 0,
              transition: 'transform 1.4s cubic-bezier(0.2, 0.8, 0.2, 1), opacity 0.4s ease',
              pointerEvents: 'none',
            }}
          >
            {/* Horn Acoustic Waves (Orange, strictly centered at auto rickshaw 0, 0) */}
            {activeScenario === 'horn' && (
              <g>
                <circle cx="0" cy="0" r="65" stroke="#FF8A3D" strokeWidth="6" className="acoustic-ripple-circle ripple-1" />
                <circle cx="0" cy="0" r="65" stroke="#FF8A3D" strokeWidth="6" className="acoustic-ripple-circle ripple-2" />
                <circle cx="0" cy="0" r="65" stroke="#FF8A3D" strokeWidth="6" className="acoustic-ripple-circle ripple-3" />
              </g>
            )}

            {/* Auto Rickshaw Body */}
            <rect x="-32" y="-46" width="64" height="92" rx="22" fill="#F2C230" stroke="#1D1B18" strokeWidth="2" />
            <rect x="-24" y="-41" width="48" height="34" rx="10" fill="#2F7D4F" />
            <circle cx="0" cy="-44" r="5" fill="#ffffff" />
          </g>

          {/* ACTOR 2: AMBULANCE + SIREN RIPPLES (Strictly locked to Right Lane x=750) */}
          <g
            transform={`translate(750, ${currentAmbY})`}
            style={{
              opacity: activeScenario === 'siren' ? 1 : 0,
              transition: 'transform 1.4s cubic-bezier(0.2, 0.8, 0.2, 1), opacity 0.4s ease',
              pointerEvents: 'none',
            }}
          >
            {/* Siren Emergency Waves (Red, strictly centered at ambulance 0, 0) */}
            {activeScenario === 'siren' && (
              <g>
                <circle cx="0" cy="0" r="65" stroke="#E03131" strokeWidth="7" className="acoustic-ripple-circle ripple-fast-1" />
                <circle cx="0" cy="0" r="65" stroke="#E03131" strokeWidth="7" className="acoustic-ripple-circle ripple-fast-2" />
                <circle cx="0" cy="0" r="65" stroke="#E03131" strokeWidth="7" className="acoustic-ripple-circle ripple-fast-3" />
              </g>
            )}

            {/* Ambulance Body */}
            <rect x="-35" y="-65" width="70" height="130" rx="22" fill="#F7F7F4" stroke="#1D1B18" strokeWidth="2" />
            <rect x="-35" y="-8" width="70" height="16" fill="#E03131" />
            <rect x="-10" y="16" width="20" height="6" fill="#E03131" rx="2" />
            <rect x="-3" y="9" width="6" height="20" fill="#E03131" rx="2" />
            <circle cx="-18" cy="-50" r="8" fill="#E03131" className="lamp-red" />
            <circle cx="18" cy="-50" r="8" fill="#2F6BE0" className="lamp-blue" />
          </g>

          {/* DYNAMIC CALLOUT CHIPS (Strictly shoulder-bound, never crossing lanes) */}
          {activeScenario === 'horn' && (
            <g
              transform={`translate(25, ${Math.max(160, currentAutoY - 40)})`}
              style={{
                transition: 'transform 1.2s cubic-bezier(0.2, 0.8, 0.2, 1), opacity 0.4s',
                opacity: 1,
              }}
            >
              <rect
                width="235"
                height="82"
                rx="16"
                fill="#ffffff"
                stroke="#FF8A3D"
                strokeWidth="2.5"
                filter="drop-shadow(0 8px 16px rgba(0,0,0,0.25))"
              />
              <text x="18" y="34" fontSize="22" fontWeight="800" fill="#1D1B18" fontFamily="var(--font-hud)">
                Vehicle honking
              </text>
              <text x="18" y="62" fontSize="16" fontWeight="600" fill="#5E5850" fontFamily="var(--font-hud)">
                Behind you, left lane
              </text>
            </g>
          )}

          {activeScenario === 'siren' && (
            <g
              transform={`translate(840, ${Math.max(160, currentAmbY - 20)})`}
              style={{
                transition: 'transform 1.2s cubic-bezier(0.2, 0.8, 0.2, 1), opacity 0.4s',
                opacity: 1,
              }}
            >
              <rect
                width="235"
                height="82"
                rx="16"
                fill="#ffffff"
                stroke="#E03131"
                strokeWidth="2.5"
                filter="drop-shadow(0 8px 16px rgba(0,0,0,0.25))"
              />
              <text x="18" y="34" fontSize="22" fontWeight="800" fill="#1D1B18" fontFamily="var(--font-hud)">
                Ambulance siren
              </text>
              <text x="18" y="62" fontSize="16" fontWeight="600" fill="#5E5850" fontFamily="var(--font-hud)">
                Ahead, right lane
              </text>
            </g>
          )}

          {/* BOTTOM RIGHT RECENT HISTORY OVERLAY (Safe bottom right corner zone) */}
          <g transform="translate(860, 600)">
            <rect x="-15" y="-20" width="235" height="75" rx="12" fill="rgba(255, 255, 255, 0.92)" stroke="rgba(0, 0, 0, 0.1)" />
            <text x="0" y="2" fontSize="14" fontWeight="700" fill="#3F4A3A" fontFamily="var(--font-mono)">
              EARLIER DETECTIONS:
            </text>
            {historyItems.length === 0 ? (
              <text x="0" y="24" fontSize="13" fill="#64748b" fontFamily="var(--font-hud)">
                Nothing yet · Road calm
              </text>
            ) : (
              historyItems.slice(0, 2).map((item, i) => (
                <text key={i} x="0" y={24 + i * 20} fontSize="13.5" fontWeight="600" fill="#1e293b" fontFamily="var(--font-hud)">
                  • {item.label} · {formatAgo(item.time)}
                </text>
              ))
            )}
          </g>
        </svg>
      </div>

      {/* 3. SIMULATION CONTROLS BAR (Dedicated clean bar below canvas - zero text overlap) */}
      <div
        className="glass-panel"
        style={{
          padding: '16px 24px',
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '12px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
          <span style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--text-muted)' }}>
            TRY SCENARIO:
          </span>

          <button
            onClick={() => {
              applyScenario('horn');
              if (onTriggerPreset) onTriggerPreset('horn_front_left');
            }}
            style={{
              padding: '8px 16px',
              borderRadius: '8px',
              border: `1.5px solid ${activeScenario === 'horn' ? '#FF8A3D' : 'rgba(255,255,255,0.15)'}`,
              background: activeScenario === 'horn' ? 'rgba(255, 138, 61, 0.2)' : 'rgba(255,255,255,0.05)',
              color: activeScenario === 'horn' ? '#ff9d5c' : '#ffffff',
              fontWeight: 600,
              fontSize: '0.85rem',
            }}
          >
            🚨 Horn, behind left
          </button>

          <button
            onClick={() => {
              applyScenario('siren');
              if (onTriggerPreset) onTriggerPreset('siren_front_right');
            }}
            style={{
              padding: '8px 16px',
              borderRadius: '8px',
              border: `1.5px solid ${activeScenario === 'siren' ? '#E03131' : 'rgba(255,255,255,0.15)'}`,
              background: activeScenario === 'siren' ? 'rgba(224, 49, 49, 0.2)' : 'rgba(255,255,255,0.05)',
              color: activeScenario === 'siren' ? '#ff6b6b' : '#ffffff',
              fontWeight: 600,
              fontSize: '0.85rem',
            }}
          >
            🚑 Siren, ahead right
          </button>

          <button
            onClick={() => {
              applyScenario('unsure');
              if (onTriggerPreset) onTriggerPreset('uncertain_classification');
            }}
            style={{
              padding: '8px 16px',
              borderRadius: '8px',
              border: `1.5px solid ${activeScenario === 'unsure' ? '#EAB308' : 'rgba(255,255,255,0.15)'}`,
              background: activeScenario === 'unsure' ? 'rgba(234, 179, 8, 0.2)' : 'rgba(255,255,255,0.05)',
              color: activeScenario === 'unsure' ? '#facc15' : '#ffffff',
              fontWeight: 600,
              fontSize: '0.85rem',
            }}
          >
            ❓ Unsure sound
          </button>

          <button
            onClick={() => {
              applyScenario('quiet');
              if (onTriggerPreset) onTriggerPreset('non_horn_sound');
            }}
            style={{
              padding: '8px 16px',
              borderRadius: '8px',
              border: `1.5px solid ${activeScenario === 'quiet' ? '#10b981' : 'rgba(255,255,255,0.15)'}`,
              background: activeScenario === 'quiet' ? 'rgba(16, 185, 129, 0.2)' : 'rgba(255,255,255,0.05)',
              color: activeScenario === 'quiet' ? '#34d399' : '#ffffff',
              fontWeight: 600,
              fontSize: '0.85rem',
            }}
          >
            🌿 All quiet
          </button>
        </div>

        {/* Demo loop toggle */}
        <label
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            fontSize: '0.85rem',
            fontWeight: 600,
            color: 'var(--text-main)',
            cursor: 'pointer',
          }}
        >
          <input
            type="checkbox"
            checked={isAutoLoop}
            onChange={(e) => setIsAutoLoop(e.target.checked)}
            style={{ accentColor: 'var(--accent-cyan)', width: 16, height: 16 }}
          />
          {isAutoLoop ? <Pause size={14} color="#00f0ff" /> : <Play size={14} color="#00f0ff" />}
          Play continuous demo loop
        </label>
      </div>

      {/* Note about camera + mic array fusion */}
      <div style={{ fontSize: '0.72rem', color: 'var(--text-subtle)', padding: '0 4px', textAlign: 'center' }}>
        Note: Directional acoustic sensing isolates sound class (Horn, Siren) and spatial bearing; specific vehicle identification would require camera-vision fusion.
      </div>

      <style>{`
        @keyframes road-motion {
          to { stroke-dashoffset: -88; }
        }
        .acoustic-ripple-circle {
          fill: none;
          transform-box: fill-box;
          transform-origin: center;
          pointer-events: none;
        }
        .ripple-1 {
          animation: acoustic-ripple 2.1s ease-out infinite;
        }
        .ripple-2 {
          animation: acoustic-ripple 2.1s ease-out infinite 0.7s;
        }
        .ripple-3 {
          animation: acoustic-ripple 2.1s ease-out infinite 1.4s;
        }
        .ripple-fast-1 {
          animation: acoustic-ripple 1.2s ease-out infinite;
        }
        .ripple-fast-2 {
          animation: acoustic-ripple 1.2s ease-out infinite 0.4s;
        }
        .ripple-fast-3 {
          animation: acoustic-ripple 1.2s ease-out infinite 0.8s;
        }
        @keyframes acoustic-ripple {
          from {
            transform: scale(0.35);
            opacity: 0.95;
          }
          to {
            transform: scale(2.4);
            opacity: 0;
          }
        }
        @keyframes bounce-pulse {
          0%, 100% { transform: translateY(0); opacity: 0.9; }
          50% { transform: translateY(-8px); opacity: 1; }
        }
        .lamp-red {
          animation: strobe-red 0.5s steps(1) infinite;
        }
        .lamp-blue {
          animation: strobe-blue 0.5s steps(1) infinite reverse;
        }
        @keyframes strobe-red {
          50% { opacity: 0.15; }
        }
        @keyframes strobe-blue {
          50% { opacity: 0.15; }
        }
      `}</style>
    </div>
  );
};
