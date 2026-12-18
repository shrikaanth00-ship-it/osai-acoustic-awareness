import React, { useState, useEffect, useRef } from 'react';
import type { AcousticEvent, Direction, Proximity } from '../types';
import { Vibrate } from 'lucide-react';

interface RoadSceneHUDProps {
  currentEvent: AcousticEvent | null;
  isBackendConnected?: boolean;
  isHardwareConnected?: boolean;
}

type HardwareScene = 'quiet' | 'horn_left' | 'horn_rear' | 'horn_right' | 'horn_unknown';

interface SceneConfig {
  key: HardwareScene;
  title: string;
  sub: string;
  chipTop: string;
  chipSub: string;
  statusBadge: string;
  badgeColor: string;
  carX: number | null;
  carY: number | null;
  calloutX: number;
  calloutY: number;
  isHorn: boolean;
}

const SCENES: Record<HardwareScene, SceneConfig> = {
  quiet: {
    key: 'quiet',
    title: 'All quiet',
    sub: 'Listening for car horns via YAMNet AI + ESP32-S3 microphones.',
    chipTop: 'Road clear',
    chipSub: 'STANDBY',
    statusBadge: 'CLEAR',
    badgeColor: '#10b981',
    carX: null,
    carY: null,
    calloutX: 25,
    calloutY: 200,
    isHorn: false,
  },
  horn_left: {
    key: 'horn_left',
    title: 'Car horn on your left',
    sub: 'Detected by YAMNet AI · Left red mic (GPIO 4) stronger · Haptic motor buzzing.',
    chipTop: 'Car horn',
    chipSub: 'LEFT SIDE',
    statusBadge: 'HORN · LEFT',
    badgeColor: '#ff4d64',
    carX: 350,
    carY: 260,
    calloutX: 25,
    calloutY: 220,
    isHorn: true,
  },
  horn_rear: {
    key: 'horn_rear',
    title: 'Car horn behind you',
    sub: 'Detected by YAMNet AI · Balanced on Left & Right mics · Haptic motor buzzing.',
    chipTop: 'Car horn',
    chipSub: 'REAR / BEHIND',
    statusBadge: 'HORN · REAR',
    badgeColor: '#ff4d64',
    carX: 550,
    carY: 495,
    calloutX: 835,
    calloutY: 425,
    isHorn: true,
  },
  horn_right: {
    key: 'horn_right',
    title: 'Car horn on your right',
    sub: 'Detected by YAMNet AI · Right red mic (GPIO 5) stronger · Haptic motor buzzing.',
    chipTop: 'Car horn',
    chipSub: 'RIGHT SIDE',
    statusBadge: 'HORN · RIGHT',
    badgeColor: '#ff4d64',
    carX: 750,
    carY: 260,
    calloutX: 835,
    calloutY: 220,
    isHorn: true,
  },
  horn_unknown: {
    key: 'horn_unknown',
    title: 'Car horn detected',
    sub: 'Detected by YAMNet AI · Direction unlocalized (play closer to Left or Right mic) · Haptic motor buzzing.',
    chipTop: 'Car horn',
    chipSub: 'UNLOCALIZED',
    statusBadge: 'HORN DETECTED',
    badgeColor: '#f59e0b',
    carX: null,
    carY: null,
    calloutX: 25,
    calloutY: 200,
    isHorn: true,
  },
};

function mapDirectionToScene(dir: Direction): HardwareScene {
  if (dir === 'left' || dir === 'front_left' || dir === 'rear_left') return 'horn_left';
  if (dir === 'right' || dir === 'front_right' || dir === 'rear_right') return 'horn_right';
  if (dir === 'rear' || dir === 'front') return 'horn_rear';
  return 'horn_unknown';
}

const PROXIMITY_META: Record<
  Proximity,
  { label: string; color: string; sideY: number; rearY: number }
> = {
  near: { label: 'NEAR', color: '#ff4d64', sideY: 310, rearY: 435 },
  medium: { label: 'MEDIUM', color: '#f59e0b', sideY: 390, rearY: 495 },
  far: { label: 'FAR', color: '#38bdf8', sideY: 475, rearY: 555 },
  unknown: { label: '—', color: '#94a3b8', sideY: 375, rearY: 495 },
};

export const RoadSceneHUD: React.FC<RoadSceneHUDProps> = ({
  currentEvent,
  isBackendConnected = true,
  isHardwareConnected = false,
}) => {
  const [activeScene, setActiveScene] = useState<HardwareScene>('quiet');
  const [lastConfidence, setLastConfidence] = useState<number | null>(null);
  const [lastProximity, setLastProximity] = useState<Proximity>('unknown');
  const [lastDbFs, setLastDbFs] = useState<number | null>(null);
  const [historyItems, setHistoryItems] = useState<{ label: string; time: number }[]>([]);
  const clearTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (!currentEvent) return;
    if (clearTimerRef.current) clearTimeout(clearTimerRef.current);

    if (currentEvent.sound_class === 'horn' && currentEvent.alert_state === 'active') {
      const nextScene = mapDirectionToScene(currentEvent.direction);
      const nextProx: Proximity = currentEvent.proximity ?? 'unknown';
      setActiveScene(nextScene);
      setLastConfidence(currentEvent.confidence);
      setLastProximity(nextProx);
      setLastDbFs(typeof currentEvent.db_fs === 'number' ? currentEvent.db_fs : null);
      const proxTag = nextProx !== 'unknown' ? ` · ${PROXIMITY_META[nextProx].label}` : '';
      setHistoryItems((prev) => [
        { label: `${SCENES[nextScene].statusBadge}${proxTag}`, time: Date.now() },
        ...prev.slice(0, 2),
      ]);

      // Return smoothly to calm road if no new horn arrives for 3.5 seconds
      clearTimerRef.current = window.setTimeout(() => {
        setActiveScene('quiet');
        setLastConfidence(null);
        setLastProximity('unknown');
        setLastDbFs(null);
      }, 3500);
    } else {
      setActiveScene('quiet');
      setLastConfidence(null);
      setLastProximity('unknown');
      setLastDbFs(null);
    }

    return () => {
      if (clearTimerRef.current) clearTimeout(clearTimerRef.current);
    };
  }, [currentEvent]);

  const sc = SCENES[activeScene];
  const proxMeta = PROXIMITY_META[lastProximity];
  const dynamicCarY =
    sc.carY === null
      ? null
      : activeScene === 'horn_rear'
      ? proxMeta.rearY
      : proxMeta.sideY;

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
      }}
    >
      {/* 1. TOP NARRATIVE STATUS BAR */}
      <div
        className="glass-panel"
        style={{
          padding: '20px 28px',
          background: 'rgba(18, 22, 31, 0.95)',
          borderLeft: `5px solid ${sc.badgeColor}`,
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '16px',
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '4px', flexWrap: 'wrap' }}>
            <span
              className="badge"
              style={{
                background: `${sc.badgeColor}22`,
                color: sc.badgeColor,
                border: `1px solid ${sc.badgeColor}55`,
                fontWeight: 700,
              }}
            >
              {sc.statusBadge}
            </span>
            {sc.isHorn && isHardwareConnected && (
              <span className="badge badge-alert" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                <Vibrate size={12} /> HAPTIC BUZZING (GPIO 17)
              </span>
            )}
            <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
              {!isBackendConnected
                ? 'Backend Offline'
                : isHardwareConnected
                ? 'ESP32-S3 Live Hardware'
                : 'ESP32-S3 Disconnected (Laptop Mic Only)'}
              {lastConfidence !== null ? ` • AI Score ${(lastConfidence * 100).toFixed(0)}%` : ''}
            </span>
          </div>

          <h2
            style={{
              fontSize: 'clamp(1.5rem, 2.8vw, 2.1rem)',
              fontWeight: 800,
              letterSpacing: '-0.02em',
              color: '#ffffff',
              margin: '2px 0 6px',
            }}
          >
            {sc.title}
          </h2>

          <p
            style={{
              fontSize: 'clamp(0.9rem, 1.5vw, 1.05rem)',
              color: '#cbd5e1',
              margin: 0,
              fontWeight: 500,
            }}
          >
            {sc.sub}
          </p>
        </div>

        {/* Right Info Pills (Direction + Loudness-Based Proximity) */}
        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
          <div
            style={{
              padding: '10px 16px',
              borderRadius: '12px',
              background: 'rgba(255, 255, 255, 0.05)',
              border: '1px solid rgba(255, 255, 255, 0.1)',
              textAlign: 'right',
            }}
          >
            <div style={{ fontSize: '0.66rem', color: 'var(--text-subtle)', fontFamily: 'var(--font-mono)' }}>
              2-MIC DIRECTION (L / REAR / R)
            </div>
            <div style={{ fontSize: '1.05rem', fontWeight: 800, color: sc.badgeColor, marginTop: 2 }}>
              {sc.chipSub}
            </div>
          </div>

          <div
            style={{
              padding: '10px 16px',
              borderRadius: '12px',
              background: lastProximity !== 'unknown' ? `${proxMeta.color}16` : 'rgba(255, 255, 255, 0.05)',
              border:
                lastProximity !== 'unknown'
                  ? `1px solid ${proxMeta.color}55`
                  : '1px solid rgba(255, 255, 255, 0.1)',
              textAlign: 'right',
              minWidth: '150px',
            }}
          >
            <div style={{ fontSize: '0.66rem', color: 'var(--text-subtle)', fontFamily: 'var(--font-mono)' }}>
              EST. PROXIMITY (SPL)
            </div>
            <div style={{ fontSize: '1.05rem', fontWeight: 800, color: proxMeta.color, marginTop: 2 }}>
              {proxMeta.label}
              {lastDbFs !== null && (
                <span style={{ fontSize: '0.72rem', fontWeight: 600, marginLeft: 6, opacity: 0.85, fontFamily: 'var(--font-mono)' }}>
                  {lastDbFs.toFixed(0)} dBFS
                </span>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* 2. TOP-DOWN ANIMATED 3-LANE ROAD SCENE (LEFT · FRONT · RIGHT ONLY) */}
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
          viewBox="0 0 1100 620"
          style={{ display: 'block', width: '100%', height: 'auto' }}
          role="img"
          aria-label="Top-down 3-lane road showing your car and detected car horns from Left, Rear, or Right."
        >
          <defs>
            <linearGradient id="roadAsphalt" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#3d424b" />
              <stop offset="50%" stopColor="#4A4F57" />
              <stop offset="100%" stopColor="#3d424b" />
            </linearGradient>
            <linearGradient id="grassGrad" x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor="#CFE3C0" />
              <stop offset="100%" stopColor="#bed6ac" />
            </linearGradient>
          </defs>

          {/* Landscape */}
          <rect width="1100" height="620" fill="url(#grassGrad)" />

          {/* 3-Lane Asphalt Road */}
          <rect x="250" width="600" height="620" fill="url(#roadAsphalt)" />

          {/* Solid Road Edges */}
          <g stroke="#F3F1EA" strokeWidth="6" strokeLinecap="round">
            <line x1="260" y1="0" x2="260" y2="620" />
            <line x1="840" y1="0" x2="840" y2="620" />
          </g>

          {/* Animated Dashed Lane Dividers */}
          <g
            stroke="#F3F1EA"
            strokeWidth="6"
            strokeDasharray="48 40"
            style={{ animation: 'road-motion 0.9s linear infinite' }}
          >
            <line x1="450" y1="-88" x2="450" y2="620" />
            <line x1="650" y1="-88" x2="650" y2="620" />
          </g>

          {/* Subtle Lane Labels (LEFT / REAR / RIGHT) */}
          <g fontFamily="var(--font-mono)" fontSize="14" fontWeight="700" textAnchor="middle">
            <text x="350" y="592" fill={activeScene === 'horn_left' ? '#ff6b7a' : 'rgba(255,255,255,0.45)'}>
              LEFT
            </text>
            <text x="550" y="592" fill={activeScene === 'horn_rear' ? '#ff6b7a' : 'rgba(255,255,255,0.45)'}>
              REAR
            </text>
            <text x="750" y="592" fill={activeScene === 'horn_right' ? '#ff6b7a' : 'rgba(255,255,255,0.45)'}>
              RIGHT
            </text>
          </g>

          {/* YOUR CAR (Center Lane, forward at x=515, y=210 so Rear & Blind-Spot zones are clear behind you) */}
          <g>
            {/* Unlocalized horn ripple around YOUR car when direction is unknown */}
            {activeScene === 'horn_unknown' && (
              <g transform="translate(550, 276)" style={{ pointerEvents: 'none' }}>
                <circle cx="0" cy="0" r="65" stroke="#f59e0b" strokeWidth="6" className="acoustic-ripple-circle ripple-1" />
                <circle cx="0" cy="0" r="65" stroke="#f59e0b" strokeWidth="6" className="acoustic-ripple-circle ripple-2" />
                <circle cx="0" cy="0" r="65" stroke="#f59e0b" strokeWidth="6" className="acoustic-ripple-circle ripple-3" />
              </g>
            )}
            <rect x="510" y="207" width="80" height="140" rx="30" fill="rgba(0,0,0,0.25)" />
            <rect
              x="515"
              y="210"
              width="70"
              height="132"
              rx="28"
              fill="#1E2A44"
              stroke={sc.isHorn ? sc.badgeColor : '#00f0ff'}
              strokeWidth="2.5"
            />
            <rect x="528" y="240" width="44" height="40" rx="12" fill="#CFE3C0" />
            <text
              x="550"
              y="318"
              fontSize="18"
              fontWeight="800"
              fill="#ffffff"
              textAnchor="middle"
              fontFamily="var(--font-hud)"
            >
              YOU
            </text>
            {/* Headlight Beams */}
            <path d="M 520 210 L 490 125 L 550 125 Z" fill="rgba(255,255,255,0.08)" />
            <path d="M 580 210 L 550 125 L 610 125 Z" fill="rgba(255,255,255,0.08)" />
          </g>

          {/* DETECTED HONKING CAR (Strictly LEFT, FRONT, or RIGHT — Y shifts with loudness proximity) */}
          {sc.carX !== null && dynamicCarY !== null && (
            <g
              transform={`translate(${sc.carX}, ${dynamicCarY})`}
              style={{
                transition: 'transform 0.45s cubic-bezier(0.2, 0.8, 0.2, 1)',
                pointerEvents: 'none',
              }}
            >
              <circle cx="0" cy="0" r="65" stroke="#ff4d64" strokeWidth="6" className="acoustic-ripple-circle ripple-1" />
              <circle cx="0" cy="0" r="65" stroke="#ff4d64" strokeWidth="6" className="acoustic-ripple-circle ripple-2" />
              <circle cx="0" cy="0" r="65" stroke="#ff4d64" strokeWidth="6" className="acoustic-ripple-circle ripple-3" />

              {/* Honking Vehicle Body */}
              <rect x="-35" y="-64" width="70" height="128" rx="26" fill="#FF8A3D" stroke="#1D1B18" strokeWidth="2.5" />
              <rect x="-22" y="-34" width="44" height="36" rx="10" fill="#FFF3E0" />
              <circle cx="-18" cy="-54" r="5" fill="#ffffff" />
              <circle cx="18" cy="-54" r="5" fill="#ffffff" />
            </g>
          )}

          {/* SHOULDER CALLOUT CHIP WHEN HORN IS LOCALIZED */}
          {sc.carX !== null && (
            <g transform={`translate(${sc.calloutX}, ${sc.calloutY})`}>
              <rect
                width="240"
                height="80"
                rx="14"
                fill="#ffffff"
                stroke="#ff4d64"
                strokeWidth="2.5"
                filter="drop-shadow(0 8px 16px rgba(0,0,0,0.25))"
              />
              <text x="18" y="33" fontSize="21" fontWeight="800" fill="#1D1B18" fontFamily="var(--font-hud)">
                Car horn detected
              </text>
              <text x="18" y="60" fontSize="15" fontWeight="700" fill="#e11d48" fontFamily="var(--font-mono)">
                {sc.chipSub}
                {lastProximity !== 'unknown' ? ` · ${proxMeta.label}` : ''}
              </text>
            </g>
          )}

          {/* TOP RIGHT RECENT DETECTIONS */}
          <g transform="translate(860, 48)">
            <rect x="-15" y="-20" width="235" height="75" rx="12" fill="rgba(255, 255, 255, 0.92)" stroke="rgba(0, 0, 0, 0.1)" />
            <text x="0" y="2" fontSize="13" fontWeight="700" fill="#3F4A3A" fontFamily="var(--font-mono)">
              RECENT HORNS:
            </text>
            {historyItems.length === 0 ? (
              <text x="0" y="24" fontSize="13" fill="#64748b" fontFamily="var(--font-hud)">
                Nothing yet · Road calm
              </text>
            ) : (
              historyItems.slice(0, 2).map((item, i) => (
                <text key={i} x="0" y={24 + i * 20} fontSize="13" fontWeight="600" fill="#1e293b" fontFamily="var(--font-hud)">
                  • {item.label} · {formatAgo(item.time)}
                </text>
              ))
            )}
          </g>
        </svg>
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
          animation: acoustic-ripple 1.8s ease-out infinite;
        }
        .ripple-2 {
          animation: acoustic-ripple 1.8s ease-out infinite 0.6s;
        }
        .ripple-3 {
          animation: acoustic-ripple 1.8s ease-out infinite 1.2s;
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
      `}</style>
    </div>
  );
};
