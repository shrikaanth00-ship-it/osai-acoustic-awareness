import React from 'react';
import type { Direction, SoundClass, AlertState } from '../types';
import { Navigation, HelpCircle } from 'lucide-react';

interface RadarHUDProps {
  currentDirection: Direction;
  soundClass: SoundClass;
  alertState: AlertState;
  directionConfidence: number | null;
}

type HardwareSector = 'left' | 'front' | 'right';

function toHardwareSector(dir: Direction): HardwareSector | 'unknown' {
  if (dir === 'left' || dir === 'front_left') return 'left';
  if (dir === 'right' || dir === 'front_right') return 'right';
  if (dir === 'front') return 'front';
  return 'unknown';
}

const SECTORS: {
  key: HardwareSector;
  label: string;
  arcPath: string;
  labelX: number;
  labelY: number;
}[] = [
  {
    key: 'left',
    label: 'LEFT',
    // 180° to 120° wedge (center 160, 175, outer R=135, inner R=52)
    arcPath: 'M 25 175 A 135 135 0 0 1 92.5 58.1 L 134 130 A 52 52 0 0 0 108 175 Z',
    labelX: 74,
    labelY: 126,
  },
  {
    key: 'front',
    label: 'FRONT',
    // 120° to 60° wedge
    arcPath: 'M 92.5 58.1 A 135 135 0 0 1 227.5 58.1 L 186 130 A 52 52 0 0 0 134 130 Z',
    labelX: 160,
    labelY: 78,
  },
  {
    key: 'right',
    label: 'RIGHT',
    // 60° to 0° wedge
    arcPath: 'M 227.5 58.1 A 135 135 0 0 1 295 175 L 212 175 A 52 52 0 0 0 186 130 Z',
    labelX: 246,
    labelY: 126,
  },
];

export const RadarHUD: React.FC<RadarHUDProps> = ({
  currentDirection,
  soundClass,
  alertState,
  directionConfidence,
}) => {
  const sector = toHardwareSector(currentDirection);
  const isHorn = soundClass === 'horn';
  const isAlertActive = alertState === 'active' && isHorn;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', width: '100%' }}>
      <svg
        width="320"
        height="210"
        viewBox="0 0 320 210"
        style={{ overflow: 'visible', maxWidth: '100%' }}
        role="img"
        aria-label="180 degree Left Front Right directional radar"
      >
        <defs>
          <radialGradient id="semiGridGrad" cx="50%" cy="88%" r="75%">
            <stop offset="0%" stopColor="#00f0ff" stopOpacity="0.12" />
            <stop offset="75%" stopColor="#00f0ff" stopOpacity="0.03" />
            <stop offset="100%" stopColor="#000000" stopOpacity="0.35" />
          </radialGradient>
        </defs>

        {/* Semi-circular background rings */}
        <path
          d="M 25 175 A 135 135 0 0 1 295 175 Z"
          fill="url(#semiGridGrad)"
          stroke="rgba(0, 240, 255, 0.25)"
          strokeWidth="1.5"
        />
        <path
          d="M 65 175 A 95 95 0 0 1 255 175"
          fill="none"
          stroke="rgba(0, 240, 255, 0.14)"
          strokeWidth="1"
          strokeDasharray="4 4"
        />

        {/* 3 Real Hardware Sectors: LEFT, FRONT, RIGHT */}
        {SECTORS.map((sec) => {
          const isActive = sector === sec.key;
          let fillColor = 'rgba(255, 255, 255, 0.03)';
          let strokeColor = 'rgba(0, 240, 255, 0.16)';

          if (isActive) {
            if (isAlertActive) {
              fillColor = 'rgba(255, 51, 75, 0.38)';
              strokeColor = '#ff334b';
            } else {
              fillColor = 'rgba(0, 240, 255, 0.24)';
              strokeColor = '#00f0ff';
            }
          }

          return (
            <g key={sec.key}>
              <path
                d={sec.arcPath}
                fill={fillColor}
                stroke={strokeColor}
                strokeWidth={isActive ? 2.5 : 1}
                className={isActive && isAlertActive ? 'radar-sector-active' : ''}
                style={{ transition: 'all 0.25s ease' }}
              />
              <text
                x={sec.labelX}
                y={sec.labelY}
                textAnchor="middle"
                dominantBaseline="middle"
                style={{
                  fontSize: '12px',
                  fontWeight: 800,
                  letterSpacing: '0.08em',
                  fontFamily: 'var(--font-mono)',
                  fill: isActive ? (isAlertActive ? '#ffffff' : '#00f0ff') : 'rgba(255,255,255,0.45)',
                  transition: 'fill 0.25s ease',
                }}
              >
                {sec.label}
              </text>
            </g>
          );
        })}

        {/* ESP32-S3 2-Mic Array Bar at Center Base */}
        <rect
          x="118"
          y="164"
          width="84"
          height="22"
          rx="6"
          fill="#161b22"
          stroke={isAlertActive ? '#ff334b' : '#00f0ff'}
          strokeWidth="1.8"
        />
        <circle cx="130" cy="175" r="4" fill={sector === 'left' && isAlertActive ? '#ff334b' : '#00f0ff'} />
        <circle cx="190" cy="175" r="4" fill={sector === 'right' && isAlertActive ? '#ff334b' : '#00f0ff'} />
        <text
          x="160"
          y="175"
          textAnchor="middle"
          dominantBaseline="middle"
          style={{
            fontSize: '8.5px',
            fontWeight: 700,
            fontFamily: 'var(--font-mono)',
            fill: '#cbd5e1',
          }}
        >
          2-MIC
        </text>
        <text
          x="160"
          y="200"
          textAnchor="middle"
          style={{
            fontSize: '9.5px',
            fontFamily: 'var(--font-mono)',
            fill: 'rgba(148, 163, 184, 0.75)',
          }}
        >
          180° FRONT ARC (GPIO 4 LEFT · GPIO 5 RIGHT)
        </text>
      </svg>

      {/* Direction Telemetry Badge */}
      <div style={{ marginTop: '12px', textAlign: 'center' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px' }}>
          {sector === 'unknown' ? (
            <span className="badge badge-sim">
              <HelpCircle size={13} /> DIRECTION: STANDBY
            </span>
          ) : (
            <span className={`badge ${isAlertActive ? 'badge-alert' : 'badge-sim'}`}>
              <Navigation size={13} style={{ transform: 'rotate(45deg)' }} />
              DIRECTION: {sector.toUpperCase()}
            </span>
          )}
        </div>

        <div
          style={{
            marginTop: '6px',
            fontSize: '0.72rem',
            fontFamily: 'var(--font-mono)',
            color: 'var(--text-muted)',
          }}
        >
          {directionConfidence !== null && sector !== 'unknown' ? (
            <>
              ESP32-S3 L/R Match:{' '}
              <strong style={{ color: 'var(--text-main)' }}>
                {(directionConfidence * 100).toFixed(0)}%
              </strong>
            </>
          ) : (
            <span>Play a horn near the Left, Middle, or Right red mic</span>
          )}
        </div>
      </div>
    </div>
  );
};
