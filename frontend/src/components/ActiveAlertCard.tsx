import React from 'react';
import type { AcousticEvent, Direction } from '../types';
import { Bell, Volume2, CheckCircle2, Vibrate } from 'lucide-react';

interface ActiveAlertCardProps {
  event: AcousticEvent | null;
}

function formatHardwareDirection(dir: Direction): string {
  if (dir === 'left' || dir === 'front_left') return 'LEFT';
  if (dir === 'right' || dir === 'front_right') return 'RIGHT';
  if (dir === 'front') return 'FRONT';
  return 'UNLOCALIZED';
}

export const ActiveAlertCard: React.FC<ActiveAlertCardProps> = ({ event }) => {
  if (!event) {
    return (
      <div
        className="glass-panel"
        style={{
          padding: '28px',
          textAlign: 'center',
          minHeight: 240,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
        }}
      >
        <Volume2 size={36} color="var(--text-subtle)" style={{ margin: '0 auto 12px' }} />
        <h3 style={{ fontSize: '1.15rem', color: 'var(--text-muted)' }}>Acoustic Monitoring Ready</h3>
        <p style={{ fontSize: '0.84rem', color: 'var(--text-subtle)', marginTop: 6 }}>
          Enable Live Mic below to detect car horns, estimate Left / Front / Right direction, and trigger the ESP32-S3 vibration motor.
        </p>
      </div>
    );
  }

  const isHorn = event.sound_class === 'horn';
  const isAlertActive = event.alert_state === 'active' && isHorn;
  const dirLabel = formatHardwareDirection(event.direction);

  const bannerClass = isAlertActive ? 'badge-alert' : 'badge-cleared';
  const cardBorderColor = isAlertActive ? 'var(--alert-red)' : 'var(--bg-card-border)';
  const glowColor = isAlertActive ? '0 0 25px var(--alert-red-dim)' : 'transparent';

  return (
    <div
      className="glass-panel"
      style={{
        padding: '24px',
        border: `1.5px solid ${cardBorderColor}`,
        boxShadow: glowColor,
        transition: 'all 0.25s ease',
        minHeight: 240,
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
      }}
    >
      {/* Top Meta Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px', flexWrap: 'wrap', gap: 8 }}>
        <span className={`badge ${bannerClass}`}>
          {isAlertActive ? (
            <>
              <Bell size={13} /> CAR HORN DETECTED
            </>
          ) : (
            <>
              <CheckCircle2 size={13} /> CLEAR (NO HORN)
            </>
          )}
        </span>

        <span style={{ fontSize: '0.75rem', fontFamily: 'var(--font-mono)', color: 'var(--text-subtle)' }}>
          {new Date(event.timestamp).toLocaleTimeString()}
        </span>
      </div>

      {/* Main Big Direction Alert Text */}
      <div style={{ marginBottom: '18px' }}>
        <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
          Current Detection
        </div>
        <div
          style={{
            fontSize: '1.85rem',
            fontWeight: 800,
            letterSpacing: '-0.02em',
            color: isAlertActive ? '#ffffff' : 'var(--text-main)',
            textShadow: isAlertActive ? '0 0 15px rgba(255, 255, 255, 0.35)' : 'none',
            marginTop: '4px',
          }}
        >
          {isHorn ? `HORN — ${dirLabel}` : 'AMBIENT — CLEAR'}
        </div>
      </div>

      {/* Metrics Row */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
          gap: '12px',
          background: 'rgba(0, 0, 0, 0.25)',
          padding: '14px',
          borderRadius: '8px',
          border: '1px solid rgba(255, 255, 255, 0.05)',
        }}
      >
        <div>
          <div style={{ fontSize: '0.66rem', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
            HORN SCORE
          </div>
          <div style={{ fontSize: '1.25rem', fontFamily: 'var(--font-mono)', fontWeight: 700, color: 'var(--accent-cyan)' }}>
            {(event.confidence * 100).toFixed(0)}%
          </div>
          <div style={{ fontSize: '0.62rem', color: 'var(--text-subtle)', marginTop: 2 }}>
            YAMNet v2 Exp 2
          </div>
        </div>

        <div>
          <div style={{ fontSize: '0.66rem', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
            DIRECTION
          </div>
          <div style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--text-main)' }}>
            {dirLabel}
          </div>
          <div style={{ fontSize: '0.62rem', color: 'var(--text-subtle)', marginTop: 2 }}>
            2-Mic L / F / R
          </div>
        </div>

        <div>
          <div style={{ fontSize: '0.66rem', fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
            HAPTIC MOTOR
          </div>
          <div
            style={{
              fontSize: '1.05rem',
              fontWeight: 700,
              display: 'flex',
              alignItems: 'center',
              gap: '5px',
              color: isAlertActive ? '#ff4d64' : 'var(--text-muted)',
            }}
          >
            <Vibrate size={15} />
            {isAlertActive ? 'BUZZING' : 'STANDBY'}
          </div>
          <div style={{ fontSize: '0.62rem', color: 'var(--text-subtle)', marginTop: 2 }}>
            ESP32-S3 GPIO 17
          </div>
        </div>
      </div>
    </div>
  );
};
