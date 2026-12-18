import React, { useState, useEffect } from 'react';
import type { AcousticEvent, SystemStatus } from './types';
import { wsClient } from './services/websocket';
import { fetchSystemStatus, fetchEvents } from './services/api';
import { RoadSceneHUD } from './components/RoadSceneHUD';
import { EventHistory } from './components/EventHistory';
import { LiveAudioPanel } from './components/LiveAudioPanel';
import { Radio, Vibrate } from 'lucide-react';

export const App: React.FC = () => {
  const [currentEvent, setCurrentEvent] = useState<AcousticEvent | null>(null);
  const [events, setEvents] = useState<AcousticEvent[]>([]);
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [isBackendConnected, setIsBackendConnected] = useState<boolean>(false);
  const [isHardwareConnected, setIsHardwareConnected] = useState<boolean>(false);

  useEffect(() => {
    fetchSystemStatus()
      .then((status) => {
        setSystemStatus(status);
        setIsBackendConnected(true);
        setIsHardwareConnected(Boolean(status.hardware_connected));
      })
      .catch(() => {
        setIsBackendConnected(false);
        setIsHardwareConnected(false);
      });

    fetchEvents()
      .then((evts) => {
        setEvents(evts);
        if (evts.length > 0) setCurrentEvent(evts[0]);
      })
      .catch(() => {
        // Clean empty state when backend is offline
      });

    wsClient.connect();

    const unsubStatus = wsClient.onStatusChange((connected) => {
      setIsBackendConnected(connected);
      if (!connected) setIsHardwareConnected(false);
    });

    const unsubMsg = wsClient.onMessage((msg) => {
      if (msg.type === 'SNAPSHOT') {
        if (msg.status) {
          setSystemStatus(msg.status);
          setIsHardwareConnected(Boolean(msg.status.hardware_connected));
        }
        if (msg.recent_events && msg.recent_events.length > 0) {
          setEvents(msg.recent_events);
          setCurrentEvent(msg.recent_events[msg.recent_events.length - 1]);
        }
      } else if (msg.type === 'HARDWARE_STATUS') {
        setIsHardwareConnected(Boolean(msg.hardware_connected));
      } else if (msg.type === 'EVENT' && msg.event) {
        const ev = msg.event;
        setCurrentEvent(ev);
        setEvents((prev) => [ev, ...prev.filter((item) => item.event_id !== ev.event_id)]);
      }
    });

    return () => {
      unsubStatus();
      unsubMsg();
      wsClient.disconnect();
    };
  }, []);

  return (
    <div
      style={{
        maxWidth: '1160px',
        margin: '0 auto',
        padding: '24px 20px',
        minHeight: '100vh',
        display: 'flex',
        flexDirection: 'column',
        gap: '20px',
      }}
    >
      {/* Top Header */}
      <header
        className="glass-panel"
        style={{
          padding: '16px 24px',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '12px',
          borderBottom: '2px solid rgba(0, 240, 255, 0.3)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
          <div
            style={{
              width: 44,
              height: 44,
              borderRadius: '10px',
              background: 'linear-gradient(135deg, rgba(0, 240, 255, 0.2), rgba(0, 0, 0, 0.6))',
              border: '1px solid var(--accent-cyan)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: '0 0 15px var(--accent-cyan-glow)',
            }}
          >
            <Radio size={22} color="var(--accent-cyan)" />
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <h1 style={{ fontSize: '1.45rem', fontWeight: 800, letterSpacing: '-0.02em', color: '#fff' }}>
                OSAI
              </h1>
              <span className="badge badge-sim" style={{ fontSize: '0.62rem' }}>
                HARDWARE PROTOTYPE
              </span>
              <span
                className="badge"
                style={{ background: 'rgba(255, 255, 255, 0.05)', color: 'var(--text-muted)' }}
              >
                <Vibrate size={12} /> VISUAL + HAPTIC
              </span>
            </div>
            <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 2 }}>
              Real-Time Car Horn Detection, Left / Rear / Right Direction & ESP32-S3 Vibration Alert
            </p>
          </div>
        </div>

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            padding: '6px 14px',
            borderRadius: '9999px',
            background: !isBackendConnected
              ? 'rgba(239, 68, 68, 0.15)'
              : isHardwareConnected
              ? 'rgba(16, 185, 129, 0.14)'
              : 'rgba(245, 158, 11, 0.16)',
            border: !isBackendConnected
              ? '1px solid rgba(239, 68, 68, 0.4)'
              : isHardwareConnected
              ? '1px solid rgba(16, 185, 129, 0.35)'
              : '1px solid rgba(245, 158, 11, 0.4)',
          }}
        >
          <span
            style={{
              width: 8,
              height: 8,
              borderRadius: '50%',
              background: !isBackendConnected ? '#ef4444' : isHardwareConnected ? '#10b981' : '#f59e0b',
              boxShadow: !isBackendConnected
                ? '0 0 8px #ef4444'
                : isHardwareConnected
                ? '0 0 8px #10b981'
                : '0 0 8px #f59e0b',
            }}
          />
          <span style={{ fontSize: '0.72rem', fontFamily: 'var(--font-mono)', fontWeight: 700 }}>
            {!isBackendConnected
              ? 'BACKEND OFFLINE'
              : isHardwareConnected
              ? 'ESP32-S3 CONNECTED'
              : 'ESP32-S3 DISCONNECTED'}
          </span>
        </div>
      </header>

      {/* Animated Road Scene HUD (Anchored to Real Left / Front / Right Car Horns Only) */}
      <RoadSceneHUD
        currentEvent={currentEvent}
        isBackendConnected={isBackendConnected}
        isHardwareConnected={isHardwareConnected}
      />

      {/* Live AI Audio Panel (Browser Mic + WAV Clip Tester) */}
      <LiveAudioPanel
        isBackendConnected={isBackendConnected}
        classifierAvailable={Boolean(systemStatus?.classifier_available)}
        classifierModel={systemStatus?.classifier_model}
        classifierThreshold={systemStatus?.classifier_threshold ?? undefined}
        classifierDefaultThreshold={systemStatus?.classifier_default_threshold ?? undefined}
      />

      {/* Recent Event History */}
      <EventHistory events={events} onSelectEvent={(ev) => setCurrentEvent(ev)} />

      {/* Footer */}
      <footer
        style={{
          marginTop: 'auto',
          padding: '14px 0',
          textAlign: 'center',
          fontSize: '0.72rem',
          color: 'var(--text-subtle)',
          fontFamily: 'var(--font-mono)',
          borderTop: '1px solid rgba(255, 255, 255, 0.05)',
        }}
      >
        OSAI Bench Prototype • YAMNet Horn Classifier (v2 Exp 2) • ESP32-S3 2-Mic L/Rear/R Direction & Haptic Motor • Not Road-Ready
      </footer>
    </div>
  );
};

export default App;
