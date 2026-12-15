# OSAI — ESP32-S3 USB Stereo Analog Mic + Directional Haptics Wiring Guide

## 1. Pinout Table

| Component | Pin | ESP32-S3 Pin | Notes |
| :--- | :--- | :--- | :--- |
| **Left Analog MEMS Mic** | `VCC` | `3V3` | Use clean 3.3 V (not 5 V) |
| **Left Analog MEMS Mic** | `GND` | `GND` | Common ground |
| **Left Analog MEMS Mic** | `OUT` / `AUD` | **`GPIO 1`** (`ADC1_CH0`) | ADC1 only |
| **Right Analog MEMS Mic** | `VCC` | `3V3` | Common 3.3 V |
| **Right Analog MEMS Mic** | `GND` | `GND` | Common ground |
| **Right Analog MEMS Mic** | `OUT` / `AUD` | **`GPIO 2`** (`ADC1_CH1`) | ADC1 only |
| **Left Vibration Motor Driver** | Transistor Base (via `1 kΩ`) | **`GPIO 4`** | PWM Left haptic |
| **Right Vibration Motor Driver** | Transistor Base (via `1 kΩ`) | **`GPIO 5`** | PWM Right haptic |

- **Recommended mic spacing:** Mount Left & Right mics **18 cm** apart (15–20 cm works well), facing forward/outward. Pass the exact measured spacing to `--mic-spacing-cm` when running the bridge.

---

## 2. Vibration Motor Driver Circuit (Repeat for Left = GPIO 4 and Right = GPIO 5)

Never connect a vibration motor directly to an ESP32 GPIO pin (motors draw 60–100 mA and create inductive voltage spikes). Use an NPN transistor (e.g., `2N2222`, `S8050`, `BC547`) + flyback diode (`1N4148` or `1N4007`):

```text
          3V3 (or 5V from VBUS for stronger vibration)
           │
           ├───[ Motor (+) ]───┐
           │                   │ (cathode stripe toward 3V3/5V)
           └───[ 1N4148 Diode ]┘
                               │
                               ├── Collector (C)
  GPIO 4/5 ──[ 1 kΩ ]──────────┤ Base (B)      NPN Transistor (2N2222 / S8050)
                               ├── Emitter (E)
                               │
                              GND
```

---

## 3. Flashing Firmware in Arduino IDE

1. Install **ESP32 Board Support v3.x** (Espressif Systems) in Arduino IDE Boards Manager.
2. Open [`hardware/esp32s3_osai_usb/esp32s3_osai_usb.ino`](esp32s3_osai_usb/esp32s3_osai_usb.ino).
3. Select **Tools → Board → ESP32S3 Dev Module**.
4. Set **Tools → USB CDC On Boot → `Enabled`** (required for high-speed native USB serial).
5. Plug the ESP32-S3 into your laptop via USB-C and click **Upload**.

---

## 4. Running the Live Prototype

1. Install `pyserial` once (if not installed):
   ```bash
   uv pip install --python .venv-train/bin/python pyserial
   ```
2. Start the FastAPI backend & Vite HUD:
   ```bash
   .venv-train/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
   ```
3. **Test your vibration motors first** (buzzes Left → Right → Both):
   ```bash
   .venv-train/bin/python hardware/serial_bridge.py --test-haptics
   ```
4. **Start the live stereo audio + DoA + haptic bridge:**
   ```bash
   .venv-train/bin/python hardware/serial_bridge.py --mic-spacing-cm 18
   ```
5. Open http://localhost:5173/ — play a car horn to the left, center, or right of your 2 mics and watch both the **HUD directional alert** and your **Left/Right vibration motors** fire in sync!
