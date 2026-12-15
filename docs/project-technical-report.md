# OSAI — Acoustic Awareness & Directional Haptic Alert Prototype
## Comprehensive Technical & Engineering Report

> **Project Repository:** `https://github.com/shrikaanth00-ship-it/osai-acoustic-awareness`  
> **Project Status:** Working End-to-End Hardware + AI + Web HUD Prototype (**Bench/Demo Only — NOT Road-Ready**)  
> **Stack:** Python 3.12 · FastAPI · TensorFlow / YAMNet · React + TypeScript + Vite · ESP32-S3 (C++/Arduino Core 4.0) · USB CDC Serial

---

## 1. Executive Summary

**OSAI** (On-Road Situational Acoustic Intelligence) is an end-to-end assistive acoustic awareness prototype designed to detect vehicle horns in real time, estimate their direction of arrival, display a high-contrast directional radar HUD, and deliver immediate tactile (vibration motor) feedback via an **ESP32-S3** microcontroller.

The system spans four tightly integrated layers:
1. **Real-Time AI Classification:** A locally trained **YAMNet transfer-learning horn classifier (`v2.0.0-exp2-candidate`)** running at 16 kHz (`1.0 s` windows, `0.5 s` hop) with strict train/inference preprocessing parity (`10×` gain cap, threshold `0.0707`, ROC-AUC `0.9677`).
2. **Backend Event & Localization Engine:** A **FastAPI + WebSocket** server handling binary PCM audio ingestion (`/ws/audio`), real-time alert broadcasting (`/ws/events`), band-limited **Stereo GCC-PHAT** direction-of-arrival math (`localization.py`), and hybrid hardware direction fusion (`/api/hardware/direction`).
3. **Interactive Visual HUD:** A **React + TypeScript + Vite** dashboard with an 8-sector directional radar, active alert banner, live probability meter, browser microphone streaming (anti-aliased 16 kHz resampling), `.wav` clip testing, and simulation controls.
4. **Physical Embedded Hardware:** An **ESP32-S3-DevKitC-1** breadboard prototype wired with **2× sound sensor modules (`GPIO 4`, `GPIO 5`)** and **BC547 NPN transistor motor drivers (`GPIO 17`, `GPIO 18`)**, bridged over high-speed **USB Serial (`921600` baud)** for real-time Left/Front/Right direction sensing and instant physical haptic vibration alerts.

---

## 2. End-to-End System Architecture

```mermaid
flowchart LR
    subgraph Browser["Frontend HUD (React + Vite :5173)"]
        Mic["Laptop Mic\n(16 kHz Mono PCM,\nAEC/NS/AGC Off)"]
        HUD["Directional Radar HUD\n& Active Alert Card"]
    end

    subgraph Backend["FastAPI Backend (:8000)"]
        WSAudio["/ws/audio\n(1.0s Window, 0.5s Hop)"]
        Pre["Shared Preprocessing\n(16kHz, 10x Gain Cap)"]
        YAMNet["Frozen YAMNet + MLP\n(v2 Exp 2, thr=0.0707)"]
        EM["EventManager\n& Direction Fusion"]
        WSEvents["/ws/events\n(Live Alert Stream)"]
        HWDir["POST /api/hardware/direction"]
    end

    subgraph Hardware["ESP32-S3 Hardware + USB Bridge"]
        Bridge["hardware/serial_bridge.py\n(--hybrid / stereo)"]
        ESP["ESP32-S3-DevKitC-1\n(DMA ADC 16kHz/ch + PWM)"]
        Mics["2x Red Sound Sensors\n(GPIO 4 Left, GPIO 5 Right)"]
        Motors["BC547 NPN Drivers +\nCoin Vibration Motors\n(GPIO 17 Left, GPIO 18 Right)"]
    end

    Mic -->|"Binary int16 PCM"| WSAudio
    WSAudio --> Pre --> YAMNet --> EM
    EM -->|"JSON EVENT"| WSEvents
    WSEvents --> HUD
    WSEvents --> Bridge
    Mics --> ESP -->|"0xAA 0x55 Stereo PCM"| Bridge
    Bridge -->|"L/F/R Direction (5 Hz)"| HWDir --> EM
    Bridge -->|"H:255,255,450\\n"| ESP --> Motors
```

### Operating Modes Supported
1. **Hybrid Live Prototype Mode (Active Demo Mode — `serial_bridge.py --hybrid`):**
   - **Laptop Mic** feeds clean 16 kHz audio to YAMNet for accurate horn detection.
   - **ESP32-S3 Red Mics (`GPIO 4` & `GPIO 5`)** stream 16 kHz stereo energy over USB; the bridge computes SNR-normalized Left vs. Right loudness (`--right-gain 2.15` calibration) and posts `left` / `front` / `right` to `/api/hardware/direction`.
   - When YAMNet detects a horn, the **HUD radar** lights up with the live direction and the **ESP32-S3 vibration motor (`GPIO 17`)** buzzes immediately.
2. **Full Standalone Stereo ESP32-S3 Mode (`serial_bridge.py --mic-spacing-cm 18`):**
   - Ready out of the box for amplified analog MEMS mics (`MAX4466` / `MAX9814`): streams 16 kHz stereo PCM directly to `/ws/audio?channels=2`, running YAMNet on the mono mix + **Stereo GCC-PHAT** (`300–4000 Hz` band-limited phase correlation with parabolic sub-sample interpolation) for continuous angle (`-90°` to `+90°`), 5 front sectors (`left`, `front_left`, `front`, `front_right`, `right`), proximity (`close`/`medium`/`far`), and directional PWM haptic commands.

---

## 3. AI / Machine Learning Model (Deep Dive)

### 3.1 Model Architecture
- **Model Identifier:** `OSAI-YAMNet-Horn-Classifier v2.0.0-exp2-candidate`
- **Feature Extractor (Frozen):** Google **YAMNet** (MobileNetV1 trained on AudioSet, cached locally at `.venv-train/tfhub_cache/`), producing `1,024`-dimensional frame embeddings mean-pooled over each `1.0 s` audio window.
- **Classification Head (Trained Locally):**
  - `Input(1024)` → `Dense(128, relu)` → `BatchNormalization` → `Dropout(0.4)` → `Dense(32, relu)` → `BatchNormalization` → `Dropout(0.2)` → `Dense(1, sigmoid)`
- **Operating Threshold:** **`0.0707`**, selected **strictly on validation data** to keep validation missed horns `≤ 5%` (never tuned on test data).
- **Temporal Smoothing:** **None** (`1.0 s` window, `0.5 s` sliding hop).

### 3.2 Audio Pipeline & Train/Inference Parity
Early live-mic testing revealed false spikes on quiet room noise. Root-cause diagnosis identified two issues:
1. **Browser Capture Aliasing & Processing:** Naive linear-interpolation downsampling from 48 kHz → 16 kHz and browser AGC/NS distorted room noise. Fixed in `LiveAudioPanel.tsx` using native `AudioContext({ sampleRate: 16000 })` (with a 4th-order `7200 Hz` Butterworth low-pass + phase-continuous fallback) and disabling `echoCancellation`, `noiseSuppression`, and `autoGainControl`.
2. **Uncapped Peak Normalization:** Amplifying silent room noise up to `0.95` full scale made faint fan hum look loud to YAMNet.

Both training and live inference now call the **exact same function** (`preprocess_waveform` in `backend/app/audio/preprocessing.py`):
- Resample to **16,000 Hz mono float32**
- Trim/pad to **`16,000` samples (`1.0 s`)**
- Apply **gain-capped peak normalization** (`TARGET_PEAK = 0.95`, **`MAX_NORM_GAIN = 10.0`**) so quiet background noise is never boosted by more than `10×` (`+20 dB`).
- Verified **`0.000000` score difference** between live `POST /api/audio/classify` and offline evaluation scripts on identical test clips.

### 3.3 Datasets & Zero-Leakage Splitting
To prevent data leakage, every recording source was strictly isolated to a single split (`train`, `val`, or `test`):
- **HornBase (Vehicle Horns & Road Noise):** Split strictly by **vehicle recording session** (unseen vehicles in test).
- **ESC-50 (48 Environmental Non-Horn Classes):** Split strictly by **source recording**; `ESC-50 car_horn` (`76` clips) was held out 100% untouched for **zero-shot horn generalization testing**.
- **LibriSpeech `dev-clean` (Human Speech Negatives):** Split strictly by **speaker ID** (`8` unseen speakers in test).
- **Live Room-Mic Recordings:** Split chronologically by **time block**; a separate 2-minute live recording (`test_session_2min.wav`, 6 real horn blasts + 86 s non-horn) and a 58-second real mobile phone call (`test_phone_call.wav`) were held out strictly for final testing.
- **Volume Augmentation:** Random gain variation applied during training so the classifier learns level-invariant horn acoustics under the `10×` gain cap, paired with balanced class weighting.

### 3.4 Quantitative Evaluation Results
Evaluated on **1,232 identical held-out test clips** plus real live recordings:

| Test Set / Metric | Old v1 *(uncapped, thr `0.1964`)* | YAMNet Built-in #302 *(`10×`, thr `0.0001`)* | **Current Live (Exp 2)** *(`10×`, thr `0.0707`)* |
| :--- | :---: | :---: | :---: |
| **Overall ROC-AUC (1,232 clips)** | `0.8867` | `0.9199` | **`0.9677`** |
| **HornBase Missed Horns (135, unseen vehicles)** | `1 / 135` (0.74%) | `5 / 135` (3.70%) | **`3 / 135` (2.22%)** |
| **ESC-50 `car_horn` Missed (76, zero-shot)** | `10 / 76` (13.16%) | `0 / 76` (0.00%) | **`15 / 76` (19.74%)** |
| **HornBase Road-Noise False Alarms (135)** | `66 / 135` (48.89%) | `96 / 135` (71.11%) | **`59 / 135` (43.70%)** |
| **ESC-50 Non-Horn False Alarms (728, 48 classes)** | `455 / 728` (62.50%) | `467 / 728` (64.15%) | **`18 / 728` (2.47%)** *(37/48 at 0%)* |
| **Clean Speech False Alarms (144, 8 unseen speakers)** | `10 / 144` (6.94%) | `7 / 144` (4.86%) | **`0 / 144` (0.00%)** |
| **Live Room-Mic Test Block FA (14 clips)** | `3 / 14` (21.43%) | `14 / 14` (100.0%) | **`1 / 14` (7.14%)** |
| **2-Min Live Recording Non-Horn FA (86 s)** | `26 / 86` (30.23%) | `74 / 86` (86.05%) | **`1 / 86` (1.16%)** |
| **2-Min Live Recording Real Horn Blasts Missed** | `0 / 6` *(noisy pauses)* | `0 / 6` | **`0 / 6`** *(peaks `0.988–1.000`)* |

### 3.5 Experiments Tried & Rejected (Engineering Discipline)
- **Experiment 1 (Gain Cap Sweep `3× / 10× / 30×`):** Confirmed `10×` was best on validation (`35.5%` val FPR vs `45.2%` / `58.1%`), but proved the gain cap alone did **not** reduce HornBase road-noise FAs; the breakthrough in Exp 2 came from combining `10×` with diverse ESC-50 + LibriSpeech negatives.
- **Experiment 3 (Telephony Bandpass + Mixed Horn/Speech Positives — Rejected):** Adding low-SNR (`-3 dB`) horn+speech mixtures as positives caused the model to associate speakerphone voice harmonics with horns, regressing real phone-call FAs from `7/58` (`12.1%`) to `23/58` (`39.7%`). Rejected to protect live reliability.
- **Phase 3 (Overlapping-Window Smoothing — Rejected):** Testing `2 consecutive`, `2 of 3`, `MA-2`, and `MA-3` offline showed `2 consecutive` / `2 of 3` cut phone-call blips but added `+0.5 s` alert delay and sharply increased missed short `0.3–0.5 s` honks (`11.1% → 18.1%` normal, `9.7% → 22.2%` faint, `4.2% → 26.4%` speech-mixed). Rejected to keep short-honk detection fast.
- **Experiment 4 (UrbanSound8K — Prepared / Parked):** All 16 UrbanSound8K parquet shards (`6.52 GB`) are cached locally with deduplication and training scripts ready (`notebooks/fetch_urbansound8k.py`, `notebooks/run_experiment4_us8k.py`) for future generalization improvements.

### 3.6 Known Limitations (Honest Scope)
- **Not road-ready:** Indoor/bench prototype only.
- **Out-of-distribution & short horns:** `19.7%` zero-shot miss rate on ESC-50 `car_horn` and `~10–11%` misses on `0.3–0.5 s` honks.
- **Road-noise & speakerphone blips:** `43.7%` FA on HornBase outdoor road noise at threshold `0.0707`, and `12.1%` (`7/58` 1 s slices) on a real speakerphone call near the mic.
- **Single target class:** Detects `horn` vs. `other` (emergency sirens are wired in the schema/HUD but not yet trained).

---

## 4. Hardware & Embedded Prototype (Deep Dive)

### 4.1 Bill of Materials
- **Microcontroller:** `ESP32-S3-DevKitC-1` (dual USB-C: native `USB` CDC + `UART`, 44-pin)
- **Microphones:** `2×` 4-pin red `KY-037 / KY-038` sound sensor modules (`AO / G / + / DO`)
- **Haptic Actuators:** `2×` 10 mm 3.3V coin vibration motors *(Left motor verified working; 2nd Right motor identified as hardware-faulty during direct rail testing; Right driver circuit wired and ready for drop-in replacement)*
- **Motor Drivers:** `2×` `BC547` NPN transistors (`C–B–E` flat-face order) + `2×` base resistors
- **Prototyping:** 830-point white breadboard (split middle power rail bridged across Row 30) + male-to-male jumper wires

### 4.2 Verified Breadboard Pin Map (`ESP32-S3` at `i18`–`i39`, free column `j18`–`j39`)
| Function | ESP32-S3 Pin | Breadboard Row (`j`) | Circuit Details |
| :--- | :--- | :---: | :--- |
| **3.3V Power** | `3V3` | `j18` | Connected to inner left edge rail (`+ve`), bridged across Row 30 gap |
| **Ground** | `GND` | `j39` | Connected to outer left edge rail (`-ve`), bridged across Row 30 gap |
| **Left Red Mic (`AO`)** | `GPIO 4` (`ADC1_CH3`) | `j21` | Plugged into `g1–g4` (`AO=g1→j21`, `G=g2→-ve`, `+=g3→+ve`, `DO` empty) |
| **Right Red Mic (`AO`)** | `GPIO 5` (`ADC1_CH4`) | `j22` | Plugged into `g55–g58` (`AO=g55→j22`, `G=g56→-ve`, `+=g57→+ve`, `DO` empty) |
| **Left Vibration Motor** | `GPIO 17` | `j27` | `BC547` in `g8(C)/g9(B)/g10(E)` (flat face left), resistor `i9–i12`, `j12→j27`, motor in `f5(+ve)` & `f8(C)`, `j10→-ve` |
| **Right Vibration Motor** | `GPIO 18` | `j28` | `BC547` in `g46(C)/g47(B)/g48(E)` (flat face left), resistor `i47–i50`, `j50→j28`, motor slot `f43(+ve)` & `f46(C)`, `j48→-ve` |

### 4.3 Embedded Firmware & Serial Protocol (`esp32s3_osai_usb.ino`)
- Uses ESP-IDF **`adc_continuous`** DMA driver scanning `ADC1_CHANNEL_3` (`GPIO 4`) and `ADC1_CHANNEL_4` (`GPIO 5`) at **32 kHz total (16 kHz per channel)**, 12-bit resolution, `12 dB` attenuation.
- Applies a fast 1st-order DC-blocking filter per channel and streams framed little-endian int16 stereo packets over native USB CDC (`921600` baud):
  - **ESP32 → Laptop:** `[0xAA, 0x55, len_lo, len_hi, L0, R0, L1, R1, ...]`
  - **Laptop → ESP32:** ASCII command `H:<left_pwm>,<right_pwm>,<duration_ms>\n` (e.g., `H:255,255,450\n`), handled non-blockingly via `analogWrite()` + `millis()` auto-shutoff timer.

### 4.4 Acoustics Geometry: Why 2 Mics = Left/Front/Right (and How to Reach 8 Directions)
- **2 microphones on a line** measure only **1 spatial axis** (Left ↔ Right). A sound directly in **Front** and a sound directly in **Rear** produce identical arrival times and loudness at both mics (**front–back ambiguity**).
  - Current 2 `KY-038` red mics (unamplified electret + LM393): **3 sectors** (`LEFT`, `FRONT`, `RIGHT`) via SNR-normalized loudness comparison (`--right-gain 2.15`).
  - Upgrading to `2× MAX4466` / `INMP441` amplified mics: immediately unlocks **5 front sectors** (`left`, `front_left`, `front`, `front_right`, `right`) via our existing `StereoGCCPHATLocalization` without changing backend architecture.
- **Full 360° (all 8 compass directions):** Requires **3 microphones in a triangle** or **4 microphones in a square** (adding a Front–Rear axis to resolve front–back ambiguity). Both the backend schema (`Direction`) and the React HUD radar already support all 8 directions.

---

## 5. Important Files Reference

### Backend (`backend/`)
- `backend/app/main.py` — FastAPI app entry point, CORS, `/ws/events` alert stream, `/ws/audio` binary PCM ingestion (`channels=1` hybrid mode & `channels=2` stereo GCC-PHAT mode).
- `backend/app/api/endpoints.py` — REST API (`/api/health`, `/api/status`, `/api/events`, `/api/audio/classify`, `/api/simulation/trigger`, `/api/hardware/direction`).
- `backend/app/core/event_manager.py` — Central event lifecycle, WebSocket fan-out, classifier invocation, and live ESP32-S3 hardware direction state (`1.5 s` freshness window).
- `backend/app/audio/preprocessing.py` — **Single source of truth** for `16 kHz` mono resampling, `1.0 s` windowing, and `10×` gain-capped peak normalization (shared by training & inference).
- `backend/app/audio/classifier.py` — `YAMNetHornClassifier` wrapper, model loader, and `OSAI_AUDIO_DEBUG=1` chunk WAV/RMS logger.
- `backend/app/audio/localization.py` — `StereoGCCPHATLocalization` (band-limited 300–4000 Hz GCC-PHAT + parabolic interpolation), `estimate_proximity()`, and `compute_haptic_command()`.
- `backend/app/schemas/event.py` — Pydantic schemas for `AcousticEvent`, 8-direction `Direction` enum, `SoundClass`, `EventSource`, and `SystemStatus`.
- `backend/tests/` — Automated pytest suite (`test_api.py`, `test_event_manager.py`, `test_localization.py`, `test_schemas.py`) — **17/17 passing**.

### Frontend (`frontend/`)
- `frontend/src/App.tsx` — Main OSAI HUD layout, WebSocket connection management, and panel orchestration.
- `frontend/src/components/LiveAudioPanel.tsx` — Live browser mic capture (`AudioContext({ sampleRate: 16000 })`, 4th-order Butterworth fallback, AEC/NS/AGC off), real-time probability bar, and `.wav` file upload tester.
- `frontend/src/components/DirectionRadar.tsx` — 8-sector directional visual radar HUD.
- `frontend/src/components/ActiveAlertCard.tsx` — High-contrast active horn alert banner with direction & confidence.
- `frontend/src/services/api.ts` — REST & WebSocket client helpers (`classifyAudioFile`, `getAudioStreamWsUrl`, event stream).

### Hardware & Firmware (`hardware/`)
- `hardware/esp32s3_osai_usb/esp32s3_osai_usb.ino` — Production ESP32-S3 firmware (16 kHz/ch DMA stereo ADC on `GPIO 4/5` + non-blocking PWM haptic driver on `GPIO 17/18`).
- `hardware/serial_bridge.py` — Python USB Serial ↔ WebSocket bridge supporting `--test-haptics`, `--hybrid` (laptop mic AI + ESP32-S3 L/F/R direction + haptics with `--right-gain`), and full stereo GCC-PHAT streaming.
- `hardware/esp32s3_motor_test/esp32s3_motor_test.ino` — Instant `GPIO 17` / `GPIO 18` motor verification sketch.
- `hardware/esp32s3_mic_test/esp32s3_mic_test.ino` — Live `GPIO 1..10` ADC voltage & peak-to-peak mic monitor.
- `hardware/esp32s3_pin_finder/esp32s3_pin_finder.ino` — Zero-rewiring GPIO & ADC diagnostic scanner.
- `hardware/WIRING_ESP32S3.md` — Reference wiring documentation.

### Models, Training & Documentation (`models/`, `notebooks/`, `docs/`)
- `models/` — Active live model (`OSAI-YAMNet-Horn-Classifier v2.0.0-exp2-candidate`, `thr=0.0707`); backups preserved in `models_backup_v1/` and `models_backup_20261212_222234/`.
- `notebooks/train_local.py` — Original local YAMNet transfer-learning script.
- `notebooks/fetch_urbansound8k.py` & `notebooks/run_experiment4_us8k.py` — Prepared UrbanSound8K Experiment 4 pipeline (cached shards in `data/datasets/urbansound8k_parquet/`).
- `docs/model-evaluation-results.md` — Detailed quantitative evaluation log, rejected experiments, and road-readiness disclaimer.

---

## 6. Quick Live Demo Startup Guide

1. **Start Backend (FastAPI + YAMNet):**
   ```bash
   .venv-train/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start Frontend HUD (Vite):**
   ```bash
   npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
   ```
3. **Start ESP32-S3 Hybrid Bridge (plug cable into native `USB` port):**
   ```bash
   .venv-train/bin/python hardware/serial_bridge.py --hybrid
   ```
4. **Demo:** Open `http://127.0.0.1:5173`, enable **Live Mic**, and play a car horn near the Left (top) red mic, middle, and Right (bottom) red mic — watch the HUD radar snap to **LEFT / FRONT / RIGHT** while the physical coin motor buzzes on every horn.
5. **Run Automated Tests:**
   ```bash
   .venv-train/bin/pytest backend/tests -v
   ```
