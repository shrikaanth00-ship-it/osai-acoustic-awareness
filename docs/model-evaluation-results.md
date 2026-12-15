# OSAI Horn Classifier — Local Evaluation Results & Known Limits

> **Status: Prototype Only — NOT Road-Ready.**
> This model is suitable for controlled indoor/bench demonstration only. It has **not** been validated for real-world driving, exhibits substantial road-noise false alarms and missed unfamiliar/short horns, and does **not** provide directional localization without synchronized multichannel microphone hardware.

---

## 1. Current Live Model Configuration

- **Model:** `OSAI-YAMNet-Horn-Classifier v2.0.0-exp2-candidate` ([`models/`](../models/))
- **Architecture:** Frozen YAMNet (AudioSet, 1,024-D mean-pooled embeddings) + regularized MLP head (`Dense(128) → BN → Dropout(0.4) → Dense(32) → BN → Dropout(0.2) → Sigmoid`)
- **Shared Preprocessing ([`backend/app/audio/preprocessing.py`](../backend/app/audio/preprocessing.py)):** 16 kHz mono float32, 1.0 s window (`16,000` samples), gain-capped peak normalization (`MAX_NORM_GAIN = 10.0`, `TARGET_PEAK = 0.95`), identical in training and inference
- **Operating Threshold:** `0.0707` (selected strictly on validation data to keep validation missed horns ≤ 5%)
- **Temporal Smoothing:** None (`1.0 s` window, `0.5 s` hop)
- **Backups:** Original v1 model preserved in `models_backup_v1/`; pre-promotion snapshot preserved in `models_backup_20261212_222234/`

---

## 2. Old Model (v1) vs. Current Live Model (Exp 2)

Both models were evaluated on **identical held-out test clips** with strict zero-leakage grouping by vehicle session (HornBase), source recording (ESC-50), speaker ID (LibriSpeech `dev-clean`), and chronological time block (live room mic). `ESC-50 car_horn`, `test_session_2min.wav`, and `test_phone_call.wav` were never used in training or validation.

| Test Set / Metric | Old v1 *(uncapped peak norm, thr `0.1964`)* | YAMNet Built-in #302 *(`10x`, thr `0.0001`)* | **Current Live (Exp 2)** *(`10x`, thr `0.0707`)* |
| :--- | :---: | :---: | :---: |
| **Overall ROC-AUC (1,232 clips)** | `0.8867` | `0.9199` | **`0.9677`** |
| **HornBase Missed Horns (135, unseen vehicles)** | `1 / 135` (0.74%) | `5 / 135` (3.70%) | **`3 / 135` (2.22%)** |
| **ESC-50 `car_horn` Missed (76, zero-shot)** | `10 / 76` (13.16%) | `0 / 76` (0.00%) | **`15 / 76` (19.74%)** |
| **HornBase Road-Noise False Alarms (135)** | `66 / 135` (48.89%) | `96 / 135` (71.11%) | **`59 / 135` (43.70%)** |
| **ESC-50 Non-Horn False Alarms (728, 48 classes)** | `455 / 728` (62.50%) | `467 / 728` (64.15%) | **`18 / 728` (2.47%)** *(37/48 classes at 0%)* |
| **Clean Speech False Alarms (144, 8 unseen speakers)** | `10 / 144` (6.94%) | `7 / 144` (4.86%) | **`0 / 144` (0.00%)** |
| **Live Room-Mic Test Block FA (14 clips)** | `3 / 14` (21.43%) | `14 / 14` (100.0%) | **`1 / 14` (7.14%)** |
| **2-Min Live Recording Non-Horn FA (86 s)** | `26 / 86` (30.23%) | `74 / 86` (86.05%) | **`1 / 86` (1.16%)** |
| **2-Min Live Recording Real Horn Blasts Missed** | `0 / 6` *(plus false fires on pauses)* | `0 / 6` | **`0 / 6`** *(all blasts peaked `0.988–1.000`)* |

*(Note: In Experiment 1, testing `3x`, `10x`, and `30x` gain caps on HornBase + room blocks showed `10x` was best on validation [`35.5%` val FPR vs `45.2%` / `58.1%`], but the gain cap alone did **not** reduce overall HornBase test false alarms [`71/149` vs `69/149`]. The major drop in indoor/environmental false alarms came from adding ESC-50 and LibriSpeech negatives in Experiment 2 alongside the `10x` cap.)*

---

## 3. What Was Tried and Rejected (and Why)

### A. Experiment 3 — Telephony-Filtered Speech + Mixed Horn/Speech Positives (`models_exp3_telephony/`)
- **What was tried:** Added `300–3,400 Hz` bandpass + soft-clipped LibriSpeech clips as negatives, plus HornBase horns mixed with telephony-filtered speech (down to `-3 dB` SNR) as positives.
- **Why rejected:** While it improved synthetic horn+speech recall (`10/135 → 2/135` missed), labeling low-SNR speech-dominant mixtures as positives with a `3.14×` positive class weight caused the head to associate speakerphone voice harmonics with horns. False alarms **regressed sharply** on real recordings:
  - Real phone call (`test_phone_call.wav`, 58 s): `7 / 58` (`12.1%`) → **`23 / 58` (`39.7%`, max `0.958`)**
  - 2-minute live non-horn (`86 s`): `1 / 86` (`1.2%`) → **`8 / 86` (`9.3%`)**
  - HornBase road-noise negatives: `59 / 135` (`43.7%`) → **`69 / 135` (`51.1%`)**

### B. Phase 3 — Offline Overlapping-Window Smoothing (`1.0 s` window, `0.5 s` hop)
- **What was tried:** Offline comparison of `2 consecutive`, `2 of 3 windows`, `2-window moving average`, and `3-window moving average` against no smoothing across the 58 s phone call, 2-minute live recording, and 216 short-honk stress tests (`0.3–0.5 s` across 4 phase offsets: normal, faint `-12 dB`, and mixed with phone speech `+3 dB`).
- **Why rejected:**
  - **`2 consecutive` / `2 of 3`:** Cut phone-call false alerts (`12 → 4 / 3`) and 2-min non-horn alerts (`4 → 0 / 1`), **but** added `+0.5 s` delay, missed `1 / 6` real 2-min horn blasts (a 1-window blast at `1:33.5`), and substantially increased missed short `0.3–0.5 s` honks (normal `11.1% → 18.1%`, faint `9.7% → 22.2%`, speech-mixed `4.2% → 26.4%`).
  - **Moving averages (`MA-2` / `MA-3`):** Barely reduced phone-call false alerts (`12 → 10 / 8`) because single high spikes (`0.80`) still averaged well above `0.0707`, while increasing total flagged windows (`16 → 26 / 30`).

---

## 4. Known Limitations

1. **Missed Unfamiliar & Short Horns:**
   - **Out-of-distribution horns:** `15 / 76` (`19.7%`) zero-shot miss rate on ESC-50 `car_horn` clips (the model was trained only on HornBase horns).
   - **Short honks (`0.3–0.5 s`):** Even with no smoothing, short honks from unseen HornBase vehicles had `8 / 72` (`11.1%`) misses in quiet room noise, `7 / 72` (`9.7%`) when faint (`-12 dB`), and `3 / 72` (`4.2%`) when mixed with phone speech (`+3 dB`).
2. **Road-Noise False Alarms:**
   - At the safety-oriented `0.0707` threshold, **`59 / 135` (`43.7%`)** of unseen HornBase outdoor road-noise clips still trigger false alarms, and outdoor wind (`4/16`), creaks (`3/15`), and helicopter/insects (`2/16`) still produce occasional false alerts.
3. **Phone-Call / Speakerphone Blips:**
   - On a real 58-second mobile call near the laptop mic (`test_phone_call.wav`), the live model produced **`7 / 58` (`12.1%`)** flagged 1-second slices (`12` separate false-alert episodes at `0.5 s` hop, peaking up to `0.804`).
4. **Scope & Hardware:**
   - Detects `horn` vs. `other` only (emergency sirens are not yet trained).
   - Direction of arrival remains `unknown` until a synchronized multichannel microphone array is integrated.
   - **Not road-ready:** Requires real in-cabin/on-road multi-vehicle horn and road-noise data collection, hardware microphone validation, and latency/reliability testing before any automotive use.
