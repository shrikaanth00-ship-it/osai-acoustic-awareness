# OSAI — Plain-English Project Guide (For Presenters)

> **What this guide is:** Everything you need to understand and confidently explain our project to a judge, guide, or non-technical audience — **without getting lost in jargon**, while still keeping the real technical details accurate.

---

## 1. The 30-Second Explanation (What Did We Build?)

**OSAI** (*On-Road Situational Acoustic Intelligence*) is a working safety prototype designed for **deaf or hard-of-hearing drivers** (and noisy-cabin situational awareness).

When a car horn sounds nearby, OSAI does **three things automatically in real time**:
1. **Listens & Recognizes:** An AI model listens to live audio and decides whether the sound is a **real car horn** (ignoring voices, fans, and everyday background noise).
2. **Finds the Direction:** Two physical microphones placed on the Left and Right ends of our hardware board compare which side was louder to tell if the horn came from the **Left**, **Front (Center)**, or **Right**.
3. **Alerts Visually + Physically:** A live dashboard on the screen flashes a directional radar warning **and** a small vibration motor on our hardware board immediately **buzzes** so the user can *feel* the alert without needing to hear it.

---

## 2. How the Whole System Works (Think of It Like a Relay Race)

Our project has **4 simple parts** passing information to each other in under a second:

### Part 1: The Ears (Microphones)
We use a smart **Hybrid setup**:
- **Laptop Microphone** captures clean, high-quality audio so the AI brain can accurately hear the difference between a real car horn and someone talking.
- **Two Physical Red Microphones (`KY-038`)** mounted ~14 cm apart on opposite ends of our **ESP32-S3** breadboard act like a **Left Ear (`GPIO 4`)** and a **Right Ear (`GPIO 5`)** to sense which side is louder.

### Part 2: The Brain (Our Custom-Trained AI Model)
Instead of building an AI from zero (which would take millions of clips and days on expensive GPUs), we used **Transfer Learning**:
- We started with **YAMNet** (a pretrained audio AI from Google that already understands 521 everyday sounds).
- We froze YAMNet's listening layers and trained our own lightweight decision layer (**MLP classifier**) specifically on **car horns vs. non-horns**.
- **What we trained it on:**
  - Real vehicle horns and road noise (**HornBase** dataset)
  - 48 categories of everyday non-horn sounds like rain, dogs, sirens, typing, wind (**ESC-50** dataset)
  - Clean human speech from many different speakers (**LibriSpeech** dataset)
  - Real background noise recorded in our own room so the AI knows what our quiet room sounds like.
- **One clever fix we made (`10×` Volume Cap):** At first, when the room was quiet, normal audio software boosted the tiny fan noise all the way up to full volume — making the fan look like a horn! We added a **`10×` gain cap** in `preprocessing.py` (used identically during training and live use) so quiet background noise is never blown up to look loud.
- **How accurate is it?**
  - Overall separation score (**ROC-AUC**): **`0.9677`** (out of `1.00`, up from `0.8867` in our first version).
  - **Clean speech false alarms:** **`0 out of 144`** (`0%`) — normal talking does not trigger it.
  - **Everyday sounds false alarms (ESC-50):** dropped from **`62.5%` down to `2.47%`**.
  - **Live 2-minute room test:** caught **`6 out of 6`** real car horn blasts with only **`1`** false alarm second out of 86 quiet/noisy seconds (`1.16%`).

### Part 3: The Screen (Live Visual HUD)
A web dashboard built with **React + TypeScript** (`http://127.0.0.1:5173`) stays connected to our Python **FastAPI** server in real time:
- Shows a **live directional radar** that lights up **LEFT**, **FRONT**, or **RIGHT**.
- Shows a **live horn probability meter** so you can literally watch the AI spike when a horn plays and stay low when you talk.
- Also lets you upload `.wav` audio files or click **Simulate Alert** to demo the system even in a completely silent room.

### Part 4: The Tap on the Shoulder (ESP32-S3 + Vibration Motor)
Connected to the laptop by a single USB cable is our physical hardware board:
- **ESP32-S3 Microcontroller:** The tiny computer on the breadboard. It reads both red microphones 16,000 times per second and listens for buzz commands from the laptop.
- **BC547 Transistor Switch + Resistor:** The ESP32 chip's pins are too gentle to power a motor directly, so we use a small black 3-legged transistor (`BC547`) as an electronic switch on **`GPIO 17`** (Left) and **`GPIO 18`** (Right).
- **Coin Vibration Motor:** The exact same kind of tiny flat motor inside a smartphone. The moment the AI hears a horn, the laptop sends `H:255,255,450` over USB and the motor buzzes immediately!

---

## 3. Honesty & Engineering Discipline (What We Tested & What's Next)

Judges and professors **love** honest engineering — here is what makes our work credible:
1. **We tested ideas and rejected the ones that hurt performance:**
   - We tried **smoothing alerts across multiple windows** to stop occasional phone-call blips, but our tests proved it added a **+0.5 second delay** and caused the AI to **miss short 0.3–0.5 second honks** — so we rejected it!
   - We tried training with **heavily mixed horn + phone-call audio**, which accidentally made the AI trigger *more* on speakerphone calls (`12% → 40%`), so we rolled back to our cleaner **Experiment 2** model.
2. **Current Prototype Limits (Not Road-Ready Yet):**
   - It is an **indoor/bench prototype** — not validated for real highway driving yet.
   - It detects **car horns** (emergency sirens are wired into the UI/backend design, ready to be trained next).
   - Unfamiliar horn types (`~20%` miss rate on unseen ESC-50 horns), heavy outdoor road noise, and loud speakerphone calls right next to the mic can still cause occasional errors.
3. **Clear Upgrade Path:**
   - Swapping the two basic red `KY-038` sensors for amplified MEMS mics (**MAX4466** or **INMP441**, ~₹200 each) lets our already-written **Stereo GCC-PHAT** math (`localization.py`) run 100% on the ESP32-S3 with exact angles in degrees (`-90°` to `+90°`).
   - Adding a **3rd or 4th microphone** in a triangle/square unlocks all **8 directions (360°)**.

---

## 4. The Only 7 Files You Need to Know

If someone asks *"Where is the code for X?"*, here is your cheat sheet:

| If they ask about... | Point to this file | Plain-English Summary |
| :--- | :--- | :--- |
| **The AI Brain** | `backend/app/audio/classifier.py` | Loads our trained YAMNet + MLP model and scores each 1-second audio slice. |
| **Audio Cleanup** | `backend/app/audio/preprocessing.py` | Converts audio to 16 kHz mono and applies the `10×` volume cap (identical in training & live use). |
| **Direction Math** | `backend/app/audio/localization.py` | Computes Left/Center/Right angle (GCC-PHAT), proximity, and vibration strength. |
| **The Server** | `backend/app/main.py` | FastAPI server connecting the browser HUD, AI model, and ESP32-S3 hardware in real time. |
| **The Live Dashboard** | `frontend/src/components/LiveAudioPanel.tsx` | Captures live microphone audio in the browser and displays the real-time horn meter. |
| **ESP32-S3 Chip Code** | `hardware/esp32s3_osai_usb/esp32s3_osai_usb.ino` | C++ firmware running on the ESP32-S3 that reads both mics (`GPIO 4/5`) and buzzes the motor (`GPIO 17/18`). |
| **USB Hardware Bridge** | `hardware/serial_bridge.py` | Python bridge that links the ESP32-S3 over USB to the backend (`--hybrid` mode for direction + buzz). |

---

## 5. Presentation / Viva Q&A Cheat Sheet

**Q1: "Why does it only detect Left, Front, and Right instead of all 8 directions?"**
> *"With 2 microphones in a straight line, you only have one axis (Left to Right). A sound directly in front and a sound directly behind reach both mics at the exact same time and volume — that's called front–back ambiguity. Our software HUD and backend already support all 8 directions; adding a 3rd or 4th mic in a triangle or square unlocks the full 360°."*

**Q2: "Why are you using both the laptop mic and the two red ESP32 mics?"**
> *"The red `KY-038` boards are unamplified loudness sensors — great for comparing Left vs. Right volume, but too raw for a neural network. So in our Hybrid Prototype, the laptop mic gives the AI clean 16 kHz audio to recognize the horn accurately, while the two ESP32 mics sense Left vs. Right direction and trigger the physical vibration motor. Replacing the two red boards with amplified `MAX4466` or `INMP441` mics makes it 100% standalone."*

**Q3: "How did you stop background noise and talking from triggering false alarms?"**
> *"Three things: we disabled the browser's automatic gain/noise filters, we added a `10×` gain cap so quiet room hum isn't amplified to full volume, and we retrained the model with real speech (LibriSpeech), 48 everyday sound categories (ESC-50), and our own room noise — dropping everyday false alarms from 62.5% to 2.5% and clean speech false alarms to 0%."*

**Q4: "How do you know the AI isn't just memorizing the training files?"**
> *"We used strict zero-leakage splitting: all clips from the same vehicle, speaker, or recording session were kept in only one split (train, validation, or test), and we tested on completely unseen vehicles and live room recordings."*

**Q5: "Is this ready to put in a real car right now?"**
> *"Not yet — this is a validated indoor/bench prototype. Before real road use, it needs on-road multi-vehicle training data (we already downloaded UrbanSound8K for the next experiment), amplified waterproof mics, and an enclosure."*

---

## 6. How to Run the Live Demo (3 Commands)

1. **Terminal 1 (AI Server):**
   ```bash
   .venv-train/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
2. **Terminal 2 (Visual HUD):**
   ```bash
   npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
   ```
3. **Terminal 3 (ESP32-S3 Direction + Vibration Bridge):**
   ```bash
   .venv-train/bin/python hardware/serial_bridge.py --hybrid
   ```
4. Open **`http://127.0.0.1:5173`**, click **Enable Live Mic**, and play a car horn from a phone near the **Left**, **Middle**, and **Right** of the breadboard!
