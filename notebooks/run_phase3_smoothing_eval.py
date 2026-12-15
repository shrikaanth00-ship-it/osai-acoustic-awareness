"""
Phase 3 Offline Smoothing Evaluation (Live Code Untouched)
- Uses the exact live model (models/osai_horn_yamnet_savedmodel), threshold (0.0707),
  and preprocessing (10x gain cap) with 1.0 s windows and 0.5 s hop.
- Compares:
    1. No smoothing
    2. 2 consecutive windows
    3. 2 of 3 windows
    4. Moving average (2-window MA and 3-window MA)
- Counts SEPARATE false alerts (alert episodes) on test_phone_call.wav and
  test_session_2min.wav (non-horn zones).
- Counts MISSED HORNS PER BLAST + ADDED DELAY (vs no smoothing) on:
    a) Real horn blasts in test_session_2min.wav
    b) Synthetic short honks (0.3 s, 0.4 s, 0.5 s) from UNSEEN HornBase test vehicles
       placed at multiple start offsets (0.00, 0.15, 0.25, 0.35 s):
         - Normal volume in room background
         - Faint volume (-12 dB) in room background
         - Mixed with real phone-call speech (test_phone_call.wav)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.audio.preprocessing import TARGET_SAMPLE_RATE, preprocess_waveform

SR = TARGET_SAMPLE_RATE  # 16000
WIN = SR                 # 1.0 s
HOP = SR // 2            # 0.5 s

LIVE_MODEL_DIR = PROJECT_ROOT / "models" / "osai_horn_yamnet_savedmodel"
LIVE_META_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
PHONE_WAV = PROJECT_ROOT / "data" / "live_recordings" / "test_phone_call.wav"
TWO_MIN_WAV = PROJECT_ROOT / "data" / "live_recordings" / "test_session_2min.wav"
HORNBASE_ROOT = PROJECT_ROOT / "HornBase - A Car Horns Dataset"
OUT_JSON = PROJECT_ROOT / "models_exp3_telephony" / "phase3_smoothing_eval.json"


def load_mono_16k(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != SR:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=SR)
    return data.astype(np.float32)


def score_sliding_windows(infer_fn, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (window_end_times_sec, raw_probs) for 1.0 s windows at 0.5 s hop."""
    times = []
    probs = []
    for start in range(0, len(audio) - WIN + 1, HOP):
        seg = audio[start : start + WIN]
        w = preprocess_waveform(seg, SR)
        p = float(infer_fn(audio_waveform=tf.constant(w))["horn_probability"].numpy())
        # Decision is emitted at the end of the 1.0 s window
        times.append((start + WIN) / SR)
        probs.append(p)
    return np.array(times, dtype=np.float32), np.array(probs, dtype=np.float32)


def apply_strategies(probs: np.ndarray, thr: float) -> dict[str, np.ndarray]:
    raw = probs >= thr
    n = len(probs)

    # 1. No smoothing
    no_smooth = raw.copy()

    # 2. 2 consecutive windows
    consec2 = np.zeros(n, dtype=bool)
    for i in range(1, n):
        consec2[i] = bool(raw[i] and raw[i - 1])

    # 3. 2 of 3 windows
    two_of_three = np.zeros(n, dtype=bool)
    for i in range(n):
        lo = max(0, i - 2)
        two_of_three[i] = int(np.sum(raw[lo : i + 1])) >= 2

    # 4a. Moving average (2-window)
    ma2 = np.zeros(n, dtype=bool)
    for i in range(n):
        lo = max(0, i - 1)
        ma2[i] = float(np.mean(probs[lo : i + 1])) >= thr

    # 4b. Moving average (3-window)
    ma3 = np.zeros(n, dtype=bool)
    for i in range(n):
        lo = max(0, i - 2)
        ma3[i] = float(np.mean(probs[lo : i + 1])) >= thr

    return {
        "no_smoothing": no_smooth,
        "2_consecutive": consec2,
        "2_of_3_windows": two_of_three,
        "moving_avg_2": ma2,
        "moving_avg_3": ma3,
    }


def count_episodes(flags: np.ndarray) -> int:
    """Counts separate contiguous alert episodes (False -> True transitions)."""
    episodes = 0
    in_ep = False
    for f in flags:
        if f and not in_ep:
            episodes += 1
            in_ep = True
        elif not f:
            in_ep = False
    return episodes


def get_unseen_hornbase_test_horns(n_clips: int = 8) -> list[tuple[str, np.ndarray]]:
    """Loads active horn waveforms strictly from UNSEEN HornBase test vehicles."""
    df = pd.read_csv(HORNBASE_ROOT / "hornbase.csv")
    df["is_horn"] = (df["class"] == "horn").astype(int)
    df["session"] = df["file"].apply(lambda f: "_".join((f[1:] if f.startswith("_") else f).split("_")[:2]))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    _, te_idx = next(gss.split(df, groups=df["session"]))
    df_te = df.iloc[te_idx]
    horns = df_te[df_te["is_horn"] == 1].reset_index(drop=True)

    # Pick evenly spaced horns across the 5 unseen test vehicles
    idxs = np.linspace(0, len(horns) - 1, n_clips, dtype=int)
    result = []
    for i in idxs:
        fname = str(horns.iloc[i]["file"])
        w = load_mono_16k(HORNBASE_ROOT / "Dataset" / fname)
        result.append((fname, w))
    return result


def extract_active_subclip(wave: np.ndarray, dur_sec: float) -> np.ndarray:
    """Extracts the highest-energy `dur_sec` subclip from a 1 s horn clip with 10 ms fade edges."""
    n = int(round(dur_sec * SR))
    if len(wave) <= n:
        sub = wave.copy()
    else:
        # Find highest-energy window of length n
        sq = np.square(wave)
        cs = np.concatenate([[0.0], np.cumsum(sq)])
        energies = cs[n:] - cs[:-n]
        best = int(np.argmax(energies))
        sub = wave[best : best + n].copy()
    fade = min(int(0.01 * SR), len(sub) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        sub[:fade] *= ramp
        sub[-fade:] *= ramp[::-1]
    return sub


def main():
    thr = float(json.loads(LIVE_META_PATH.read_text())["decision_threshold"])
    sm = tf.saved_model.load(str(LIVE_MODEL_DIR))
    infer_fn = sm.signatures.get("serving_default")
    print(f"Loaded live model (thr={thr:.4f}) from {LIVE_MODEL_DIR}")

    # 1. Real phone call (58 s, ALL non-horn)
    phone_audio = load_mono_16k(PHONE_WAV)
    t_phone, p_phone = score_sliding_windows(infer_fn, phone_audio)
    strat_phone = apply_strategies(p_phone, thr)

    # 2. Real 2-minute recording (125 s)
    two_min_audio = load_mono_16k(TWO_MIN_WAV)
    t_2m, p_2m = score_sliding_windows(infer_fn, two_min_audio)
    strat_2m = apply_strategies(p_2m, thr)

    # Non-horn mask on 2-min recording: window end <= 67.5 s OR window start >= 107.0 s (window end >= 108.0 s)
    nh_mask_early = t_2m <= 67.5
    nh_mask_late = t_2m >= 108.0

    # Define real horn blasts in test_session_2min.wav from no_smoothing contiguous episodes in [67.5, 107.5]
    # (window start = t_end - 1.0)
    horn_zone_idxs = [i for i, te in enumerate(t_2m) if 68.0 <= te <= 107.5]
    real_blasts = []
    cur = None
    for i in horn_zone_idxs:
        if strat_2m["no_smoothing"][i]:
            if cur is None:
                cur = {"first_idx": i, "last_idx": i, "base_time": float(t_2m[i])}
            else:
                cur["last_idx"] = i
        else:
            if cur is not None:
                real_blasts.append(cur)
                cur = None
    if cur is not None:
        real_blasts.append(cur)
    # Keep blasts with peak prob >= 0.50 as confirmed real horn blasts (excludes single 0.0798 pause blip at 77s)
    confirmed_blasts = [
        b for b in real_blasts if float(np.max(p_2m[b["first_idx"] : b["last_idx"] + 1])) >= 0.50
    ]
    print(f"Identified {len(confirmed_blasts)} confirmed real horn blasts in test_session_2min.wav")

    # 3. Short-honk stress test (0.3 s, 0.4 s, 0.5 s) at 4 start offsets across 3 scenarios
    #    Background for quiet room: t=13..20s of test_session_2min.wav (clean quiet room floor)
    #    Background for phone speech: t=10..17s of test_phone_call.wav (active phone speech, 0 live FAs)
    room_bg = two_min_audio[13 * SR : 19 * SR]      # 6.0 s clean room background
    speech_bg = phone_audio[10 * SR : 16 * SR]      # 6.0 s active phone-call speech

    test_horns = get_unseen_hornbase_test_horns(n_clips=6)
    durations = [0.3, 0.4, 0.5]
    offsets = [0.0, 0.15, 0.25, 0.35]  # Different phase positions relative to the 0.5 s hop grid

    scenarios = {
        "short_normal_room": [],
        "short_faint_room": [],
        "short_with_phone_speech": [],
    }

    print("Running short-honk tests (0.3-0.5 s x 4 offsets x 6 unseen horns x 3 scenarios)...")
    for fname, h_wave in test_horns:
        # Normalize horn clip to a realistic reference peak (0.20) before scenario scaling
        h_peak = float(np.max(np.abs(h_wave))) + 1e-8
        h_ref = h_wave / h_peak * 0.20

        for dur in durations:
            sub = extract_active_subclip(h_ref, dur)
            sub_rms = float(np.sqrt(np.mean(np.square(sub)))) + 1e-8

            for off in offsets:
                insert_sec = 2.0 + off  # Placed inside a 6.0 s clip so pre/post windows exist
                start_samp = int(round(insert_sec * SR))
                end_samp = start_samp + len(sub)

                # Scenario A: Normal short honk (peak ~0.20) in room background
                clip_a = room_bg.copy()
                clip_a[start_samp:end_samp] += sub

                # Scenario B: Faint short honk (-12 dB -> peak ~0.05) in room background
                clip_b = room_bg.copy()
                clip_b[start_samp:end_samp] += sub * 0.25

                # Scenario C: Short honk mixed with real phone-call speech (SNR ~ +3 dB over speech)
                clip_c = speech_bg.copy()
                sp_seg_rms = float(np.sqrt(np.mean(np.square(clip_c[start_samp:end_samp])))) + 1e-8
                # Scale horn to +3 dB above local phone-speech RMS
                horn_c = sub * ((sp_seg_rms * (10.0 ** (3.0 / 20.0))) / sub_rms)
                clip_c[start_samp:end_samp] += horn_c

                for sc_name, clip in [
                    ("short_normal_room", clip_a),
                    ("short_faint_room", clip_b),
                    ("short_with_phone_speech", clip_c),
                ]:
                    t_c, p_c = score_sliding_windows(infer_fn, clip)
                    st_c = apply_strategies(p_c, thr)
                    # A blast is "caught" if triggered while the honk is inside the window or within 1.0s after
                    # Honk spans [insert_sec, insert_sec + dur]; any window ending in [insert_sec + 0.05, insert_sec + dur + 1.5]
                    valid_win = (t_c >= insert_sec) & (t_c <= insert_sec + dur + 1.5)
                    scenarios[sc_name].append((dur, off, t_c, st_c, valid_win))

    # Summarize all strategies
    strat_names = ["no_smoothing", "2_consecutive", "2_of_3_windows", "moving_avg_2", "moving_avg_3"]
    summary = {}

    for sname in strat_names:
        # False alerts (separate episodes)
        phone_alerts = count_episodes(strat_phone[sname])
        phone_wins = int(np.sum(strat_phone[sname]))
        twom_nh_alerts = count_episodes(strat_2m[sname][nh_mask_early]) + count_episodes(strat_2m[sname][nh_mask_late])
        twom_nh_wins = int(np.sum(strat_2m[sname][nh_mask_early]) + np.sum(strat_2m[sname][nh_mask_late]))

        # Real 2-min horn blasts missed + added delay vs no_smoothing
        real_missed = 0
        real_delays = []
        for b in confirmed_blasts:
            # Allow up to +1.0 s (+2 windows) after blast end for smoother lag
            lo = b["first_idx"]
            hi = min(len(t_2m), b["last_idx"] + 3)
            hits = [i for i in range(lo, hi) if strat_2m[sname][i]]
            if not hits:
                real_missed += 1
            else:
                real_delays.append(float(t_2m[hits[0]] - b["base_time"]))

        # Short-honk scenarios
        short_res = {}
        for sc_name, items in scenarios.items():
            total = len(items)
            missed = 0
            delays = []
            by_dur = {0.3: [0, 0], 0.4: [0, 0], 0.5: [0, 0]}  # [missed, total]
            for dur, off, t_c, st_c, valid_win in items:
                by_dur[dur][1] += 1
                base_hits = np.where(st_c["no_smoothing"] & valid_win)[0]
                cur_hits = np.where(st_c[sname] & valid_win)[0]
                if len(cur_hits) == 0:
                    missed += 1
                    by_dur[dur][0] += 1
                elif len(base_hits) > 0:
                    delays.append(float(t_c[cur_hits[0]] - t_c[base_hits[0]]))
            short_res[sc_name] = {
                "missed": missed,
                "total": total,
                "miss_rate_pct": round(missed / total * 100, 1),
                "mean_added_delay_s": round(float(np.mean(delays)), 3) if delays else None,
                "max_added_delay_s": round(float(np.max(delays)), 3) if delays else None,
                "by_duration_missed": {f"{d:.1f}s": f"{by_dur[d][0]}/{by_dur[d][1]}" for d in durations},
            }

        summary[sname] = {
            "phone_call_false_alerts": phone_alerts,
            "phone_call_flagged_windows": phone_wins,
            "two_min_non_horn_false_alerts": twom_nh_alerts,
            "two_min_non_horn_flagged_windows": twom_nh_wins,
            "real_2min_blasts_missed": f"{real_missed}/{len(confirmed_blasts)}",
            "real_2min_mean_added_delay_s": round(float(np.mean(real_delays)), 3) if real_delays else None,
            "real_2min_max_added_delay_s": round(float(np.max(real_delays)), 3) if real_delays else None,
            "short_honks": short_res,
        }

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print("\n=== PHASE 3 OFFLINE SMOOTHING COMPARISON ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to: {OUT_JSON} (live code UNTOUCHED)")


if __name__ == "__main__":
    main()
