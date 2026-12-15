"""
Experiment 3: Telephony-Filtered Speech Negatives + Horn-Mixed-with-Phone-Speech Positives
- Identical 10x gain-capped preprocessing from backend/app/audio/preprocessing.py.
- Adds 300-3400 Hz telephony-bandpassed + soft-clipped LibriSpeech speech as NEGATIVES
  (grouped strictly by speaker_id across train / val / test).
- Adds HornBase horns mixed with telephony-filtered speech at varied SNRs/volumes as POSITIVES
  (combining train horns+train speakers, val horns+val speakers, test horns+test speakers).
- Keeps test_phone_call.wav, test_session_2min.wav, and ESC-50 car_horn STRICTLY TEST-ONLY.
- Saves candidate to models_exp3_telephony/ WITHOUT touching live models/.
- Compares live Exp 2 (models/) vs new Exp 3 (models_exp3_telephony/) on IDENTICAL test clips.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import tensorflow as tf
import tensorflow_hub as hub
from scipy.signal import butter, sosfilt
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from tensorflow.keras import callbacks, layers, regularizers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.audio.preprocessing import (
    EXPECTED_SAMPLES,
    MAX_NORM_GAIN,
    TARGET_PEAK,
    TARGET_SAMPLE_RATE,
    preprocess_waveform,
)
from notebooks.run_experiment2 import (
    EndToEndHornClassifier,
    build_esc50_splits,
    build_head,
    build_hornbase_splits,
    build_librispeech_splits,
    build_room_splits,
    load_segment_raw,
    select_threshold_max_5pct_miss,
    set_seeds,
)

SEED = 42
LIVE_MODEL_DIR = PROJECT_ROOT / "models"
EXP3_OUT_DIR = PROJECT_ROOT / "models_exp3_telephony"
EXP3_OUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_PHONE_WAV = PROJECT_ROOT / "data" / "live_recordings" / "test_phone_call.wav"
TEST_2MIN_WAV = PROJECT_ROOT / "data" / "live_recordings" / "test_session_2min.wav"

# 4th-order Butterworth telephony bandpass (300 Hz - 3400 Hz @ 16 kHz)
TELEPHONY_SOS = butter(4, [300.0, 3400.0], btype="bandpass", fs=TARGET_SAMPLE_RATE, output="sos")


def apply_telephony_filter(wave_16k: np.ndarray, drive: float = 2.0) -> np.ndarray:
    """Simulates mobile phone speaker call acoustics: 300-3400 Hz bandpass + mild soft-clipping."""
    filtered = sosfilt(TELEPHONY_SOS, wave_16k).astype(np.float32)
    peak = float(np.max(np.abs(filtered))) if filtered.size > 0 else 0.0
    if peak > 0.0:
        norm = filtered / peak
        distorted = np.tanh(norm * drive) / np.tanh(drive)
        filtered = (distorted * peak).astype(np.float32)
    return filtered


def load_raw_16k(path: str, offset_sec: float = 0.0) -> np.ndarray:
    raw, sr = load_segment_raw(path, offset_sec=offset_sec, duration_sec=1.0)
    if sr != TARGET_SAMPLE_RATE:
        import librosa
        raw = librosa.resample(raw, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
    if len(raw) < EXPECTED_SAMPLES:
        raw = np.pad(raw, (0, EXPECTED_SAMPLES - len(raw)), mode="constant")
    elif len(raw) > EXPECTED_SAMPLES:
        raw = raw[:EXPECTED_SAMPLES]
    return raw.astype(np.float32)


def mix_horn_and_phone_speech(
    horn_16k: np.ndarray, speech_16k: np.ndarray, snr_db: float, drive: float = 2.0
) -> np.ndarray:
    """
    Mixes a raw 16 kHz horn with telephony-filtered speech at the requested SNR (dB)
    before shared preprocess_waveform().
    """
    phone_sp = apply_telephony_filter(speech_16k, drive=drive)
    h_rms = float(np.sqrt(np.mean(np.square(horn_16k)))) + 1e-8
    s_rms = float(np.sqrt(np.mean(np.square(phone_sp)))) + 1e-8
    target_s_rms = h_rms / (10.0 ** (snr_db / 20.0))
    mixed = horn_16k + phone_sp * (target_s_rms / s_rms)
    return mixed.astype(np.float32)


def embed_split(
    df_base: pd.DataFrame,
    df_speech: pd.DataFrame,
    df_hb_horns: pd.DataFrame,
    yamnet_model,
    split_name: str,
    augment_train: bool = False,
    seed_offset: int = 0,
):
    """
    Produces embeddings + labels + metadata records for:
      - All clips in df_base (HornBase, ESC-50, clean LibriSpeech, live_room)
      - Telephony-filtered speech negatives (from df_speech, same split's speakers)
      - Horns mixed with telephony-filtered speech positives (same split's vehicles + speakers)
    """
    rng = np.random.default_rng(SEED + seed_offset)
    embs = []
    labels = []
    meta_rows = []
    eval_waveforms = []  # Only populated for test split so Live vs Exp3 run on IDENTICAL waveforms

    def push_wave(raw_16k: np.ndarray, is_horn: int, domain: str, sub_class: str):
        w = preprocess_waveform(raw_16k, sample_rate=TARGET_SAMPLE_RATE)
        _, emb, _ = yamnet_model(w)
        embs.append(tf.reduce_mean(emb, axis=0).numpy())
        labels.append(is_horn)
        meta_rows.append({"is_horn": is_horn, "domain": domain, "sub_class": sub_class})
        if split_name == "test":
            eval_waveforms.append(w)

        if augment_train:
            scale = float(10.0 ** rng.uniform(-0.7, 0.0))
            _, emb_aug, _ = yamnet_model((w * scale).astype(np.float32))
            embs.append(tf.reduce_mean(emb_aug, axis=0).numpy())
            labels.append(is_horn)

    # 1. Base clips
    print(f"[{split_name}] Embedding {len(df_base)} base clips...")
    for idx, row in df_base.iterrows():
        raw_16k = load_raw_16k(row["path"], offset_sec=float(row["offset_sec"]))
        push_wave(raw_16k, int(row["is_horn"]), str(row["domain"]), str(row["sub_class"]))
        if (idx + 1) % 600 == 0:
            print(f"  [{split_name}] base {idx + 1}/{len(df_base)}")

    # 2. Phone-filtered speech negatives (same split's speakers only)
    print(f"[{split_name}] Embedding {len(df_speech)} phone-filtered speech negatives...")
    for _, row in df_speech.iterrows():
        raw_sp = load_raw_16k(row["path"], offset_sec=float(row["offset_sec"]))
        drive = float(rng.uniform(1.5, 3.0)) if augment_train else 2.0
        phone_sp = apply_telephony_filter(raw_sp, drive=drive)
        # Vary phone call loudness (mimicking phone close vs far from laptop mic)
        vol = float(10.0 ** rng.uniform(-1.0, 0.0)) if augment_train else float(10.0 ** rng.uniform(-0.8, -0.1))
        push_wave(phone_sp * vol, 0, "phone_speech", "phone_speech")

    # 3. Horns mixed with phone-filtered speech positives (same split's vehicles + speakers only)
    if len(df_hb_horns) > 0 and len(df_speech) > 0:
        print(f"[{split_name}] Embedding {len(df_hb_horns)} horn + phone-speech mixed positives...")
        sp_rows = df_speech.reset_index(drop=True)
        for i, row in df_hb_horns.reset_index(drop=True).iterrows():
            raw_h = load_raw_16k(row["path"], offset_sec=float(row["offset_sec"]))
            sp_row = sp_rows.iloc[int(rng.integers(0, len(sp_rows)))]
            raw_sp = load_raw_16k(sp_row["path"], offset_sec=float(sp_row["offset_sec"]))
            drive = float(rng.uniform(1.5, 3.0)) if augment_train else 2.0
            snr_db = float(rng.uniform(-3.0, 12.0))
            mixed = mix_horn_and_phone_speech(raw_h, raw_sp, snr_db=snr_db, drive=drive)
            push_wave(mixed, 1, "horn_plus_phone_speech", "horn_plus_phone_speech")

    return (
        np.array(embs, dtype=np.float32),
        np.array(labels, dtype=np.int32),
        pd.DataFrame(meta_rows),
        eval_waveforms,
    )


def score_savedmodel_on_waveforms(saved_model_dir: Path, waveforms: list[np.ndarray]) -> np.ndarray:
    sm = tf.saved_model.load(str(saved_model_dir))
    inf = sm.signatures.get("serving_default")
    probs = []
    for w in waveforms:
        t = tf.constant(w, dtype=tf.float32)
        out = inf(audio_waveform=t) if inf is not None else sm(t)
        probs.append(float(out["horn_probability"].numpy()))
    return np.array(probs, dtype=np.float32)


def score_wav_1s_slices(saved_model_dir: Path, wav_path: Path) -> np.ndarray:
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    n_secs = len(data) // sr
    waves = [preprocess_waveform(data[s * sr : (s + 1) * sr], sr) for s in range(n_secs)]
    return score_savedmodel_on_waveforms(saved_model_dir, waves)


def breakdown_report(meta_df: pd.DataFrame, probs: np.ndarray, threshold: float) -> dict:
    y_true = meta_df["is_horn"].to_numpy(dtype=np.int32)
    y_pred = (probs >= threshold).astype(np.int32)
    domains = meta_df["domain"].to_numpy()

    def stats(mask, expect_pos: bool):
        n = int(np.sum(mask))
        if n == 0:
            return {"total": 0, "errors": 0, "rate_pct": 0.0}
        errs = int(np.sum(mask & (y_pred == (0 if expect_pos else 1))))
        return {"total": n, "errors": errs, "rate_pct": round(errs / n * 100, 2)}

    return {
        "threshold": round(float(threshold), 4),
        "overall_roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "overall_pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "missed_horns": {
            "hornbase": stats((domains == "hornbase") & (y_true == 1), True),
            "esc50_car_horn": stats(domains == "esc50_horn", True),
            "horn_plus_phone_speech": stats(domains == "horn_plus_phone_speech", True),
        },
        "false_alarms": {
            "hornbase": stats((domains == "hornbase") & (y_true == 0), False),
            "esc50_non_horn": stats(domains == "esc50", False),
            "clean_speech": stats(domains == "speech", False),
            "phone_speech": stats(domains == "phone_speech", False),
            "live_room_block": stats(domains == "live_room", False),
        },
    }


def main():
    set_seeds(SEED)
    cols = ["path", "offset_sec", "is_horn", "session_id", "domain", "sub_class"]

    df_hb_tr, df_hb_va, df_hb_te = build_hornbase_splits()
    df_esc_tr, df_esc_va, df_esc_te, df_esc_horn_te = build_esc50_splits(max_segs_per_clip=2)
    df_sp_tr, df_sp_va, df_sp_te = build_librispeech_splits(clips_per_speaker=18)
    df_rm_tr, df_rm_va, df_rm_te = build_room_splits()

    df_base_tr = pd.concat([df_hb_tr[cols], df_esc_tr[cols], df_sp_tr[cols], df_rm_tr[cols]], ignore_index=True)
    df_base_va = pd.concat([df_hb_va[cols], df_esc_va[cols], df_sp_va[cols], df_rm_va[cols]], ignore_index=True)
    df_base_te = pd.concat([df_hb_te[cols], df_esc_horn_te[cols], df_esc_te[cols], df_sp_te[cols], df_rm_te[cols]], ignore_index=True)

    local_yamnet = PROJECT_ROOT / ".venv-train" / "tfhub_cache" / "9616fd04ec2360621642ef9455b84f4b668e219e"
    yamnet_model = hub.load(str(local_yamnet) if local_yamnet.exists() else "https://tfhub.dev/google/yamnet/1")

    X_tr, y_tr, _, _ = embed_split(
        df_base_tr, df_sp_tr, df_hb_tr[df_hb_tr["is_horn"] == 1], yamnet_model, "train", augment_train=True, seed_offset=1
    )
    X_va, y_va, meta_va, _ = embed_split(
        df_base_va, df_sp_va, df_hb_va[df_hb_va["is_horn"] == 1], yamnet_model, "val", augment_train=False, seed_offset=2
    )
    X_te, y_te, meta_te, test_waveforms = embed_split(
        df_base_te, df_sp_te, df_hb_te[df_hb_te["is_horn"] == 1], yamnet_model, "test", augment_train=False, seed_offset=3
    )

    n_pos = int(np.sum(y_tr == 1))
    n_neg = int(np.sum(y_tr == 0))
    class_weight = {
        0: len(y_tr) / (2.0 * max(1, n_neg)),
        1: len(y_tr) / (2.0 * max(1, n_pos)),
    }
    print(f"\nTrain samples (with 2x vol jitter): pos={n_pos}, neg={n_neg} | class_weight={class_weight}")

    head = build_head(1024)
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss", patience=15, restore_best_weights=True, verbose=1
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5, verbose=1
    )
    head.fit(
        X_tr,
        y_tr,
        validation_data=(X_va, y_va),
        epochs=80,
        batch_size=32,
        class_weight=class_weight,
        callbacks=[early_stop, reduce_lr],
        verbose=2,
    )

    # Select threshold strictly on validation (missed horns <= 5%)
    val_probs = head.predict(X_va, verbose=0).flatten()
    exp3_thr = select_threshold_max_5pct_miss(y_va, val_probs)
    val_rep = breakdown_report(meta_va, val_probs, exp3_thr)
    print(f"\n=== EXP 3 VALIDATION REPORT (thr={exp3_thr:.4f}) ===")
    print(json.dumps(val_rep, indent=2))

    # Save Exp 3 Candidate (DO NOT touch live models/)
    end_to_end = EndToEndHornClassifier(yamnet_model, head)
    exp3_sm_dir = EXP3_OUT_DIR / "osai_horn_yamnet_savedmodel"
    tf.saved_model.save(end_to_end, str(exp3_sm_dir))
    head.save(str(EXP3_OUT_DIR / "osai_horn_head.keras"))
    converter = tf.lite.TFLiteConverter.from_keras_model(head)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    (EXP3_OUT_DIR / "osai_horn_head.tflite").write_bytes(converter.convert())
    (EXP3_OUT_DIR / "model_metadata.json").write_text(
        json.dumps(
            {
                "model_name": "OSAI-YAMNet-Horn-Classifier",
                "version": "3.0.0-exp3-telephony-candidate",
                "preprocessing": {
                    "sample_rate": TARGET_SAMPLE_RATE,
                    "channels": 1,
                    "expected_duration_seconds": 1.0,
                    "expected_samples": EXPECTED_SAMPLES,
                    "max_norm_gain": MAX_NORM_GAIN,
                    "target_peak": TARGET_PEAK,
                },
                "decision_threshold": exp3_thr,
                "class_mapping": {"0": "other", "1": "horn"},
            },
            indent=2,
        )
    )

    # Compare LIVE Exp 2 (models/) vs NEW Exp 3 (models_exp3_telephony/) on IDENTICAL test clips
    live_sm_dir = LIVE_MODEL_DIR / "osai_horn_yamnet_savedmodel"
    live_thr = float(json.loads((LIVE_MODEL_DIR / "model_metadata.json").read_text())["decision_threshold"])

    print("\nScoring LIVE Exp 2 and NEW Exp 3 on identical benchmark waveforms...")
    live_te_probs = score_savedmodel_on_waveforms(live_sm_dir, test_waveforms)
    exp3_te_probs = head.predict(X_te, verbose=0).flatten()

    live_rep = breakdown_report(meta_te, live_te_probs, live_thr)
    exp3_rep = breakdown_report(meta_te, exp3_te_probs, exp3_thr)

    # Score BOTH on test-only real phone call (test_phone_call.wav)
    live_phone = score_wav_1s_slices(live_sm_dir, TEST_PHONE_WAV)
    exp3_phone = score_wav_1s_slices(exp3_sm_dir, TEST_PHONE_WAV)

    # Score BOTH on test-only 2-minute recording (test_session_2min.wav)
    live_2m = score_wav_1s_slices(live_sm_dir, TEST_2MIN_WAV)
    exp3_2m = score_wav_1s_slices(exp3_sm_dir, TEST_2MIN_WAV)

    # Non-horn seconds in 2-min recording: 0..67 and 107..124 (86s); horn-active seconds where live/old/YM agreed
    nh_idx = [i for i in range(len(live_2m)) if i < 68 or i >= 107]
    # Confirmed horn seconds in 2-min recording (from Phase 2 timeline where real phone horns played)
    horn_2m_idx = [68, 69, 71, 72, 73, 74, 80, 81, 82, 83, 84, 85, 86, 90, 91, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106]

    def live_wav_summary(phone_p, two_m_p, thr):
        return {
            "test_phone_call_fa": {
                "total": int(len(phone_p)),
                "errors": int(np.sum(phone_p >= thr)),
                "rate_pct": round(float(np.mean(phone_p >= thr) * 100), 2),
                "max_prob": round(float(np.max(phone_p)), 4),
            },
            "test_2min_non_horn_fa": {
                "total": len(nh_idx),
                "errors": int(np.sum(two_m_p[nh_idx] >= thr)),
                "rate_pct": round(float(np.mean(two_m_p[nh_idx] >= thr) * 100), 2),
            },
            "test_2min_horn_missed": {
                "total": len(horn_2m_idx),
                "errors": int(np.sum(two_m_p[horn_2m_idx] < thr)),
                "rate_pct": round(float(np.mean(two_m_p[horn_2m_idx] < thr) * 100), 2),
            },
        }

    live_rep["real_live_recordings"] = live_wav_summary(live_phone, live_2m, live_thr)
    exp3_rep["real_live_recordings"] = live_wav_summary(exp3_phone, exp3_2m, exp3_thr)

    full = {
        "validation_exp3": val_rep,
        "live_exp2": live_rep,
        "new_exp3": exp3_rep,
    }
    report_path = EXP3_OUT_DIR / "experiment3_results.json"
    report_path.write_text(json.dumps(full, indent=2))

    print("\n=== LIVE EXP 2 vs NEW EXP 3 COMPARISON (IDENTICAL TEST CLIPS) ===")
    print(json.dumps({"live_exp2": live_rep, "new_exp3": exp3_rep}, indent=2))
    print(f"\nCandidate saved to: {EXP3_OUT_DIR} (live models/ UNTOUCHED)")


if __name__ == "__main__":
    main()
