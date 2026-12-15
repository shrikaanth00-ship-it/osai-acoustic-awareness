"""
Experiment 2: Expanded Non-Horn Negative Training & 3-Way Benchmark
- Uses provisional 10x gain cap (MAX_NORM_GAIN = 10.0) identically in training & inference.
- Adds ESC-50 (48 non-horn classes, excluding car_horn & siren) + LibriSpeech dev-clean (speech)
  + chronological live-room time blocks across Train, Val, and Test with strict source/speaker/session grouping.
- Holds ESC-50 car_horn out as a bonus cross-dataset horn test set.
- Applies post-normalization random volume scaling equally to horns and non-horns in TRAIN only,
  with balanced class weights.
- Picks operating threshold strictly on validation data (missed horns <= 5%).
- Compares Old v1 vs YAMNet built-in #302 vs New Exp 2 Candidate on IDENTICAL held-out test clips,
  reporting false alarms separately for HornBase, ESC-50 (overall + per class), speech, and live room mic.
- Saves candidate model to models_exp2_candidate/ WITHOUT overwriting models/ or models_backup_v1/.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import tensorflow as tf
import tensorflow_hub as hub
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from tensorflow.keras import callbacks, layers, regularizers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SEED = 42
TARGET_SR = 16000
EXPECTED_SAMPLES = 16000
TARGET_PEAK = 0.95
MAX_NORM_GAIN = 10.0
MIN_SEGMENT_RMS = 0.005  # Drop near-silent 1 s segments from ESC-50 / LibriSpeech
YAMNET_HORN_CLASS_IDX = 302  # "Vehicle horn, car horn, honking"

HORNBASE_ROOT = PROJECT_ROOT / "HornBase - A Car Horns Dataset"
HORNBASE_AUDIO_DIR = HORNBASE_ROOT / "Dataset"
ESC50_ROOT = PROJECT_ROOT / "data" / "datasets" / "ESC-50-master"
LIBRISPEECH_ROOT = PROJECT_ROOT / "data" / "datasets" / "LibriSpeech" / "dev-clean"
ROOM_CLIPS_DIR = PROJECT_ROOT / "data" / "live_recordings" / "negatives" / "session_room_rev_01"

BACKUP_V1_DIR = PROJECT_ROOT / "models_backup_v1"
EXP2_OUT_DIR = PROJECT_ROOT / "models_exp2_candidate"
EXP2_OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seeds(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def extract_vehicle_session(fname: str) -> str:
    clean = fname[1:] if fname.startswith("_") else fname
    parts = clean.split("_")
    return f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else "unknown"


def preprocess_array(waveform: np.ndarray, sr: int, max_norm_gain: float | None) -> np.ndarray:
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = np.mean(waveform, axis=1)
    if sr != TARGET_SR:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=TARGET_SR)
    peak = float(np.max(np.abs(waveform))) if waveform.size > 0 else 0.0
    if peak > 0.0:
        gain = (TARGET_PEAK / peak) if max_norm_gain is None else min(TARGET_PEAK / peak, max_norm_gain)
        waveform = waveform * gain
    if len(waveform) < EXPECTED_SAMPLES:
        waveform = np.pad(waveform, (0, EXPECTED_SAMPLES - len(waveform)), mode="constant")
    elif len(waveform) > EXPECTED_SAMPLES:
        waveform = waveform[:EXPECTED_SAMPLES]
    return waveform.astype(np.float32)


def load_segment_raw(path: str, offset_sec: float = 0.0, duration_sec: float = 1.0) -> tuple[np.ndarray, int]:
    info = sf.info(path)
    sr = int(info.samplerate)
    start_frame = int(round(offset_sec * sr))
    num_frames = int(round(duration_sec * sr))
    data, sr = sf.read(path, start=start_frame, frames=num_frames, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    return data, int(sr)


def build_hornbase_splits():
    df_hb = pd.read_csv(HORNBASE_ROOT / "hornbase.csv")
    df_hb["is_horn"] = (df_hb["class"] == "horn").astype(int)
    df_hb["session_id"] = df_hb["file"].apply(extract_vehicle_session)
    df_hb["path"] = df_hb["file"].apply(lambda f: str(HORNBASE_AUDIO_DIR / f))
    df_hb["offset_sec"] = 0.0
    df_hb["domain"] = "hornbase"
    df_hb["sub_class"] = df_hb["class"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df_hb, groups=df_hb["session_id"]))
    df_tr = df_hb.iloc[tr_idx].copy().reset_index(drop=True)
    df_te = df_hb.iloc[te_idx].copy().reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    t_idx, v_idx = next(gss_val.split(df_tr, groups=df_tr["session_id"]))
    df_va = df_tr.iloc[v_idx].copy().reset_index(drop=True)
    df_tr = df_tr.iloc[t_idx].copy().reset_index(drop=True)
    return df_tr, df_va, df_te


def build_esc50_splits(max_segs_per_clip: int = 2):
    """
    Loads ESC-50:
      - Excludes 'car_horn' and 'siren' from negatives.
      - Holds 'car_horn' out as a bonus cross-dataset positive horn test set.
      - Cuts each 5 s clip into 1 s segments, drops near-silent segments (RMS < 0.005).
      - Keeps all segments from one source recording (`src_file`) in the same split
        (folds 1,2,3 -> train; fold 4 -> val; fold 5 -> test; verified zero src_file overlap).
    """
    meta = pd.read_csv(ESC50_ROOT / "meta" / "esc50.csv")
    audio_dir = ESC50_ROOT / "audio"

    # Verify ESC-50 folds have zero src_file overlap across train/val/test
    f_tr = set(meta[meta["fold"].isin([1, 2, 3])]["src_file"])
    f_va = set(meta[meta["fold"] == 4]["src_file"])
    f_te = set(meta[meta["fold"] == 5]["src_file"])
    # If any src_file appears across folds, assign each src_file deterministically to one split
    src_to_split = {}
    for _, r in meta.iterrows():
        sf_id = r["src_file"]
        if sf_id not in src_to_split:
            fold = int(r["fold"])
            src_to_split[sf_id] = "train" if fold in (1, 2, 3) else ("val" if fold == 4 else "test")

    splits = {"train": [], "val": [], "test": [], "esc50_horn_test": []}

    for _, r in meta.iterrows():
        cat = str(r["category"])
        wav_path = audio_dir / str(r["filename"])
        if not wav_path.exists():
            continue

        if cat == "siren":
            continue  # Excluded

        data, sr = sf.read(str(wav_path), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)

        # Slice into non-overlapping 1.0 s segments, drop near-silent
        n_secs = len(data) // sr
        active_offsets = []
        for s_i in range(n_secs):
            seg = data[s_i * sr : (s_i + 1) * sr]
            rms = float(np.sqrt(np.mean(np.square(seg))))
            if rms >= MIN_SEGMENT_RMS:
                active_offsets.append((float(s_i), rms))

        if not active_offsets:
            continue

        # Sort by energy descending and keep top `max_segs_per_clip` active 1 s segments
        active_offsets.sort(key=lambda x: x[1], reverse=True)
        chosen = sorted(off for off, _ in active_offsets[:max_segs_per_clip])

        if cat == "car_horn":
            for off in chosen:
                splits["esc50_horn_test"].append(
                    {
                        "path": str(wav_path),
                        "offset_sec": off,
                        "is_horn": 1,
                        "session_id": f"esc50_{r['src_file']}",
                        "domain": "esc50_horn",
                        "sub_class": "car_horn",
                    }
                )
        else:
            sp = src_to_split[r["src_file"]]
            for off in chosen:
                splits[sp].append(
                    {
                        "path": str(wav_path),
                        "offset_sec": off,
                        "is_horn": 0,
                        "session_id": f"esc50_{r['src_file']}",
                        "domain": "esc50",
                        "sub_class": cat,
                    }
                )

    # Assert strict zero src_file leakage
    tr_ids = {x["session_id"] for x in splits["train"]}
    va_ids = {x["session_id"] for x in splits["val"]}
    te_ids = {x["session_id"] for x in splits["test"]}
    assert not (tr_ids & va_ids) and not (tr_ids & te_ids) and not (va_ids & te_ids)

    return (
        pd.DataFrame(splits["train"]),
        pd.DataFrame(splits["val"]),
        pd.DataFrame(splits["test"]),
        pd.DataFrame(splits["esc50_horn_test"]),
    )


def build_librispeech_splits(clips_per_speaker: int = 18):
    """
    Loads LibriSpeech dev-clean grouped strictly by speaker_id (40 speakers -> 24 train / 8 val / 8 test).
    Cuts utterances into non-overlapping 1 s segments and drops near-silent segments (RMS < 0.005).
    """
    speaker_dirs = sorted([d for d in LIBRISPEECH_ROOT.iterdir() if d.is_dir()])
    rng = random.Random(SEED)
    rng.shuffle(speaker_dirs)

    n = len(speaker_dirs)
    n_te = max(1, round(n * 0.20))
    n_va = max(1, round(n * 0.20))
    te_spks = speaker_dirs[:n_te]
    va_spks = speaker_dirs[n_te : n_te + n_va]
    tr_spks = speaker_dirs[n_te + n_va :]

    def collect(spk_list):
        rows = []
        for spk_dir in spk_list:
            spk_id = spk_dir.name
            flacs = sorted(spk_dir.rglob("*.flac"))
            spk_rows = []
            for fpath in flacs:
                if len(spk_rows) >= clips_per_speaker:
                    break
                data, sr = sf.read(str(fpath), dtype="float32")
                if data.ndim > 1:
                    data = np.mean(data, axis=1)
                n_secs = len(data) // sr
                for s_i in range(n_secs):
                    if len(spk_rows) >= clips_per_speaker:
                        break
                    seg = data[s_i * sr : (s_i + 1) * sr]
                    rms = float(np.sqrt(np.mean(np.square(seg))))
                    if rms >= MIN_SEGMENT_RMS:
                        spk_rows.append(
                            {
                                "path": str(fpath),
                                "offset_sec": float(s_i),
                                "is_horn": 0,
                                "session_id": f"libri_spk_{spk_id}",
                                "domain": "speech",
                                "sub_class": "speech",
                            }
                        )
            rows.extend(spk_rows)
        return pd.DataFrame(rows)

    df_tr = collect(tr_spks)
    df_va = collect(va_spks)
    df_te = collect(te_spks)

    assert not (set(df_tr["session_id"]) & set(df_va["session_id"]))
    assert not (set(df_tr["session_id"]) & set(df_te["session_id"]))
    assert not (set(df_va["session_id"]) & set(df_te["session_id"]))
    return df_tr, df_va, df_te


def build_room_splits():
    room_wavs = sorted(ROOM_CLIPS_DIR.glob("*.wav"))
    assert len(room_wavs) == 56, f"Expected 56 room clips, found {len(room_wavs)}"

    def make_df(paths, block_name):
        return pd.DataFrame(
            [
                {
                    "path": str(p),
                    "offset_sec": 0.0,
                    "is_horn": 0,
                    "session_id": f"room_rev_{block_name}",
                    "domain": "live_room",
                    "sub_class": "room_mic",
                }
                for p in paths
            ]
        )

    return (
        make_df(room_wavs[0:26], "train_block"),
        make_df(room_wavs[28:40], "val_block"),
        make_df(room_wavs[42:56], "test_block"),
    )


def extract_embeddings_and_yamnet(
    df: pd.DataFrame,
    yamnet_model,
    max_norm_gain: float | None,
    augment_volume: bool = False,
    rng: np.random.Generator | None = None,
):
    embs = []
    labels = []
    yamnet_302 = []
    total = len(df)
    for idx, row in df.iterrows():
        raw, sr = load_segment_raw(row["path"], offset_sec=float(row["offset_sec"]), duration_sec=1.0)
        wave = preprocess_array(raw, sr, max_norm_gain=max_norm_gain)
        scores, emb, _ = yamnet_model(wave)
        embs.append(tf.reduce_mean(emb, axis=0).numpy())
        labels.append(int(row["is_horn"]))
        yamnet_302.append(float(tf.reduce_max(scores[:, YAMNET_HORN_CLASS_IDX]).numpy()))

        if augment_volume and rng is not None:
            # Post-normalization random volume scaling (log-uniform in [0.20, 1.00])
            # Applied equally to both horns and non-horns
            scale = float(10.0 ** rng.uniform(-0.7, 0.0))
            aug_wave = (wave * scale).astype(np.float32)
            _, emb_aug, _ = yamnet_model(aug_wave)
            embs.append(tf.reduce_mean(emb_aug, axis=0).numpy())
            labels.append(int(row["is_horn"]))

        if (idx + 1) % 500 == 0 or (idx + 1) == total:
            print(f"  Embedded {idx + 1}/{total} clips ({(idx + 1) / total * 100:.1f}%)")

    return (
        np.array(embs, dtype=np.float32),
        np.array(labels, dtype=np.int32),
        np.array(yamnet_302, dtype=np.float32),
    )


def build_head(input_dim: int = 1024) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="yamnet_embedding_input"),
            layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(0.001), name="dense_128"),
            layers.BatchNormalization(name="bn_1"),
            layers.Dropout(0.40, name="dropout_1"),
            layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(0.001), name="dense_32"),
            layers.BatchNormalization(name="bn_2"),
            layers.Dropout(0.20, name="dropout_2"),
            layers.Dense(1, activation="sigmoid", name="horn_probability"),
        ],
        name="osai_horn_head",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


class EndToEndHornClassifier(tf.Module):
    def __init__(self, yamnet_layer, head_model):
        super().__init__()
        self.yamnet = yamnet_layer
        self.head = head_model

    @tf.function(
        input_signature=[tf.TensorSpec(shape=[None], dtype=tf.float32, name="audio_waveform")]
    )
    def __call__(self, audio_waveform):
        _, embeddings, _ = self.yamnet(audio_waveform)
        clip_embedding = tf.reduce_mean(embeddings, axis=0, keepdims=True)
        prob = self.head(clip_embedding, training=False)
        return {"horn_probability": prob[0, 0]}


def select_threshold_max_5pct_miss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    valid_idxs = [i for i, r in enumerate(recalls[:-1]) if r >= 0.95]
    if valid_idxs:
        best_idx = max(valid_idxs, key=lambda i: float(thresholds[i]))
        return float(thresholds[best_idx])
    return float(thresholds[0]) if len(thresholds) else 0.5


def evaluate_breakdown(df_test: pd.DataFrame, probs: np.ndarray, threshold: float) -> dict:
    y_true = df_test["is_horn"].to_numpy(dtype=np.int32)
    y_pred = (probs >= threshold).astype(np.int32)
    domains = df_test["domain"].to_numpy()
    sub_classes = df_test["sub_class"].to_numpy()

    def bin_stats(mask, positive_expected: bool):
        n = int(np.sum(mask))
        if n == 0:
            return {"total": 0, "errors": 0, "rate_pct": 0.0}
        if positive_expected:
            errs = int(np.sum(mask & (y_pred == 0)))
        else:
            errs = int(np.sum(mask & (y_pred == 1)))
        return {"total": n, "errors": errs, "rate_pct": round(errs / n * 100, 2)}

    hb_pos = bin_stats((domains == "hornbase") & (y_true == 1), True)
    hb_neg = bin_stats((domains == "hornbase") & (y_true == 0), False)
    esc_pos = bin_stats(domains == "esc50_horn", True)
    esc_neg = bin_stats(domains == "esc50", False)
    speech_neg = bin_stats(domains == "speech", False)
    room_neg = bin_stats(domains == "live_room", False)

    # Per-class ESC-50 non-horn false alarms
    esc_per_class = {}
    esc_mask = domains == "esc50"
    for cls in sorted(set(sub_classes[esc_mask])):
        cmask = esc_mask & (sub_classes == cls)
        st = bin_stats(cmask, False)
        esc_per_class[str(cls)] = st

    overall_horns = bin_stats(y_true == 1, True)
    overall_non_horns = bin_stats(y_true == 0, False)

    return {
        "threshold": round(float(threshold), 4),
        "overall_roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "overall_pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "overall_missed_horns": overall_horns,
        "overall_false_alarms": overall_non_horns,
        "by_source": {
            "hornbase_missed_horns": hb_pos,
            "hornbase_false_alarms": hb_neg,
            "esc50_car_horn_missed": esc_pos,
            "esc50_non_horn_false_alarms": esc_neg,
            "speech_false_alarms": speech_neg,
            "live_room_false_alarms": room_neg,
        },
        "esc50_per_class_false_alarms": esc_per_class,
    }


def main():
    set_seeds(SEED)
    cols = ["path", "offset_sec", "is_horn", "session_id", "domain", "sub_class"]

    df_hb_tr, df_hb_va, df_hb_te = build_hornbase_splits()
    df_esc_tr, df_esc_va, df_esc_te, df_esc_horn_te = build_esc50_splits(max_segs_per_clip=2)
    df_sp_tr, df_sp_va, df_sp_te = build_librispeech_splits(clips_per_speaker=18)
    df_rm_tr, df_rm_va, df_rm_te = build_room_splits()

    df_train = pd.concat([df_hb_tr[cols], df_esc_tr[cols], df_sp_tr[cols], df_rm_tr[cols]], ignore_index=True)
    df_val = pd.concat([df_hb_va[cols], df_esc_va[cols], df_sp_va[cols], df_rm_va[cols]], ignore_index=True)
    df_test = pd.concat(
        [df_hb_te[cols], df_esc_horn_te[cols], df_esc_te[cols], df_sp_te[cols], df_rm_te[cols]],
        ignore_index=True,
    )

    print("=== EXPERIMENT 2 SPLIT SUMMARY (STRICT ZERO LEAKAGE) ===")
    for name, d in [("Train", df_train), ("Val  ", df_val), ("Test ", df_test)]:
        counts = d["domain"].value_counts().to_dict()
        print(f"{name}: total={len(d)} | horns={int(d['is_horn'].sum())} | non-horns={int((d['is_horn']==0).sum())} | {counts}")

    local_yamnet = PROJECT_ROOT / ".venv-train" / "tfhub_cache" / "9616fd04ec2360621642ef9455b84f4b668e219e"
    yamnet_model = hub.load(str(local_yamnet) if local_yamnet.exists() else "https://tfhub.dev/google/yamnet/1")

    rng = np.random.default_rng(SEED)
    print("\nExtracting TRAIN embeddings (10x gain cap + post-norm volume jitter)...")
    X_tr, y_tr, _ = extract_embeddings_and_yamnet(
        df_train, yamnet_model, max_norm_gain=MAX_NORM_GAIN, augment_volume=True, rng=rng
    )
    print("\nExtracting VAL embeddings (10x gain cap)...")
    X_va, y_va, yamnet_va_302 = extract_embeddings_and_yamnet(
        df_val, yamnet_model, max_norm_gain=MAX_NORM_GAIN, augment_volume=False
    )
    print("\nExtracting TEST embeddings (10x gain cap)...")
    X_te, y_te, yamnet_te_302 = extract_embeddings_and_yamnet(
        df_test, yamnet_model, max_norm_gain=MAX_NORM_GAIN, augment_volume=False
    )

    # Balanced class weights
    n_pos = int(np.sum(y_tr == 1))
    n_neg = int(np.sum(y_tr == 0))
    class_weight = {
        0: len(y_tr) / (2.0 * max(1, n_neg)),
        1: len(y_tr) / (2.0 * max(1, n_pos)),
    }
    print(f"\nTrain samples (with 2x volume jitter): pos={n_pos}, neg={n_neg} | class_weight={class_weight}")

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

    # Threshold selection strictly on VALIDATION (<=5% missed horns)
    val_probs = head.predict(X_va, verbose=0).flatten()
    exp2_thr = select_threshold_max_5pct_miss(y_va, val_probs)
    yamnet_thr = select_threshold_max_5pct_miss(y_va, yamnet_va_302)

    val_report = evaluate_breakdown(df_val, val_probs, exp2_thr)
    print(f"\n=== EXP 2 VALIDATION REPORT (thr={exp2_thr:.4f}) ===")
    print(json.dumps(val_report["by_source"], indent=2))

    # Score New Exp 2 Candidate on IDENTICAL test clips
    exp2_test_probs = head.predict(X_te, verbose=0).flatten()
    exp2_test_report = evaluate_breakdown(df_test, exp2_test_probs, exp2_thr)

    # Score YAMNet built-in #302 on IDENTICAL test clips
    yamnet_test_report = evaluate_breakdown(df_test, yamnet_te_302, yamnet_thr)

    # Score Old v1 Backup Model (models_backup_v1, uncapped peak norm, thr=0.1964) on IDENTICAL test clips
    print("\nScoring Old v1 backup model on identical test clips...")
    old_sm = tf.saved_model.load(str(BACKUP_V1_DIR / "osai_horn_yamnet_savedmodel"))
    old_infer = old_sm.signatures.get("serving_default")
    old_thr = float(json.loads((BACKUP_V1_DIR / "model_metadata.json").read_text())["decision_threshold"])
    old_probs = []
    for _, row in df_test.iterrows():
        raw, sr = load_segment_raw(row["path"], offset_sec=float(row["offset_sec"]), duration_sec=1.0)
        w_old = preprocess_array(raw, sr, max_norm_gain=None)
        t_old = tf.constant(w_old, dtype=tf.float32)
        out = old_infer(audio_waveform=t_old) if old_infer is not None else old_sm(t_old)
        old_probs.append(float(out["horn_probability"].numpy()))
    old_probs = np.array(old_probs, dtype=np.float32)
    old_test_report = evaluate_breakdown(df_test, old_probs, old_thr)

    # Save Exp 2 Candidate Model (DO NOT overwrite models/ or models_backup_v1/)
    end_to_end = EndToEndHornClassifier(yamnet_model, head)
    tf.saved_model.save(end_to_end, str(EXP2_OUT_DIR / "osai_horn_yamnet_savedmodel"))
    head.save(str(EXP2_OUT_DIR / "osai_horn_head.keras"))

    converter = tf.lite.TFLiteConverter.from_keras_model(head)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    (EXP2_OUT_DIR / "osai_horn_head.tflite").write_bytes(converter.convert())

    full_report = {
        "provisional_gain_cap": "10x",
        "validation_summary": {
            "exp2_candidate": val_report,
        },
        "test_comparison_identical_clips": {
            "old_v1_uncapped": old_test_report,
            "yamnet_builtin_302_10x": yamnet_test_report,
            "exp2_candidate_10x": exp2_test_report,
        },
    }
    report_path = EXP2_OUT_DIR / "experiment2_results.json"
    report_path.write_text(json.dumps(full_report, indent=2))

    # Save candidate metadata (ready to promote to models/ only after user tests on new 2-min recording)
    metadata = {
        "model_name": "OSAI-YAMNet-Horn-Classifier",
        "version": "2.0.0-exp2-candidate",
        "preprocessing": {
            "sample_rate": TARGET_SR,
            "channels": 1,
            "expected_duration_seconds": 1.0,
            "expected_samples": EXPECTED_SAMPLES,
            "max_norm_gain": MAX_NORM_GAIN,
            "target_peak": TARGET_PEAK,
        },
        "decision_threshold": exp2_thr,
        "class_mapping": {"0": "other", "1": "horn"},
    }
    (EXP2_OUT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    print("\n=== HELD-OUT TEST COMPARISON ON IDENTICAL CLIPS ===")
    for label, rep in [
        ("OLD v1 (uncapped)", old_test_report),
        ("YAMNet #302 (10x)", yamnet_test_report),
        ("EXP 2 NEW (10x)  ", exp2_test_report),
    ]:
        bs = rep["by_source"]
        print(
            f"{label} | thr={rep['threshold']:.4f} | AUC={rep['overall_roc_auc']:.4f} | "
            f"HB miss={bs['hornbase_missed_horns']['errors']}/{bs['hornbase_missed_horns']['total']} | "
            f"ESC50-horn miss={bs['esc50_car_horn_missed']['errors']}/{bs['esc50_car_horn_missed']['total']} | "
            f"HB FA={bs['hornbase_false_alarms']['errors']}/{bs['hornbase_false_alarms']['total']} | "
            f"ESC50 FA={bs['esc50_non_horn_false_alarms']['errors']}/{bs['esc50_non_horn_false_alarms']['total']} | "
            f"Speech FA={bs['speech_false_alarms']['errors']}/{bs['speech_false_alarms']['total']} | "
            f"Room FA={bs['live_room_false_alarms']['errors']}/{bs['live_room_false_alarms']['total']}"
        )
    print(f"\nCandidate saved to: {EXP2_OUT_DIR} (live models/ untouched)")
    print(f"Full report saved to: {report_path}")


if __name__ == "__main__":
    main()
