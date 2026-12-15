"""
Experiment 1: Controlled Gain-Cap Ablation (3x, 10x, 30x)
- Compares MAX_NORM_GAIN in [3.0, 10.0, 30.0] strictly on validation data.
- Applies random volume augmentation (post-normalization) to both horns and non-horns in TRAIN only.
- Splits the 56 live-mic room+rev clips into 3 chronological time blocks (Train / Val / Test)
  with 2-second boundary gaps dropped between blocks (zero overlap).
- Uses balanced class weights during training.
- Selects operating threshold on validation to keep missed horns <= 5% (val recall >= 95%)
  while minimizing false alarms (highest valid threshold).
- Compares winning gain-cap model vs Old v1 (models_backup_v1) vs YAMNet built-in AudioSet horn class.
- Does NOT overwrite models/ or models_backup_v1/.
"""

import json
import random
import sys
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
GAIN_CAPS = [3.0, 10.0, 30.0]

# AudioSet class indices in YAMNet's 521-class output:
# 308 = "Vehicle horn, car horn, honking"
YAMNET_HORN_CLASS_IDX = 308

DATASET_ROOT = PROJECT_ROOT / "HornBase - A Car Horns Dataset"
AUDIO_DIR = DATASET_ROOT / "Dataset"
ROOM_CLIPS_DIR = PROJECT_ROOT / "data" / "live_recordings" / "negatives" / "session_room_rev_01"
BACKUP_V1_DIR = PROJECT_ROOT / "models_backup_v1"
EXP1_OUT_DIR = PROJECT_ROOT / "models_exp1_ablation"
EXP1_OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seeds(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def extract_vehicle_session(fname: str) -> str:
    clean = fname[1:] if fname.startswith("_") else fname
    parts = clean.split("_")
    return f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else "unknown"


def preprocess_with_gain_cap(
    file_path: str, max_norm_gain: float | None
) -> np.ndarray:
    """
    Loads audio as 16 kHz mono float32, applies peak normalization capped at
    `max_norm_gain` (or uncapped if None), and pads/trims to 1.0 s (16000 samples).
    """
    waveform, sr = sf.read(file_path, dtype="float32")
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


def load_splits():
    # 1. HornBase zero-leakage vehicle split
    df_hb = pd.read_csv(DATASET_ROOT / "hornbase.csv")
    df_hb["is_horn"] = (df_hb["class"] == "horn").astype(int)
    df_hb["session_id"] = df_hb["file"].apply(extract_vehicle_session)
    df_hb["path"] = df_hb["file"].apply(lambda f: str(AUDIO_DIR / f))
    df_hb["domain"] = "hornbase"

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df_hb, groups=df_hb["session_id"]))
    df_hb_tr = df_hb.iloc[tr_idx].copy().reset_index(drop=True)
    df_hb_te = df_hb.iloc[te_idx].copy().reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    t_idx, v_idx = next(gss_val.split(df_hb_tr, groups=df_hb_tr["session_id"]))
    df_hb_va = df_hb_tr.iloc[v_idx].copy().reset_index(drop=True)
    df_hb_tr = df_hb_tr.iloc[t_idx].copy().reset_index(drop=True)

    # 2. Existing 56 live-mic room+rev clips split into 3 chronological time blocks
    #    with 2 full clips (2.0 s) dropped at each boundary to eliminate any overlap.
    room_wavs = sorted(ROOM_CLIPS_DIR.glob("*.wav"))
    assert len(room_wavs) == 56, f"Expected 56 room clips, found {len(room_wavs)}"

    def make_room_df(paths, block_name):
        return pd.DataFrame(
            [
                {
                    "path": str(p),
                    "is_horn": 0,
                    "session_id": f"room_rev_{block_name}",
                    "domain": "live_room",
                }
                for p in paths
            ]
        )

    df_room_tr = make_room_df(room_wavs[0:26], "train_block")   # 26 clips
    # drop room_wavs[26:28] (2.0s boundary buffer)
    df_room_va = make_room_df(room_wavs[28:40], "val_block")    # 12 clips
    # drop room_wavs[40:42] (2.0s boundary buffer)
    df_room_te = make_room_df(room_wavs[42:56], "test_block")   # 14 clips

    cols = ["path", "is_horn", "session_id", "domain"]
    df_train = pd.concat([df_hb_tr[cols], df_room_tr[cols]], ignore_index=True)
    df_val = pd.concat([df_hb_va[cols], df_room_va[cols]], ignore_index=True)
    df_test_hb = df_hb_te[cols].reset_index(drop=True)
    df_test_room = df_room_te[cols].reset_index(drop=True)
    return df_train, df_val, df_test_hb, df_test_room


def extract_embeddings_and_yamnet_scores(
    df: pd.DataFrame,
    yamnet_model,
    max_norm_gain: float | None,
    augment_volume: bool = False,
    rng: np.random.Generator | None = None,
):
    embs = []
    labels = []
    yamnet_horn_probs = []

    for _, row in df.iterrows():
        base_wave = preprocess_with_gain_cap(row["path"], max_norm_gain=max_norm_gain)
        scores, emb, _ = yamnet_model(base_wave)
        embs.append(tf.reduce_mean(emb, axis=0).numpy())
        labels.append(int(row["is_horn"]))
        yamnet_horn_probs.append(float(tf.reduce_max(scores[:, YAMNET_HORN_CLASS_IDX]).numpy()))

        if augment_volume and rng is not None:
            # Post-normalization random volume scaling (log-uniform in [0.20, 1.00])
            # Applied equally to both horns and non-horns so volume doesn't leak class
            scale = float(10.0 ** rng.uniform(-0.7, 0.0))
            aug_wave = (base_wave * scale).astype(np.float32)
            _, emb_aug, _ = yamnet_model(aug_wave)
            embs.append(tf.reduce_mean(emb_aug, axis=0).numpy())
            labels.append(int(row["is_horn"]))

    return (
        np.array(embs, dtype=np.float32),
        np.array(labels, dtype=np.int32),
        np.array(yamnet_horn_probs, dtype=np.float32),
    )


def build_head(input_dim: int = 1024) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="yamnet_embedding_input"),
            layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(0.40),
            layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(0.20),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def select_threshold_max_5pct_miss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Choose the HIGHEST threshold on validation data that keeps missed horns <= 5%
    (i.e. recall >= 0.95), minimizing false alarms at that recall target.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    valid_idxs = [i for i, r in enumerate(recalls[:-1]) if r >= 0.95]
    if valid_idxs:
        # Highest threshold among those with recall >= 0.95 -> lowest FPR
        best_idx = max(valid_idxs, key=lambda i: float(thresholds[i]))
        return float(thresholds[best_idx])
    # Fallback if 95% recall is unreachable at any non-zero threshold
    return float(thresholds[0]) if len(thresholds) else 0.5


def summarize_errors(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, domains: np.ndarray):
    y_pred = (y_prob >= threshold).astype(int)
    n_horn = int(np.sum(y_true == 1))
    n_non_horn = int(np.sum(y_true == 0))
    missed_horns = int(np.sum((y_true == 1) & (y_pred == 0)))
    false_alarms = int(np.sum((y_true == 0) & (y_pred == 1)))

    room_mask = domains == "live_room"
    n_room = int(np.sum(room_mask))
    room_fa = int(np.sum(room_mask & (y_pred == 1)))

    hb_neg_mask = (domains == "hornbase") & (y_true == 0)
    n_hb_neg = int(np.sum(hb_neg_mask))
    hb_fa = int(np.sum(hb_neg_mask & (y_pred == 1)))

    has_both = len(np.unique(y_true)) == 2
    return {
        "threshold": round(float(threshold), 4),
        "horns_total": n_horn,
        "missed_horns": missed_horns,
        "missed_horn_rate": round(missed_horns / n_horn * 100, 2) if n_horn else 0.0,
        "non_horns_total": n_non_horn,
        "false_alarms": false_alarms,
        "false_alarm_rate": round(false_alarms / n_non_horn * 100, 2) if n_non_horn else 0.0,
        "hb_neg_total": n_hb_neg,
        "hb_false_alarms": hb_fa,
        "room_total": n_room,
        "room_false_alarms": room_fa,
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_both else None,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if has_both else None,
    }


def main():
    set_seeds(SEED)
    df_train, df_val, df_test_hb, df_test_room = load_splits()
    df_test_combined = pd.concat([df_test_hb, df_test_room], ignore_index=True)

    print("=== EXPERIMENT 1 DATA SPLITS ===")
    print(f"Train : {len(df_train)} clips (HornBase={sum(df_train['domain']=='hornbase')}, LiveRoom={sum(df_train['domain']=='live_room')}) -> 2x with post-norm volume jitter")
    print(f"Val   : {len(df_val)} clips (HornBase={sum(df_val['domain']=='hornbase')}, LiveRoom={sum(df_val['domain']=='live_room')})")
    print(f"Test  : {len(df_test_combined)} clips (HornBase={len(df_test_hb)}, LiveRoom={len(df_test_room)})")

    local_yamnet = PROJECT_ROOT / ".venv-train" / "tfhub_cache" / "9616fd04ec2360621642ef9455b84f4b668e219e"
    yamnet_model = hub.load(str(local_yamnet) if local_yamnet.exists() else "https://tfhub.dev/google/yamnet/1")

    val_results = {}
    trained_heads = {}
    test_cache = {}

    for gain_cap in GAIN_CAPS:
        print(f"\n================ GAIN CAP: {gain_cap:.0f}x ================")
        set_seeds(SEED)
        rng = np.random.default_rng(SEED)

        X_tr, y_tr, _ = extract_embeddings_and_yamnet_scores(
            df_train, yamnet_model, max_norm_gain=gain_cap, augment_volume=True, rng=rng
        )
        X_va, y_va, yamnet_va_probs = extract_embeddings_and_yamnet_scores(
            df_val, yamnet_model, max_norm_gain=gain_cap, augment_volume=False
        )
        X_te, y_te, yamnet_te_probs = extract_embeddings_and_yamnet_scores(
            df_test_combined, yamnet_model, max_norm_gain=gain_cap, augment_volume=False
        )

        n_pos = int(np.sum(y_tr == 1))
        n_neg = int(np.sum(y_tr == 0))
        class_weight = {
            0: len(y_tr) / (2.0 * max(1, n_neg)),
            1: len(y_tr) / (2.0 * max(1, n_pos)),
        }

        head = build_head(1024)
        early_stop = callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True, verbose=0
        )
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5, verbose=0
        )
        head.fit(
            X_tr,
            y_tr,
            validation_data=(X_va, y_va),
            epochs=80,
            batch_size=32,
            class_weight=class_weight,
            callbacks=[early_stop, reduce_lr],
            verbose=0,
        )

        val_probs = head.predict(X_va, verbose=0).flatten()
        thr = select_threshold_max_5pct_miss(y_va, val_probs)
        val_summary = summarize_errors(y_va, val_probs, thr, df_val["domain"].to_numpy())

        # Also score YAMNet's built-in AudioSet horn class on the same validation set
        yamnet_thr = select_threshold_max_5pct_miss(y_va, yamnet_va_probs)
        yamnet_val_summary = summarize_errors(
            y_va, yamnet_va_probs, yamnet_thr, df_val["domain"].to_numpy()
        )

        print(f"VAL (OSAI {gain_cap:.0f}x): {val_summary}")
        print(f"VAL (YAMNet-308 {gain_cap:.0f}x): {yamnet_val_summary}")

        val_results[gain_cap] = {
            "osai_val": val_summary,
            "yamnet_val": yamnet_val_summary,
        }
        trained_heads[gain_cap] = head
        test_cache[gain_cap] = (X_te, y_te, yamnet_te_probs, thr, yamnet_thr)

    # Pick winning gain cap STRICTLY on validation data:
    # lowest validation false_alarm_rate (at <=5% missed horns), tie-broken by highest val PR-AUC
    winner_gain = min(
        GAIN_CAPS,
        key=lambda g: (
            val_results[g]["osai_val"]["false_alarm_rate"],
            -(val_results[g]["osai_val"]["pr_auc"] or 0.0),
        ),
    )
    print(f"\n>>> WINNER SELECTED STRICTLY ON VALIDATION DATA: {winner_gain:.0f}x <<<")

    # Evaluate Winner on Held-Out Test Sets
    X_te, y_te, yamnet_te_probs, win_thr, yamnet_win_thr = test_cache[winner_gain]
    win_head = trained_heads[winner_gain]
    win_test_probs = win_head.predict(X_te, verbose=0).flatten()
    domains_te = df_test_combined["domain"].to_numpy()

    winner_test_summary = summarize_errors(y_te, win_test_probs, win_thr, domains_te)
    yamnet_test_summary = summarize_errors(y_te, yamnet_te_probs, yamnet_win_thr, domains_te)

    # Evaluate Old v1 Backup Model (models_backup_v1) on the EXACT SAME Held-Out Test Sets
    old_sm = tf.saved_model.load(str(BACKUP_V1_DIR / "osai_horn_yamnet_savedmodel"))
    old_infer = old_sm.signatures.get("serving_default")
    old_thr = float(json.loads((BACKUP_V1_DIR / "model_metadata.json").read_text())["decision_threshold"])
    old_probs = []
    for path in df_test_combined["path"]:
        w_old = preprocess_with_gain_cap(path, max_norm_gain=None)  # uncapped v1 peak norm
        t_old = tf.constant(w_old, dtype=tf.float32)
        out = old_infer(audio_waveform=t_old) if old_infer is not None else old_sm(t_old)
        old_probs.append(float(out["horn_probability"].numpy()))
    old_probs = np.array(old_probs, dtype=np.float32)
    old_test_summary = summarize_errors(y_te, old_probs, old_thr, domains_te)

    report = {
        "validation_ablation": {f"{g:.0f}x": val_results[g] for g in GAIN_CAPS},
        "selected_gain_cap": f"{winner_gain:.0f}x",
        "held_out_test_comparison": {
            "old_v1_uncapped": old_test_summary,
            f"yamnet_builtin_308_{winner_gain:.0f}x": yamnet_test_summary,
            f"exp1_winner_{winner_gain:.0f}x": winner_test_summary,
        },
    }
    report_path = EXP1_OUT_DIR / "experiment1_results.json"
    report_path.write_text(json.dumps(report, indent=2))

    print("\n=== HELD-OUT TEST COMPARISON (HornBase Unseen Vehicles + Live Room Test Block) ===")
    print(f"OLD v1 (uncapped, thr={old_thr:.4f})        : {old_test_summary}")
    print(f"YAMNet-308 ({winner_gain:.0f}x, thr={yamnet_win_thr:.4f})   : {yamnet_test_summary}")
    print(f"EXP1 WINNER ({winner_gain:.0f}x, thr={win_thr:.4f}) : {winner_test_summary}")
    print(f"\nFull report saved to: {report_path}")


if __name__ == "__main__":
    main()
