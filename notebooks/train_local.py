"""
Local YAMNet Transfer Learning Pipeline for OSAI Vehicle Horn Detection (Phase 2).
- Uses shared preprocessing from backend/app/audio/preprocessing.py (identical to inference).
- Incorporates session-split non-horn live-mic noise recordings across train/val/test.
- Evaluates old backup model (models_backup_v1/) vs new model (models/) on held-out
  HornBase vehicles and held-out live-mic recordings, reporting missed horns and
  false alarms separately.
"""

import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
import tensorflow as tf
import tensorflow_hub as hub
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from tensorflow.keras import callbacks, layers, regularizers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.audio.preprocessing import (
    EXPECTED_DURATION_SEC,
    EXPECTED_SAMPLES,
    MAX_NORM_GAIN,
    TARGET_SAMPLE_RATE,
    load_and_preprocess_audio,
    preprocess_waveform,
)

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATASET_ROOT = PROJECT_ROOT / "HornBase - A Car Horns Dataset"
AUDIO_DIR = DATASET_ROOT / "Dataset"
LIVE_DATA_ROOT = PROJECT_ROOT / "data" / "live_recordings"
LIVE_SLICED_DIR = LIVE_DATA_ROOT / "_sliced_1s"
OUTPUT_DIR = PROJECT_ROOT / "models"
BACKUP_MODEL_DIR = PROJECT_ROOT / "models_backup_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_vehicle_session(fname: str) -> str:
    clean = fname[1:] if fname.startswith("_") else fname
    parts = clean.split("_")
    return f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else "unknown"


def slice_folder_to_1s_clips(
    source_dir: Path, label_int: int, prefix: str
) -> pd.DataFrame:
    """
    Scans `source_dir` for either:
      - subdirectories (each subdirectory = 1 recording session containing .wav files), or
      - standalone .wav files (each file = 1 recording session).
    Cuts any audio longer than 1.0 s into non-overlapping 1.0 s WAV clips in
    `LIVE_SLICED_DIR` so the loader never drops audio past the first second.
    """
    rows = []
    if not source_dir.exists():
        return pd.DataFrame(columns=["path", "is_horn", "session_id", "domain"])

    LIVE_SLICED_DIR.mkdir(parents=True, exist_ok=True)
    sessions: list[tuple[str, list[Path]]] = []

    for item in sorted(source_dir.iterdir()):
        if item.name.startswith("_"):
            continue
        if item.is_dir():
            wavs = sorted(item.glob("*.wav"))
            if wavs:
                sessions.append((f"{prefix}_{item.name}", wavs))
        elif item.is_file() and item.suffix.lower() == ".wav":
            sessions.append((f"{prefix}_{item.stem}", [item]))

    for session_id, wav_files in sessions:
        clip_idx = 0
        for wav_path in wav_files:
            data, sr = sf.read(str(wav_path), dtype="float32")
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            samples_per_sec = int(sr)
            if len(data) <= int(samples_per_sec * 1.25):
                # Already a ~1 s clip; keep as-is
                rows.append(
                    {
                        "path": str(wav_path),
                        "is_horn": label_int,
                        "session_id": session_id,
                        "domain": "live_mic",
                    }
                )
            else:
                # Cut into non-overlapping 1.0 s clips
                num_slices = len(data) // samples_per_sec
                for s_i in range(num_slices):
                    seg = data[s_i * samples_per_sec : (s_i + 1) * samples_per_sec]
                    out_wav = LIVE_SLICED_DIR / f"{session_id}_{clip_idx:04d}.wav"
                    sf.write(str(out_wav), seg, sr, subtype="PCM_16")
                    clip_idx += 1
                    rows.append(
                        {
                            "path": str(out_wav),
                            "is_horn": label_int,
                            "session_id": session_id,
                            "domain": "live_mic",
                        }
                    )

    return pd.DataFrame(rows)


def split_live_negatives_by_session(
    df_live_neg: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits live-mic negative recordings strictly by `session_id` so one recording
    session NEVER appears in two splits, and every split (train/val/test) receives
    at least one session whenever >= 3 sessions exist.
    """
    empty = df_live_neg.iloc[0:0].copy()
    if df_live_neg.empty:
        return empty, empty, empty

    sessions = sorted(df_live_neg["session_id"].unique())
    rng = random.Random(SEED)
    rng.shuffle(sessions)

    n = len(sessions)
    if n == 1:
        # Only 1 session available: hold it out in test so we don't leak
        return empty, empty, df_live_neg.copy()
    if n == 2:
        train_s, test_s = [sessions[0]], [sessions[1]]
        val_s = []
    else:
        # Guarantee at least 1 session in test and 1 in val, rest (~60%) in train
        n_test = max(1, round(n * 0.25))
        n_val = max(1, round(n * 0.20))
        if n_test + n_val >= n:
            n_test = 1
            n_val = 1
        test_s = sessions[:n_test]
        val_s = sessions[n_test : n_test + n_val]
        train_s = sessions[n_test + n_val :]

    df_tr = df_live_neg[df_live_neg["session_id"].isin(train_s)].copy().reset_index(drop=True)
    df_va = df_live_neg[df_live_neg["session_id"].isin(val_s)].copy().reset_index(drop=True)
    df_te = df_live_neg[df_live_neg["session_id"].isin(test_s)].copy().reset_index(drop=True)

    # Strict zero-leakage assertion across all three splits
    assert not (set(train_s) & set(val_s))
    assert not (set(train_s) & set(test_s))
    assert not (set(val_s) & set(test_s))
    return df_tr, df_va, df_te


def extract_dataset_embeddings(
    df: pd.DataFrame, yamnet_model
) -> tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []
    total = len(df)
    print(f"Extracting YAMNet embeddings for {total} files...")
    for idx, row in df.iterrows():
        waveform = load_and_preprocess_audio(row["path"])
        _, emb, _ = yamnet_model(waveform)
        clip_emb = tf.reduce_mean(emb, axis=0).numpy()
        features.append(clip_emb)
        labels.append(int(row["is_horn"]))
        if (idx + 1) % 200 == 0 or (idx + 1) == total:
            print(f"  Processed {idx + 1}/{total} clips ({((idx + 1) / total) * 100:.1f}%)")
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int32)


def build_classification_head(input_dim: int = 1024) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="yamnet_embedding_input"),
            layers.Dense(
                128,
                activation="relu",
                kernel_regularizer=regularizers.l2(0.001),
                name="dense_128",
            ),
            layers.BatchNormalization(name="bn_1"),
            layers.Dropout(0.40, name="dropout_1"),
            layers.Dense(
                32,
                activation="relu",
                kernel_regularizer=regularizers.l2(0.001),
                name="dense_32",
            ),
            layers.BatchNormalization(name="bn_2"),
            layers.Dropout(0.20, name="dropout_2"),
            layers.Dense(1, activation="sigmoid", name="horn_probability"),
        ],
        name="osai_horn_head",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def compute_metrics(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    has_both = len(np.unique(y_true)) == 2
    roc_auc = roc_auc_score(y_true, y_prob) if has_both else float("nan")
    pr_auc = average_precision_score(y_true, y_prob) if has_both else float("nan")
    return (
        {
            "Accuracy": f"{acc * 100:.2f}%",
            "Precision": f"{prec * 100:.2f}%",
            "Recall (Horn Catch)": f"{rec * 100:.2f}%",
            "Specificity": f"{spec * 100:.2f}%",
            "F1-Score": f"{f1:.4f}",
            "False Alarm Rate (FPR)": f"{fpr * 100:.2f}%",
            "False Negative Rate (FNR)": f"{fnr * 100:.2f}%",
            "ROC-AUC": f"{roc_auc:.4f}" if has_both else "N/A",
            "PR-AUC": f"{pr_auc:.4f}" if has_both else "N/A",
        },
        cm,
    )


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


def _old_preprocess_audio(file_path: str) -> np.ndarray:
    """Reproduces the original v1 unconditional peak-normalization for fair old-vs-new comparison."""
    import librosa

    waveform, sr = sf.read(file_path, dtype="float32")
    if waveform.ndim > 1:
        waveform = np.mean(waveform, axis=1)
    if sr != TARGET_SAMPLE_RATE:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
    peak = float(np.max(np.abs(waveform))) if waveform.size > 0 else 0.0
    if peak > 0.0:
        waveform = waveform / peak * 0.95
    if len(waveform) < EXPECTED_SAMPLES:
        waveform = np.pad(waveform, (0, EXPECTED_SAMPLES - len(waveform)), mode="constant")
    elif len(waveform) > EXPECTED_SAMPLES:
        waveform = waveform[:EXPECTED_SAMPLES]
    return waveform.astype(np.float32)


def evaluate_savedmodel_on_clips(
    saved_model_dir: Path,
    threshold: float,
    df_clips: pd.DataFrame,
    preprocess_fn,
) -> dict:
    model = tf.saved_model.load(str(saved_model_dir))
    infer = model.signatures.get("serving_default")
    probs = []
    for path in df_clips["path"]:
        w = preprocess_fn(path)
        t = tf.constant(w, dtype=tf.float32)
        out = infer(audio_waveform=t) if infer is not None else model(t)
        probs.append(float(out["horn_probability"].numpy()))
    probs = np.array(probs, dtype=np.float32)
    y_true = df_clips["is_horn"].to_numpy(dtype=np.int32)
    y_pred = (probs >= threshold).astype(np.int32)

    total_horns = int(np.sum(y_true == 1))
    total_non_horns = int(np.sum(y_true == 0))
    missed_horns = int(np.sum((y_true == 1) & (y_pred == 0)))
    false_alarms = int(np.sum((y_true == 0) & (y_pred == 1)))
    return {
        "threshold": threshold,
        "total_horns": total_horns,
        "missed_horns": missed_horns,
        "horn_recall": (total_horns - missed_horns) / total_horns if total_horns > 0 else None,
        "total_non_horns": total_non_horns,
        "false_alarms": false_alarms,
        "false_alarm_rate": false_alarms / total_non_horns if total_non_horns > 0 else None,
        "median_neg_prob": float(np.median(probs[y_true == 0])) if total_non_horns > 0 else None,
        "median_pos_prob": float(np.median(probs[y_true == 1])) if total_horns > 0 else None,
    }


def main():
    print(f"Dataset root   : {DATASET_ROOT}")
    print(f"Live data root : {LIVE_DATA_ROOT}")
    print(f"Output dir     : {OUTPUT_DIR}")
    print(f"Shared preproc : MAX_NORM_GAIN={MAX_NORM_GAIN}")

    # 1. Load HornBase with zero-leakage vehicle split
    df_hb = pd.read_csv(DATASET_ROOT / "hornbase.csv")
    df_hb["is_horn"] = (df_hb["class"] == "horn").astype(int)
    df_hb["session_id"] = df_hb["file"].apply(extract_vehicle_session)
    df_hb["path"] = df_hb["file"].apply(lambda f: str(AUDIO_DIR / f))
    df_hb["domain"] = "hornbase"

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    train_idx, test_idx = next(gss.split(df_hb, groups=df_hb["session_id"]))
    df_hb_tr = df_hb.iloc[train_idx].copy().reset_index(drop=True)
    df_hb_te = df_hb.iloc[test_idx].copy().reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    t_idx, v_idx = next(gss_val.split(df_hb_tr, groups=df_hb_tr["session_id"]))
    df_hb_va = df_hb_tr.iloc[v_idx].copy().reset_index(drop=True)
    df_hb_tr = df_hb_tr.iloc[t_idx].copy().reset_index(drop=True)

    # 2. Load & session-split live-mic negative recordings
    df_live_neg = slice_folder_to_1s_clips(LIVE_DATA_ROOT / "negatives", label_int=0, prefix="neg")
    df_neg_tr, df_neg_va, df_neg_te = split_live_negatives_by_session(df_live_neg)

    # 3. Load held-out live-mic horn recordings (strictly for evaluation, never in training)
    df_live_pos_te = slice_folder_to_1s_clips(LIVE_DATA_ROOT / "test_horns", label_int=1, prefix="pos")

    cols = ["path", "is_horn", "session_id", "domain"]
    df_train = pd.concat([df_hb_tr[cols], df_neg_tr[cols]], ignore_index=True)
    df_val = pd.concat([df_hb_va[cols], df_neg_va[cols]], ignore_index=True)
    df_test_hb = df_hb_te[cols].reset_index(drop=True)
    df_test_live = pd.concat([df_neg_te[cols], df_live_pos_te[cols]], ignore_index=True)
    df_test_all = pd.concat([df_test_hb, df_test_live], ignore_index=True)

    print("\n=== DATASET SPLIT SUMMARY (ZERO SESSION LEAKAGE) ===")
    print(f"Train : {len(df_train)} clips (HornBase={len(df_hb_tr)}, LiveNeg={len(df_neg_tr)}, live sessions={sorted(df_neg_tr['session_id'].unique())})")
    print(f"Val   : {len(df_val)} clips (HornBase={len(df_hb_va)}, LiveNeg={len(df_neg_va)}, live sessions={sorted(df_neg_va['session_id'].unique())})")
    print(f"Test  : {len(df_test_all)} clips (HornBase={len(df_test_hb)}, LiveNeg={len(df_neg_te)}, LiveHorns={len(df_live_pos_te)})")

    local_yamnet = PROJECT_ROOT / ".venv-train" / "tfhub_cache" / "9616fd04ec2360621642ef9455b84f4b668e219e"
    yamnet_source = str(local_yamnet) if local_yamnet.exists() else "https://tfhub.dev/google/yamnet/1"
    print(f"\nLoading pretrained YAMNet from: {yamnet_source}")
    yamnet_model = hub.load(yamnet_source)

    X_train, y_train = extract_dataset_embeddings(df_train, yamnet_model)
    X_val, y_val = extract_dataset_embeddings(df_val, yamnet_model)
    X_test_hb, y_test_hb = extract_dataset_embeddings(df_test_hb, yamnet_model)

    # Class balancing if extra negatives shifted class balance
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    class_weight = {0: len(y_train) / (2.0 * max(1, n_neg)), 1: len(y_train) / (2.0 * max(1, n_pos))}
    print(f"\nTrain class counts: horn={n_pos}, non-horn={n_neg} | class_weight={class_weight}")

    # Baseline Logistic Regression
    baseline_clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)
    baseline_clf.fit(X_train, y_train)

    # Neural Head
    mlp_model = build_classification_head(1024)
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss", patience=15, restore_best_weights=True, verbose=1
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5, verbose=1
    )
    history = mlp_model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=80,
        batch_size=32,
        class_weight=class_weight,
        callbacks=[early_stop, reduce_lr],
        verbose=2,
    )

    # Save learning curves
    plt.figure(figsize=(12, 4.5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Train Loss", lw=2)
    plt.plot(history.history["val_loss"], label="Val Loss", lw=2)
    plt.title("Binary Crossentropy Loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history.history["auc"], label="Train AUC", lw=2)
    plt.plot(history.history["val_auc"], label="Val AUC", lw=2)
    plt.title("ROC-AUC")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "learning_curves.png", dpi=150)
    plt.close()

    # Threshold Selection on Validation Set (maximize F1 on combined val set)
    y_val_probs = mlp_model.predict(X_val, verbose=0).flatten()
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_probs)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-9)
    best_idx = int(np.argmax(f1_scores))
    selected_threshold = float(thresholds[best_idx])

    print(f"\nSelected Operating Threshold (Val Best-F1): {selected_threshold:.4f}")
    print(
        f"Val Precision: {precisions[best_idx] * 100:.2f}% | "
        f"Val Recall: {recalls[best_idx] * 100:.2f}% | "
        f"Val F1: {f1_scores[best_idx]:.4f}"
    )

    # Evaluate on Held-Out HornBase Vehicles
    y_test_probs_nn = mlp_model.predict(X_test_hb, verbose=0).flatten()
    y_test_preds_nn = (y_test_probs_nn >= selected_threshold).astype(int)
    y_test_probs_base = baseline_clf.predict_proba(X_test_hb)[:, 1]
    y_test_preds_base = (y_test_probs_base >= 0.50).astype(int)

    metrics_nn, cm_nn = compute_metrics(y_test_hb, y_test_preds_nn, y_test_probs_nn)
    metrics_base, _ = compute_metrics(y_test_hb, y_test_preds_base, y_test_probs_base)

    comparison_df = pd.DataFrame(
        [metrics_base, metrics_nn],
        index=["Logistic Regression Baseline", "YAMNet + Neural Head (OSAI v2)"],
    )
    print("\n=== HELD-OUT HORNBASE VEHICLE TEST COMPARISON ===")
    print(comparison_df.T.to_string())
    print(f"\nConfusion Matrix (HornBase Test):\n{cm_nn}")

    plt.figure(figsize=(6, 4.5))
    sns.heatmap(
        cm_nn,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Horn (Other)", "Vehicle Horn"],
        yticklabels=["Non-Horn (Other)", "Vehicle Horn"],
        cbar=False,
    )
    plt.title("OSAI v2 Held-Out HornBase Test Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # Export New Model
    end_to_end_model = EndToEndHornClassifier(yamnet_model, mlp_model)
    saved_model_dir = OUTPUT_DIR / "osai_horn_yamnet_savedmodel"
    tf.saved_model.save(end_to_end_model, str(saved_model_dir))
    mlp_model.save(str(OUTPUT_DIR / "osai_horn_head.keras"))

    converter = tf.lite.TFLiteConverter.from_keras_model(mlp_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    (OUTPUT_DIR / "osai_horn_head.tflite").write_bytes(tflite_model)

    # Compare Old Backup Model vs New Model on Held-Out Live-Mic Recordings
    live_comparison = {}
    if not df_test_live.empty:
        print("\n=== OLD vs NEW MODEL ON HELD-OUT LIVE-MIC RECORDINGS ===")
        new_live = evaluate_savedmodel_on_clips(
            saved_model_dir=saved_model_dir,
            threshold=selected_threshold,
            df_clips=df_test_live,
            preprocess_fn=load_and_preprocess_audio,
        )
        live_comparison["new_v2"] = new_live
        print(f"NEW v2 (thr={selected_threshold:.4f}): {new_live}")

        old_sm = BACKUP_MODEL_DIR / "osai_horn_yamnet_savedmodel"
        old_meta_path = BACKUP_MODEL_DIR / "model_metadata.json"
        if old_sm.exists() and old_meta_path.exists():
            old_thr = float(json.loads(old_meta_path.read_text()).get("decision_threshold", 0.5))
            old_live = evaluate_savedmodel_on_clips(
                saved_model_dir=old_sm,
                threshold=old_thr,
                df_clips=df_test_live,
                preprocess_fn=_old_preprocess_audio,
            )
            live_comparison["old_v1"] = old_live
            print(f"OLD v1 (thr={old_thr:.4f}): {old_live}")

    metadata = {
        "model_name": "OSAI-YAMNet-Horn-Classifier",
        "version": "2.0.0",
        "architecture": "YAMNet (AudioSet frozen) + Dense(128)-Dropout(0.4)-Dense(32)-Dropout(0.2)-Sigmoid",
        "preprocessing": {
            "sample_rate": TARGET_SAMPLE_RATE,
            "channels": 1,
            "expected_duration_seconds": EXPECTED_DURATION_SEC,
            "expected_samples": EXPECTED_SAMPLES,
            "max_norm_gain": MAX_NORM_GAIN,
            "target_peak": 0.95,
        },
        "decision_threshold": selected_threshold,
        "class_mapping": {"0": "other", "1": "horn"},
        "provenance": {
            "dataset": "HornBase (CC BY 4.0) + Live-Mic Non-Horn Noise Sessions",
            "train_samples": int(len(df_train)),
            "val_samples": int(len(df_val)),
            "test_hornbase_samples": int(len(df_test_hb)),
            "test_live_mic_samples": int(len(df_test_live)),
            "split_method": "GroupShuffleSplit by vehicle/recording session (Zero-Leakage)",
        },
        "test_metrics_hornbase": metrics_nn,
        "baseline_test_metrics_hornbase": metrics_base,
        "live_mic_comparison": live_comparison,
    }
    (OUTPUT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("\nPhase 2 training, export & comparison complete!")


if __name__ == "__main__":
    main()
