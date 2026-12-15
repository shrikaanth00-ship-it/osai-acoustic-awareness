"""
Experiment 4: UrbanSound8K Car Horns + Street/Road Negatives + Short Honks (0.3-0.5s) + Road-Mixed Horns
- Uses UrbanSound8K car_horn (positives) and non-siren urban/road classes (negatives).
- Excludes siren completely.
- Removes any Freesound ID overlapping ESC-50 from train/val/test.
- Groups strictly by Freesound ID (`fsID`) so all slices of one source recording stay in one split.
- Adds 0.3-0.5 s short honks at random positions inside 1.0 s windows.
- Mixes horns with road/street noise at moderate audible SNRs (+3 to +12 dB) as positives,
  while including that road/street noise alone as negatives (strictly within each split).
- Keeps a dedicated held-out set of UrbanSound8K horn + road `fsID`s completely untouched for final test.
- Saves candidate to models_exp4_us8k/ WITHOUT modifying live models/.
- Compares Live Exp 2 (models/) vs New Exp 4 (models_exp4_us8k/) on IDENTICAL test clips.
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
from sklearn.metrics import average_precision_score, roc_auc_score
from tensorflow.keras import callbacks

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
from notebooks.run_phase3_smoothing_eval import (
    extract_active_subclip,
    get_unseen_hornbase_test_horns,
    load_mono_16k,
)

SEED = 42
SR = TARGET_SAMPLE_RATE
MIN_SEG_RMS = 0.005

US8K_META_CSV = PROJECT_ROOT / "data" / "datasets" / "urbansound8k_clean" / "metadata.csv"
LIVE_MODEL_DIR = PROJECT_ROOT / "models"
EXP4_OUT_DIR = PROJECT_ROOT / "models_exp4_us8k"
EXP4_OUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_PHONE_WAV = PROJECT_ROOT / "data" / "live_recordings" / "test_phone_call.wav"
TEST_2MIN_WAV = PROJECT_ROOT / "data" / "live_recordings" / "test_session_2min.wav"

ROAD_CLASSES = {"engine_idling", "air_conditioner", "drilling", "jackhammer", "street_music"}
ALL_US8K_NEG_CLASSES = ROAD_CLASSES | {"children_playing", "dog_bark", "gun_shot"}


def load_raw_16k(path: str, offset_sec: float = 0.0) -> np.ndarray:
    raw, sr = load_segment_raw(path, offset_sec=offset_sec, duration_sec=1.0)
    if sr != SR:
        raw = librosa.resample(raw, orig_sr=sr, target_sr=SR)
    if len(raw) < EXPECTED_SAMPLES:
        raw = np.pad(raw, (0, EXPECTED_SAMPLES - len(raw)), mode="constant")
    elif len(raw) > EXPECTED_SAMPLES:
        raw = raw[:EXPECTED_SAMPLES]
    return raw.astype(np.float32)


def build_us8k_splits(
    max_neg_slices_per_class_per_split: dict[str, int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads UrbanSound8K clean metadata:
      - Drops `siren` (already excluded) and any `esc50_overlap == True` Freesound IDs.
      - Groups strictly by `fsID` into Train (~60%), Val (~20%), Test (~20%) separately
        for `car_horn` and for non-horn classes, ensuring zero `fsID` overlap across splits.
      - Extracts 1 active 1.0 s segment per slice (highest-energy non-silent 1 s window).
    """
    if max_neg_slices_per_class_per_split is None:
        max_neg_slices_per_class_per_split = {"train": 150, "val": 50, "test": 60}

    df = pd.read_csv(US8K_META_CSV)
    # Remove any ESC-50 Freesound ID overlap and any sirens
    n_before = len(df)
    df = df[(~df["esc50_overlap"]) & (df["class"] != "siren")].copy()
    print(f"UrbanSound8K after removing ESC-50 overlaps & sirens: {len(df)}/{n_before} slices")

    # Split unique fsIDs strictly into train (60%), val (20%), test (20%)
    # Stratify at fsID level by whether the fsID contains car_horn
    fsid_has_horn = df.groupby("fsID")["class"].apply(lambda s: "car_horn" in set(s))
    horn_fsids = sorted(fsid_has_horn[fsid_has_horn].index.astype(str).tolist())
    neg_fsids = sorted(fsid_has_horn[~fsid_has_horn].index.astype(str).tolist())

    rng = random.Random(SEED)
    rng.shuffle(horn_fsids)
    rng.shuffle(neg_fsids)

    def split_ids(ids):
        n = len(ids)
        n_te = max(1, round(n * 0.20))
        n_va = max(1, round(n * 0.20))
        return set(ids[n_te + n_va :]), set(ids[n_te : n_te + n_va]), set(ids[:n_te])

    h_tr, h_va, h_te = split_ids(horn_fsids)
    n_tr, n_va, n_te = split_ids(neg_fsids)

    tr_fsids = h_tr | n_tr
    va_fsids = h_va | n_va
    te_fsids = h_te | n_te
    assert not (tr_fsids & va_fsids) and not (tr_fsids & te_fsids) and not (va_fsids & te_fsids)

    print(f"UrbanSound8K unique fsIDs -> car_horn: tr={len(h_tr)}, va={len(h_va)}, te={len(h_te)} | non-horn: tr={len(n_tr)}, va={len(n_va)}, te={len(n_te)}")

    def best_1s_offset(wav_path: str) -> tuple[float, float]:
        data, sr = sf.read(wav_path, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if len(data) <= sr:
            rms = float(np.sqrt(np.mean(np.square(data)))) if len(data) > 0 else 0.0
            return 0.0, rms
        n_secs = len(data) // sr
        best_off, best_rms = 0.0, 0.0
        for s_i in range(n_secs):
            seg = data[s_i * sr : (s_i + 1) * sr]
            rms = float(np.sqrt(np.mean(np.square(seg))))
            if rms > best_rms:
                best_rms = rms
                best_off = float(s_i)
        return best_off, best_rms

    def build_df(fsid_set: set[str], split_name: str) -> pd.DataFrame:
        sub = df[df["fsID"].astype(str).isin(fsid_set)].copy()
        rows = []
        # Keep ALL car_horn slices; cap each non-horn class cleanly for balanced CPU runtime
        for cls, grp in sub.groupby("class"):
            grp = grp.sample(frac=1.0, random_state=SEED)
            cap = None if cls == "car_horn" else max_neg_slices_per_class_per_split[split_name]
            taken = 0
            for _, r in grp.iterrows():
                if cap is not None and taken >= cap:
                    break
                p = str(r["path"])
                if not Path(p).exists():
                    continue
                off, rms = best_1s_offset(p)
                if rms < MIN_SEG_RMS:
                    continue
                is_horn = 1 if cls == "car_horn" else 0
                domain = "us8k_horn" if is_horn else ("us8k_road" if cls in ROAD_CLASSES else "us8k_other")
                rows.append(
                    {
                        "path": p,
                        "offset_sec": off,
                        "is_horn": is_horn,
                        "session_id": f"us8k_{r['fsID']}",
                        "domain": domain,
                        "sub_class": str(cls),
                    }
                )
                taken += 1
        return pd.DataFrame(rows)

    return build_df(tr_fsids, "train"), build_df(va_fsids, "val"), build_df(te_fsids, "test")


def make_short_honk_1s(horn_16k: np.ndarray, bg_16k: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Cuts a 0.3-0.5 s active horn burst and places it at a random position in a 1.0 s window
    over quiet room/low-level background (SNR +12 to +22 dB over quiet floor).
    """
    dur = float(rng.uniform(0.30, 0.50))
    sub = extract_active_subclip(horn_16k, dur)
    max_start = max(0, EXPECTED_SAMPLES - len(sub))
    start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0

    out = bg_16k.copy() * float(rng.uniform(0.3, 1.0))
    out[start : start + len(sub)] += sub
    return out.astype(np.float32)


def mix_horn_with_road(horn_16k: np.ndarray, road_16k: np.ndarray, snr_db: float) -> np.ndarray:
    """Mixes a horn with road noise at moderate audible SNR (+3 to +12 dB)."""
    h_rms = float(np.sqrt(np.mean(np.square(horn_16k)))) + 1e-8
    r_rms = float(np.sqrt(np.mean(np.square(road_16k)))) + 1e-8
    target_r_rms = h_rms / (10.0 ** (snr_db / 20.0))
    return (horn_16k + road_16k * (target_r_rms / r_rms)).astype(np.float32)


def embed_split(
    df_base: pd.DataFrame,
    yamnet_model,
    split_name: str,
    augment_train: bool = False,
    seed_offset: int = 0,
):
    rng = np.random.default_rng(SEED + seed_offset)
    embs = []
    labels = []
    meta_rows = []
    eval_waveforms = []

    def push_wave(raw_16k: np.ndarray, is_horn: int, domain: str, sub_class: str):
        w = preprocess_waveform(raw_16k, sample_rate=SR)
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
        if (idx + 1) % 800 == 0:
            print(f"  [{split_name}] base {idx + 1}/{len(df_base)}")

    # 2. Gather same-split horns, road negatives, and quiet room background
    df_horns = df_base[df_base["is_horn"] == 1].reset_index(drop=True)
    # Exclude ESC-50 zero-shot horns from synthetic mixing in test so esc50_horn stays pure
    df_horns_for_aug = df_horns[df_horns["domain"] != "esc50_horn"].reset_index(drop=True)
    df_road = df_base[
        (df_base["is_horn"] == 0)
        & (df_base["domain"].isin(["us8k_road", "hornbase"]))
    ].reset_index(drop=True)
    df_room = df_base[df_base["domain"] == "live_room"].reset_index(drop=True)

    # 3. Short honks (0.3-0.5 s at random positions in 1 s window)
    if len(df_horns_for_aug) > 0:
        print(f"[{split_name}] Embedding {len(df_horns_for_aug)} short-honk (0.3-0.5s) positives...")
        for _, row in df_horns_for_aug.iterrows():
            h_raw = load_raw_16k(row["path"], offset_sec=float(row["offset_sec"]))
            if len(df_room) > 0:
                rm_row = df_room.iloc[int(rng.integers(0, len(df_room)))]
                bg_raw = load_raw_16k(rm_row["path"], offset_sec=float(rm_row["offset_sec"]))
            else:
                bg_raw = np.zeros(EXPECTED_SAMPLES, dtype=np.float32)
            short_w = make_short_honk_1s(h_raw, bg_raw, rng)
            push_wave(short_w, 1, "short_honk_aug", "short_honk")

    # 4. Horns mixed with same-split road noise at moderate audible SNR (+3 to +12 dB)
    if len(df_horns_for_aug) > 0 and len(df_road) > 0:
        print(f"[{split_name}] Embedding {len(df_horns_for_aug)} horn + road-noise (+3..+12 dB) positives...")
        for _, row in df_horns_for_aug.iterrows():
            h_raw = load_raw_16k(row["path"], offset_sec=float(row["offset_sec"]))
            rd_row = df_road.iloc[int(rng.integers(0, len(df_road)))]
            rd_raw = load_raw_16k(rd_row["path"], offset_sec=float(rd_row["offset_sec"]))
            snr_db = float(rng.uniform(3.0, 12.0))
            mixed = mix_horn_with_road(h_raw, rd_raw, snr_db=snr_db)
            push_wave(mixed, 1, "horn_plus_road", "horn_plus_road")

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


def eval_short_honk_suite(saved_model_dir: Path, thr: float) -> dict:
    """Runs the exact same 216-clip short-honk benchmark (0.3-0.5s x 4 offsets x 6 unseen horns x 3 scenarios)."""
    sm = tf.saved_model.load(str(saved_model_dir))
    inf = sm.signatures.get("serving_default")
    two_min = load_mono_16k(TEST_2MIN_WAV)
    phone = load_mono_16k(TEST_PHONE_WAV)
    room_bg = two_min[13 * SR : 19 * SR]
    speech_bg = phone[10 * SR : 16 * SR]
    test_horns = get_unseen_hornbase_test_horns(n_clips=6)
    durations = [0.3, 0.4, 0.5]
    offsets = [0.0, 0.15, 0.25, 0.35]
    hop = SR // 2

    res = {}
    for sc_name in ["short_normal_room", "short_faint_room", "short_with_phone_speech"]:
        missed = 0
        total = 0
        for _, h_wave in test_horns:
            h_ref = h_wave / (float(np.max(np.abs(h_wave))) + 1e-8) * 0.20
            for dur in durations:
                sub = extract_active_subclip(h_ref, dur)
                sub_rms = float(np.sqrt(np.mean(np.square(sub)))) + 1e-8
                for off in offsets:
                    insert_sec = 2.0 + off
                    st = int(round(insert_sec * SR))
                    en = st + len(sub)
                    if sc_name == "short_normal_room":
                        clip = room_bg.copy()
                        clip[st:en] += sub
                    elif sc_name == "short_faint_room":
                        clip = room_bg.copy()
                        clip[st:en] += sub * 0.25
                    else:
                        clip = speech_bg.copy()
                        sp_rms = float(np.sqrt(np.mean(np.square(clip[st:en])))) + 1e-8
                        clip[st:en] += sub * ((sp_rms * (10.0 ** (3.0 / 20.0))) / sub_rms)

                    caught = False
                    for w_start in range(0, len(clip) - EXPECTED_SAMPLES + 1, hop):
                        t_end = (w_start + EXPECTED_SAMPLES) / SR
                        if not (insert_sec <= t_end <= insert_sec + dur + 1.5):
                            continue
                        w = preprocess_waveform(clip[w_start : w_start + EXPECTED_SAMPLES], SR)
                        p = float(inf(audio_waveform=tf.constant(w))["horn_probability"].numpy())
                        if p >= thr:
                            caught = True
                            break
                    total += 1
                    if not caught:
                        missed += 1
        res[sc_name] = {"missed": missed, "total": total, "miss_rate_pct": round(missed / total * 100, 1)}
    return res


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
            "us8k_car_horn": stats(domains == "us8k_horn", True),
            "esc50_car_horn_zeroshot": stats(domains == "esc50_horn", True),
            "short_honk_aug": stats(domains == "short_honk_aug", True),
            "horn_plus_road": stats(domains == "horn_plus_road", True),
        },
        "false_alarms": {
            "hornbase_road": stats((domains == "hornbase") & (y_true == 0), False),
            "us8k_road": stats(domains == "us8k_road", False),
            "us8k_other": stats(domains == "us8k_other", False),
            "esc50_non_horn": stats(domains == "esc50", False),
            "clean_speech": stats(domains == "speech", False),
            "live_room_block": stats(domains == "live_room", False),
        },
    }


def score_wav_1s(saved_model_dir: Path, wav_path: Path) -> np.ndarray:
    data = load_mono_16k(wav_path)
    n_secs = len(data) // SR
    waves = [preprocess_waveform(data[s * SR : (s + 1) * SR], SR) for s in range(n_secs)]
    return score_savedmodel_on_waveforms(saved_model_dir, waves)


def main():
    set_seeds(SEED)
    cols = ["path", "offset_sec", "is_horn", "session_id", "domain", "sub_class"]

    df_hb_tr, df_hb_va, df_hb_te = build_hornbase_splits()
    df_esc_tr, df_esc_va, df_esc_te, df_esc_horn_te = build_esc50_splits(max_segs_per_clip=2)
    df_sp_tr, df_sp_va, df_sp_te = build_librispeech_splits(clips_per_speaker=18)
    df_rm_tr, df_rm_va, df_rm_te = build_room_splits()
    df_us_tr, df_us_va, df_us_te = build_us8k_splits()

    df_tr = pd.concat([df_hb_tr[cols], df_us_tr[cols], df_esc_tr[cols], df_sp_tr[cols], df_rm_tr[cols]], ignore_index=True)
    df_va = pd.concat([df_hb_va[cols], df_us_va[cols], df_esc_va[cols], df_sp_va[cols], df_rm_va[cols]], ignore_index=True)
    df_te = pd.concat([df_hb_te[cols], df_us_te[cols], df_esc_horn_te[cols], df_esc_te[cols], df_sp_te[cols], df_rm_te[cols]], ignore_index=True)

    print("\n=== EXPERIMENT 4 BASE SPLIT SUMMARY ===")
    for name, d in [("Train", df_tr), ("Val  ", df_va), ("Test ", df_te)]:
        print(f"{name}: total={len(d)} | horns={int(d['is_horn'].sum())} | non-horns={int((d['is_horn']==0).sum())} | {d['domain'].value_counts().to_dict()}")

    local_yamnet = PROJECT_ROOT / ".venv-train" / "tfhub_cache" / "9616fd04ec2360621642ef9455b84f4b668e219e"
    yamnet_model = hub.load(str(local_yamnet) if local_yamnet.exists() else "https://tfhub.dev/google/yamnet/1")

    X_tr, y_tr, _, _ = embed_split(df_tr, yamnet_model, "train", augment_train=True, seed_offset=10)
    X_va, y_va, meta_va, _ = embed_split(df_va, yamnet_model, "val", augment_train=False, seed_offset=20)
    X_te, y_te, meta_te, test_waveforms = embed_split(df_te, yamnet_model, "test", augment_train=False, seed_offset=30)

    n_pos = int(np.sum(y_tr == 1))
    n_neg = int(np.sum(y_tr == 0))
    class_weight = {0: len(y_tr) / (2.0 * max(1, n_neg)), 1: len(y_tr) / (2.0 * max(1, n_pos))}
    print(f"\nTrain samples (with 2x vol jitter): pos={n_pos}, neg={n_neg} | class_weight={class_weight}")

    head = build_head(1024)
    early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=1)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5, verbose=1)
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

    val_probs = head.predict(X_va, verbose=0).flatten()
    exp4_thr = select_threshold_max_5pct_miss(y_va, val_probs)
    val_rep = breakdown_report(meta_va, val_probs, exp4_thr)

    # Save Exp 4 Candidate (DO NOT touch live models/)
    end_to_end = EndToEndHornClassifier(yamnet_model, head)
    exp4_sm_dir = EXP4_OUT_DIR / "osai_horn_yamnet_savedmodel"
    tf.saved_model.save(end_to_end, str(exp4_sm_dir))
    head.save(str(EXP4_OUT_DIR / "osai_horn_head.keras"))
    converter = tf.lite.TFLiteConverter.from_keras_model(head)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    (EXP4_OUT_DIR / "osai_horn_head.tflite").write_bytes(converter.convert())
    (EXP4_OUT_DIR / "model_metadata.json").write_text(
        json.dumps(
            {
                "model_name": "OSAI-YAMNet-Horn-Classifier",
                "version": "4.0.0-exp4-us8k-candidate",
                "preprocessing": {
                    "sample_rate": SR,
                    "channels": 1,
                    "expected_duration_seconds": 1.0,
                    "expected_samples": EXPECTED_SAMPLES,
                    "max_norm_gain": MAX_NORM_GAIN,
                    "target_peak": TARGET_PEAK,
                },
                "decision_threshold": exp4_thr,
                "class_mapping": {"0": "other", "1": "horn"},
            },
            indent=2,
        )
    )

    # Compare Live Exp 2 (models/) vs New Exp 4 (models_exp4_us8k/) on IDENTICAL test sets
    live_sm_dir = LIVE_MODEL_DIR / "osai_horn_yamnet_savedmodel"
    live_thr = float(json.loads((LIVE_MODEL_DIR / "model_metadata.json").read_text())["decision_threshold"])

    print("\nScoring Live Exp 2 vs New Exp 4 on identical held-out waveforms...")
    live_te_probs = score_savedmodel_on_waveforms(live_sm_dir, test_waveforms)
    exp4_te_probs = head.predict(X_te, verbose=0).flatten()

    live_rep = breakdown_report(meta_te, live_te_probs, live_thr)
    exp4_rep = breakdown_report(meta_te, exp4_te_probs, exp4_thr)

    # Real live recordings
    live_phone = score_wav_1s(live_sm_dir, TEST_PHONE_WAV)
    exp4_phone = score_wav_1s(exp4_sm_dir, TEST_PHONE_WAV)
    live_2m = score_wav_1s(live_sm_dir, TEST_2MIN_WAV)
    exp4_2m = score_wav_1s(exp4_sm_dir, TEST_2MIN_WAV)

    nh_idx = [i for i in range(len(live_2m)) if i < 68 or i >= 107]
    horn_2m_idx = [68, 69, 71, 72, 73, 74, 80, 81, 82, 83, 84, 85, 86, 90, 91, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106]

    def live_rec_stats(ph, tm, t):
        return {
            "test_phone_call_fa": {"total": len(ph), "errors": int(np.sum(ph >= t)), "rate_pct": round(float(np.mean(ph >= t) * 100), 2), "max_prob": round(float(np.max(ph)), 4)},
            "test_2min_non_horn_fa": {"total": len(nh_idx), "errors": int(np.sum(tm[nh_idx] >= t)), "rate_pct": round(float(np.mean(tm[nh_idx] >= t) * 100), 2)},
            "test_2min_horn_missed": {"total": len(horn_2m_idx), "errors": int(np.sum(tm[horn_2m_idx] < t)), "rate_pct": round(float(np.mean(tm[horn_2m_idx] < t) * 100), 2)},
        }

    live_rep["real_live_recordings"] = live_rec_stats(live_phone, live_2m, live_thr)
    exp4_rep["real_live_recordings"] = live_rec_stats(exp4_phone, exp4_2m, exp4_thr)

    # 216-clip Short-Honk Stress Suite (0.3-0.5s x 4 offsets x 6 unseen horns x 3 scenarios)
    print("Running 216-clip short-honk stress suite for Live Exp 2 and New Exp 4...")
    live_rep["short_honk_stress_suite"] = eval_short_honk_suite(live_sm_dir, live_thr)
    exp4_rep["short_honk_stress_suite"] = eval_short_honk_suite(exp4_sm_dir, exp4_thr)

    full = {"validation_exp4": val_rep, "live_exp2": live_rep, "new_exp4": exp4_rep}
    out_path = EXP4_OUT_DIR / "experiment4_results.json"
    out_path.write_text(json.dumps(full, indent=2))

    print("\n=== EXPERIMENT 4: LIVE EXP 2 vs NEW EXP 4 (IDENTICAL TEST SETS) ===")
    print(json.dumps({"live_exp2": live_rep, "new_exp4": exp4_rep}, indent=2))
    print(f"\nCandidate saved to: {EXP4_OUT_DIR} (live models/ UNTOUCHED)")


if __name__ == "__main__":
    main()
