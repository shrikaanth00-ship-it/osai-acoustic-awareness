"""
Downloads UrbanSound8K from the Hugging Face mirror (danavery/urbansound8K) in parallel,
extracts WAVs + metadata, checks Freesound ID overlap with ESC-50, and excludes `siren`.
"""

import concurrent.futures
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_DIR = PROJECT_ROOT / "data" / "datasets" / "urbansound8k_parquet"
OUT_DIR = PROJECT_ROOT / "data" / "datasets" / "urbansound8k_clean"
AUDIO_OUT_DIR = OUT_DIR / "audio"
ESC50_CSV = PROJECT_ROOT / "data" / "datasets" / "ESC-50-master" / "meta" / "esc50.csv"

PARQUET_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://huggingface.co/api/datasets/danavery/urbansound8K/tree/main/data"
DL_BASE = "https://huggingface.co/datasets/danavery/urbansound8K/resolve/main"


def download_shard(item: dict) -> Path:
    rel_path = item["path"]
    expected_size = int(item["size"])
    dst = PARQUET_DIR / Path(rel_path).name
    if dst.exists() and dst.stat().st_size == expected_size:
        print(f"  [cached] {dst.name}")
        return dst

    url = f"{DL_BASE}/{rel_path}"
    existing = dst.stat().st_size if dst.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 and existing < expected_size else {}
    mode = "ab" if headers else "wb"
    if not headers:
        existing = 0

    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        with dst.open(mode) as f:
            downloaded = existing
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
    print(f"  [done] {dst.name} ({dst.stat().st_size / (1024*1024):.1f} MB)")
    return dst


def main():
    print("Listing UrbanSound8K parquet shards on Hugging Face...")
    resp = requests.get(API_URL, timeout=30)
    resp.raise_for_status()
    shards = [x for x in resp.json() if x["path"].endswith(".parquet")]
    total_gb = sum(x["size"] for x in shards) / (1024**3)
    print(f"Found {len(shards)} shards ({total_gb:.2f} GB total). Downloading 4 in parallel...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        shard_paths = list(ex.map(download_shard, shards))

    # Load ESC-50 Freesound IDs (src_file)
    esc50_df = pd.read_csv(ESC50_CSV)
    esc50_fsids = set(esc50_df["src_file"].astype(str).unique())
    print(f"\nLoaded {len(esc50_fsids)} unique ESC-50 Freesound IDs for overlap check.")

    rows = []
    overlap_fsids = set()
    siren_skipped = 0

    for sp in sorted(shard_paths):
        table = pq.read_table(sp)
        cols = table.column_names
        if not rows:
            print(f"Parquet columns: {cols}")
        df = table.to_pandas()
        for _, r in df.iterrows():
            cls = str(r["class"])
            fsid = str(r["fsID"])
            if cls == "siren":
                siren_skipped += 1
                continue

            is_esc_overlap = fsid in esc50_fsids
            if is_esc_overlap:
                overlap_fsids.add(fsid)

            fname = str(r["slice_file_name"])
            audio_obj = r["audio"]
            wav_bytes = audio_obj["bytes"] if isinstance(audio_obj, dict) else None
            out_wav = AUDIO_OUT_DIR / fname
            if wav_bytes is not None and not out_wav.exists():
                out_wav.write_bytes(wav_bytes)

            rows.append(
                {
                    "slice_file_name": fname,
                    "path": str(out_wav),
                    "fsID": fsid,
                    "classID": int(r["classID"]),
                    "class": cls,
                    "fold": int(r["fold"]),
                    "salience": int(r["salience"]),
                    "esc50_overlap": bool(is_esc_overlap),
                }
            )

    meta_df = pd.DataFrame(rows)
    meta_csv = OUT_DIR / "metadata.csv"
    meta_df.to_csv(meta_csv, index=False)

    print(f"\n=== URBANSOUND8K EXTRACTION SUMMARY ===")
    print(f"Total non-siren slices extracted : {len(meta_df)} (siren skipped: {siren_skipped})")
    print(f"Unique Freesound IDs             : {meta_df['fsID'].nunique()}")
    print(f"Freesound IDs overlapping ESC-50 : {len(overlap_fsids)} ({sorted(overlap_fsids)[:15]})")
    print(f"Slices with ESC-50 overlap       : {int(meta_df['esc50_overlap'].sum())}")
    print("\nClass breakdown (excluding siren):")
    print(meta_df.groupby("class").agg(slices=("fsID", "count"), unique_fsIDs=("fsID", "nunique"), esc50_overlap_slices=("esc50_overlap", "sum")).to_string())
    print(f"\nSaved metadata to: {meta_csv}")


if __name__ == "__main__":
    main()
