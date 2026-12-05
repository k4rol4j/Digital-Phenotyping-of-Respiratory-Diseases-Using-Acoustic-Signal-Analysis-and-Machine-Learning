"""Preprocessing and splitting for the Coswara subset (phone / computer microphone recordings).

Input: output of `scripts/prepare_coswara.py`
    data/raw/coswara/coswara_selected.csv      one row per participant
    data/raw/coswara/audio/<id>/<sound>.flac   16 kHz mono

Pipeline per recording
----------------------
1. keep only recordings that exist, are >= MIN_DURATION s long and were rated
   good (1) or excellent (2) by the dataset authors (quality 0 = bad, e.g. silence,
   speech instead of cough)
2. high-pass 50 Hz (Butterworth, zero-phase): removes DC offset and handling rumble.
   No low-pass - cough and breathing are broadband, the 16 kHz rate keeps 0-8 kHz.
3. RMS normalisation - participants used different devices and gain settings, so
   absolute loudness is not informative.

Split
-----
One participant = one group (each has up to 4 recordings), so all recordings of a
person land in the same split. Stratified by `group`, seed 42: ~20% of participants
-> test, the rest -> 5 CV folds.

Run from the repo root:  python -m src.coswara   (add --resume to skip existing files)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data/raw/coswara"
OUT_AUDIO = PROJECT_ROOT / "data/interim/coswara_16k"
OUT_CSV = PROJECT_ROOT / "data/processed/coswara_recordings.csv"

SOUNDS = ["breathing-deep", "breathing-shallow", "cough-heavy", "cough-shallow"]
SR = 16000
HIGHPASS_HZ = 50.0
TARGET_RMS = 0.05
MIN_DURATION = 1.0
MIN_QUALITY = 1
SEED = 42


def highpass(y: np.ndarray, sr: int, cutoff: float = HIGHPASS_HZ, order: int = 4) -> np.ndarray:
    sos = butter(order, cutoff, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def rms_normalize(y: np.ndarray, target_rms: float = TARGET_RMS, eps: float = 1e-8) -> np.ndarray:
    y = y - y.mean()
    y = y * (target_rms / (np.sqrt(np.mean(y**2)) + eps))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def preprocess_signal(y: np.ndarray, sr: int = SR) -> np.ndarray:
    return rms_normalize(highpass(y, sr))


def to_long(participants: pd.DataFrame) -> pd.DataFrame:
    """One row per (participant, sound) with quality, duration and original sample rate."""
    rows = []
    keep_cols = ["id", "group", "asthma", "cld", "pneumonia", "covid", "a", "g", "covid_status", "record_date", "l_c"]
    for snd in SOUNDS:
        part = participants[keep_cols].copy()
        part["sound"] = snd
        part["quality"] = participants[f"quality_{snd}"]
        part["duration_s"] = participants[f"duration_{snd}"]
        part["orig_sr"] = participants[f"orig_sr_{snd}"]
        part["error"] = participants[f"error_{snd}"].fillna("")
        part["raw_path"] = "data/raw/coswara/audio/" + part["id"] + f"/{snd}.flac"
        rows.append(part)
    return pd.concat(rows, ignore_index=True).rename(columns={"a": "age", "g": "sex", "l_c": "country"})


def exclusion_reason(rec: pd.DataFrame) -> pd.Series:
    return pd.Series(np.select(
        [rec.error != "", rec.duration_s.fillna(0) < MIN_DURATION, rec.quality.fillna(0) < MIN_QUALITY],
        ["missing_or_empty", "too_short", "low_quality"], default=""), index=rec.index)


def make_splits(participants: pd.DataFrame, n_test_folds: int = 5, n_cv_folds: int = 5, seed: int = SEED) -> pd.DataFrame:
    """Participant-level stratified split -> columns `split` (train/test) and `cv_fold` (-1 for test)."""
    p = participants[["id", "group"]].drop_duplicates("id").reset_index(drop=True)
    outer = StratifiedKFold(n_splits=n_test_folds, shuffle=True, random_state=seed)
    _, test_idx = next(outer.split(p, p.group))
    p["split"] = "train"
    p.loc[test_idx, "split"] = "test"
    p["cv_fold"] = -1
    tr = p[p.split == "train"]
    inner = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=seed)
    for k, (_, v) in enumerate(inner.split(tr, tr.group)):
        p.loc[tr.index[v], "cv_fold"] = k
    return p[["id", "split", "cv_fold"]]


def run(raw_dir: Path = RAW_DIR, out_audio: Path = OUT_AUDIO, out_csv: Path = OUT_CSV,
        overwrite: bool = True) -> pd.DataFrame:
    """overwrite=False skips audio files that already exist (resume an interrupted run)."""
    participants = pd.read_csv(raw_dir / "coswara_selected.csv")
    rec = to_long(participants)
    rec["excluded"] = exclusion_reason(rec)
    print("exclusions:", rec.excluded.replace("", "kept").value_counts().to_dict())

    kept = rec[rec.excluded == ""].copy()
    proc = []
    for r in kept.itertuples():
        dst = out_audio / r.id / f"{r.sound}.wav"
        if overwrite or not dst.exists():
            y, sr = sf.read(PROJECT_ROOT / r.raw_path, dtype="float32")
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst, preprocess_signal(y, sr), sr, subtype="FLOAT")
        proc.append(dst.relative_to(PROJECT_ROOT).as_posix())
    kept["proc_path"] = proc

    # split on participants that still have at least one recording
    kept = kept.merge(make_splits(kept), on="id")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(out_csv, index=False)
    rec[rec.excluded != ""][["id", "group", "sound", "excluded"]].to_csv(
        out_csv.with_name(out_csv.stem + "_excluded.csv"), index=False)
    print(f"saved {len(kept)} recordings of {kept.id.nunique()} participants -> {out_csv.relative_to(PROJECT_ROOT)}")
    return kept


if __name__ == "__main__":
    import sys
    run(overwrite="--resume" not in sys.argv)
