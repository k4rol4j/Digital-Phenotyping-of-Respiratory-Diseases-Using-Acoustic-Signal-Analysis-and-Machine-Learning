"""Signal preprocessing for the Asthma Detection Dataset v2.

Why this module exists
----------------------
The dataset mixes recordings from at least three sources (Fraiwan et al. 2021
database recorded at 4 kHz, ICBHI 2017, and the dataset authors' own
recordings). In our copy, sample rate is strongly tied to the label: every
`healthy` file is 44.1 kHz, while ~91% of `asthma` files are 4 kHz.
A classifier trained on raw files can therefore learn "which device/source"
instead of "which disease".

Pipeline (per file)
-------------------
1. load as mono float32 at native sample rate
2. resample DOWN to a common rate (default 4 kHz = lowest rate in the data;
   librosa's resampler applies an anti-aliasing filter). Upsampling 4 kHz files
   to 44.1 kHz would NOT help: they have no content above 2 kHz, so the empty
   upper band would still reveal the source.
3. band-pass 50-1800 Hz (Butterworth, zero-phase). Removes DC / heart-sound /
   handling rumble below 50 Hz; upper edge sits safely below 2 kHz Nyquist.
   In this dataset ~99% of signal energy is below ~300 Hz anyway.
4. RMS normalisation. The dataset authors manually amplified files in WavePad,
   so absolute loudness carries no physiological meaning.

Dataset-level steps
-------------------
* drop exact duplicate recordings (12 pairs found, sometimes under different
  patient IDs)
* drop files shorter than `min_duration` s (3 files < 1.5 s)
* build patient groups: (label, Pxx) pairs, merged whenever two groups share an
  identical recording -> prevents train/test leakage
* stratified, grouped hold-out test split + grouped CV folds on the rest

Processed audio is saved WITHOUT padding; use `fix_length` at model time so
the choice (pad / crop / windows) stays an experiment parameter.

Run from the repo root:  python -m src.preprocessing
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TARGET_SR = 4000
BAND = (50.0, 1800.0)
TARGET_RMS = 0.05
MIN_DURATION = 1.5
SEED = 42


# ---------------------------------------------------------------------------
# signal-level functions
# ---------------------------------------------------------------------------
def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int, int]:
    """Load mono audio and resample to `target_sr`. Returns (y, target_sr, original_sr)."""
    y, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if orig_sr != target_sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr, res_type="soxr_hq")
    return y.astype(np.float32), target_sr, orig_sr


def bandpass(y: np.ndarray, sr: int, low: float = BAND[0], high: float = BAND[1], order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass."""
    if high >= sr / 2:
        raise ValueError(f"high cut-off {high} Hz must be below Nyquist ({sr / 2} Hz)")
    sos = butter(order, [low, high], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def rms_normalize(y: np.ndarray, target_rms: float = TARGET_RMS, eps: float = 1e-8) -> np.ndarray:
    """Scale to a fixed RMS level, then hard-limit to [-1, 1] so the file can be written as WAV."""
    y = y - y.mean()
    y = y * (target_rms / (np.sqrt(np.mean(y**2)) + eps))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def preprocess_signal(y: np.ndarray, sr: int) -> np.ndarray:
    return rms_normalize(bandpass(y, sr))


def fix_length(y: np.ndarray, sr: int, duration: float = 6.0, mode: str = "repeat") -> np.ndarray:
    """Pad or crop to exactly `duration` seconds.

    mode="repeat" tiles the signal (no artificial silence, which could itself
    become a class cue since short files are concentrated in asthma/pneumonia);
    mode="zero" pads with zeros at the end.
    """
    n = int(round(duration * sr))
    if len(y) >= n:
        return y[:n]
    if mode == "repeat":
        return np.resize(y, n).astype(np.float32)  # np.resize repeats the array
    if mode == "zero":
        return np.pad(y, (0, n - len(y)))
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# dataset-level functions
# ---------------------------------------------------------------------------
def audio_hash(path: str | Path) -> str:
    """Hash of the decoded samples (rounded), so identical audio in different files matches."""
    y, _ = sf.read(str(path), dtype="float32", always_2d=False)
    return hashlib.md5(np.round(y, 4).tobytes()).hexdigest()


def parse_patient_id(filename: str) -> str | None:
    m = re.match(r"^(P\d+)", filename)
    return m.group(1) if m else None


def build_groups(df: pd.DataFrame) -> pd.Series:
    """Patient groups = (label, Pxx), merged (union-find) when they share identical audio.

    Pxx numbering restarts in every class folder, so P10 in `copd` is not P10 in
    `healthy`; and identical recordings appear under different Pxx, so Pxx alone
    is not a reliable person ID.
    """
    base = df["label"] + "_" + df["patient_id"].fillna("unknown")
    parent = {g: g for g in base.unique()}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for _, grp in df.groupby("audio_hash"):
        gs = base.loc[grp.index].unique()
        for g in gs[1:]:
            parent[find(g)] = find(gs[0])
    return base.map(find)


def make_splits(df: pd.DataFrame, n_test_folds: int = 5, n_cv_folds: int = 5, seed: int = SEED) -> pd.DataFrame:
    """Grouped + stratified split: ~1/n_test_folds of groups -> test, the rest -> CV folds."""
    df = df.copy()
    outer = StratifiedGroupKFold(n_splits=n_test_folds, shuffle=True, random_state=seed)
    _, test_idx = next(outer.split(df, df["label"], df["group_id"]))
    df["split"] = "train"
    df.iloc[test_idx, df.columns.get_loc("split")] = "test"

    df["cv_fold"] = -1
    train = df[df["split"] == "train"]
    inner = StratifiedGroupKFold(n_splits=n_cv_folds, shuffle=True, random_state=seed)
    for k, (_, val_idx) in enumerate(inner.split(train, train["label"], train["group_id"])):
        df.loc[train.index[val_idx], "cv_fold"] = k
    return df


def run(raw_meta: Path, out_audio_dir: Path, out_csv: Path, target_sr: int = TARGET_SR) -> pd.DataFrame:
    meta = pd.read_csv(raw_meta)
    df = meta[["filepath", "label", "samplerate", "duration_s"]].rename(
        columns={"filepath": "raw_path", "samplerate": "orig_sr", "duration_s": "orig_duration_s"}
    )
    df["filename"] = df["raw_path"].str.split("/").str[-1]
    df["patient_id"] = df["filename"].map(parse_patient_id)

    print("hashing audio for duplicate detection ...")
    df["audio_hash"] = [audio_hash(PROJECT_ROOT / p) for p in df["raw_path"]]
    df["group_id"] = build_groups(df)

    dup = df["audio_hash"].duplicated(keep="first")
    short = df["orig_duration_s"] < MIN_DURATION
    df["excluded"] = np.select([dup, short], ["duplicate", "too_short"], default="")
    print(f"excluded: {dup.sum()} duplicates, {(short & ~dup).sum()} shorter than {MIN_DURATION}s")

    keep = df[df["excluded"] == ""].copy()
    print(f"preprocessing {len(keep)} files -> {target_sr} Hz ...")
    proc_paths, durations = [], []
    for row in keep.itertuples():
        y, sr, _ = load_audio(PROJECT_ROOT / row.raw_path, target_sr)
        y = preprocess_signal(y, sr)
        out = out_audio_dir / row.label / row.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, y, sr, subtype="FLOAT")
        proc_paths.append(out.relative_to(PROJECT_ROOT).as_posix())
        durations.append(len(y) / sr)
    keep["proc_path"] = proc_paths
    keep["duration_s"] = durations

    keep = make_splits(keep)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    keep.to_csv(out_csv, index=False)
    df.loc[df["excluded"] != "", ["raw_path", "label", "excluded"]].to_csv(
        out_csv.with_name(out_csv.stem + "_excluded.csv"), index=False
    )
    print(f"saved {len(keep)} rows to {out_csv.relative_to(PROJECT_ROOT)}")
    return keep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta", default=PROJECT_ROOT / "data/processed/metadata.csv", type=Path)
    p.add_argument("--audio-out", default=PROJECT_ROOT / "data/interim/audio_4k", type=Path)
    p.add_argument("--csv-out", default=PROJECT_ROOT / "data/processed/dataset_4k.csv", type=Path)
    a = p.parse_args()
    run(a.meta, a.audio_out, a.csv_out)


if __name__ == "__main__":
    main()
