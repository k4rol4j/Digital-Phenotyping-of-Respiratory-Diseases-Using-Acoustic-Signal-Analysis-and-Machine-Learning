"""Hand-crafted acoustic features (baseline models + sanity checks).

Run from the repo root to build the Coswara feature table (cached, ~2-5 min):
    python -m src.features
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COSWARA_FEATURES = PROJECT_ROOT / "data/processed/coswara_features.csv"

N_MFCC = 20
SPECTRAL = ["centroid", "bandwidth", "rolloff", "flatness", "zcr", "rms"]


def mfcc_stats(y: np.ndarray, sr: int, n_mfcc: int = 20, n_mels: int = 40, fmax: float | None = None) -> np.ndarray:
    """Mean and std of MFCCs and their deltas -> fixed-length vector (4 * n_mfcc).

    Used for the quick source / device checks in notebooks 02 and 04.
    """
    n_fft = 512 if sr <= 8000 else 2048
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_mels=n_mels, n_fft=n_fft,
                             hop_length=n_fft // 4, fmax=fmax)
    d = librosa.feature.delta(m, width=9) if m.shape[1] >= 9 else np.zeros_like(m)
    return np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype(np.float32)


def acoustic_features(y: np.ndarray, sr: int, n_mfcc: int = N_MFCC) -> dict[str, float]:
    """Baseline feature vector for one recording (16 kHz Coswara audio).

    * MFCC 1..n_mfcc + deltas: mean and std over time (spectral envelope / timbre)
    * spectral centroid, bandwidth, roll-off (85%), flatness, zero-crossing rate, RMS:
      mean and std over time (brightness, noisiness, loudness dynamics)
    Frames: 64 ms window, 16 ms hop at 16 kHz (n_fft=1024, hop=256), 64 mel bands.
    """
    n_fft, hop = 1024, 256
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2
    mel = librosa.feature.melspectrogram(S=S, sr=sr, n_mels=64)
    m = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=n_mfcc)
    d = librosa.feature.delta(m, width=9) if m.shape[1] >= 9 else np.zeros_like(m)
    spec = {
        "centroid": librosa.feature.spectral_centroid(S=S, sr=sr)[0],
        "bandwidth": librosa.feature.spectral_bandwidth(S=S, sr=sr)[0],
        "rolloff": librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0],
        "flatness": librosa.feature.spectral_flatness(S=S)[0],
        "zcr": librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)[0],
        "rms": librosa.feature.rms(S=np.sqrt(S), frame_length=n_fft)[0],
    }
    out = {}
    for i in range(n_mfcc):
        out[f"mfcc{i + 1}_mean"] = m[i].mean()
        out[f"mfcc{i + 1}_std"] = m[i].std()
        out[f"dmfcc{i + 1}_mean"] = d[i].mean()
        out[f"dmfcc{i + 1}_std"] = d[i].std()
    for k, v in spec.items():
        out[f"{k}_mean"] = v.mean()
        out[f"{k}_std"] = v.std()
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("mfcc", "dmfcc")) or c.split("_")[0] in SPECTRAL]


def build_coswara_features(recordings_csv: Path | None = None, out_csv: Path = COSWARA_FEATURES,
                           overwrite: bool = False) -> pd.DataFrame:
    """Compute features for every processed Coswara recording; cached in `out_csv`."""
    if out_csv.exists() and not overwrite:
        return pd.read_csv(out_csv)
    from src.coswara import OUT_CSV
    rec = pd.read_csv(recordings_csv or OUT_CSV)
    rows = []
    for i, r in enumerate(rec.itertuples()):
        y, sr = sf.read(PROJECT_ROOT / r.proc_path, dtype="float32")
        rows.append({"id": r.id, "sound": r.sound, **acoustic_features(y, sr)})
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(rec)}")
    feats = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(out_csv, index=False, float_format="%.6g")
    print(f"saved {feats.shape} -> {out_csv.relative_to(PROJECT_ROOT)}")
    return feats


if __name__ == "__main__":
    build_coswara_features(overwrite=True)
