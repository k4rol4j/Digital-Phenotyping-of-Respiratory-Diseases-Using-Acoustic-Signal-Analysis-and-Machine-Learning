"""Simple hand-crafted features (baseline + sanity checks)."""
from __future__ import annotations

import librosa
import numpy as np


def mfcc_stats(y: np.ndarray, sr: int, n_mfcc: int = 20, n_mels: int = 40, fmax: float | None = None) -> np.ndarray:
    """Mean and std of MFCCs and their deltas -> fixed-length vector (4 * n_mfcc)."""
    n_fft = 512 if sr <= 8000 else 2048
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_mels=n_mels, n_fft=n_fft,
                             hop_length=n_fft // 4, fmax=fmax)
    d = librosa.feature.delta(m, width=9) if m.shape[1] >= 9 else np.zeros_like(m)
    return np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype(np.float32)
