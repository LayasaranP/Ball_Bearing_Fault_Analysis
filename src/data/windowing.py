"""
Sliding window utilities.

This module creates overlapping windows
for CNN training and inference.
"""

import numpy as np
from configs.config import FS, STRIDE, WIN_SIZE


def sliding_windows(sig: np.ndarray, win=WIN_SIZE, stride=STRIDE) -> np.ndarray:
    """Return array of shape (N_windows, win)."""
    starts = range(0, len(sig) - win + 1, stride)
    return np.array([sig[s:s + win] for s in starts], dtype=np.float32)


def z_normalise(windows: np.ndarray) -> np.ndarray:
    """Normalise each window independently: zero mean, unit variance."""
    mu  = windows.mean(axis=1, keepdims=True)
    std = windows.std(axis=1, keepdims=True) + 1e-8
    return (windows - mu) / std