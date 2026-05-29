"""
Hand-crafted feature extraction.

This module extracts statistical and
frequency-domain features from vibration signals.
"""

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import stats
from scipy.fft import rfft, rfftfreq
from configs.config import FS

def extract_features(window: np.ndarray, fs=FS) -> np.ndarray:
    """
    Extract 20 condition-monitoring features from one window.
    Returns a 1-D feature vector.
    """
    w = window.astype(np.float64)
    N = len(w)

    # --- Time-domain ---
    rms          = np.sqrt(np.mean(w ** 2))
    peak         = np.max(np.abs(w))
    mean_abs     = np.mean(np.abs(w))
    kurtosis     = stats.kurtosis(w)           # excess kurtosis (Fisher)
    skewness     = stats.skew(w)
    crest_factor = peak / (rms + 1e-8)
    shape_factor = rms / (mean_abs + 1e-8)
    impulse_factor = peak / (mean_abs + 1e-8)
    p2p          = np.max(w) - np.min(w)
    std          = np.std(w)

    # --- Frequency-domain (FFT band energies) ---
    freqs = rfftfreq(N, d=1 / fs)
    mag   = np.abs(rfft(w)) / N

    def band_energy(f_low, f_high):
        idx = (freqs >= f_low) & (freqs < f_high)
        return np.sum(mag[idx] ** 2)

    e_0_500   = band_energy(0,    500)
    e_500_2k  = band_energy(500,  2000)
    e_2k_4k   = band_energy(2000, 4000)
    e_4k_6k   = band_energy(4000, 6000)
    e_6k_plus = band_energy(6000, fs / 2)
    dominant_freq = freqs[np.argmax(mag[1:]) + 1]

    # --- Envelope (Hilbert) ---
    analytic    = sp_signal.hilbert(w)
    envelope    = np.abs(analytic)
    env_rms     = np.sqrt(np.mean(envelope ** 2))
    env_kurtosis = stats.kurtosis(envelope)

    return np.array([
        rms, peak, kurtosis, skewness, crest_factor,
        shape_factor, impulse_factor, p2p, std,
        e_0_500, e_500_2k, e_2k_4k, e_4k_6k, e_6k_plus,
        dominant_freq, env_rms, env_kurtosis,
        mean_abs, e_500_2k / (e_0_500 + 1e-8),   # freq ratio
        (e_2k_4k + e_4k_6k) / (e_500_2k + 1e-8), # HF ratio
    ], dtype=np.float32)


def build_feature_dataset(X_raw: np.ndarray, y: np.ndarray):
    """Convert raw windows to feature matrix for XGBoost."""
    feats = np.array([extract_features(X_raw[i, :, 0]) for i in range(len(X_raw))])
    return feats, y