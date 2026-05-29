"""
Signal preprocessing utilities.

This module provides filtering and preprocessing
functions for vibration signals.
"""

import numpy as np
from scipy import signal as sp_signal
from configs.config import FS


def bandpass_filter(sig: np.ndarray, lowcut=500, highcut=6000, fs=FS, order=4) -> np.ndarray:
    """Butterworth bandpass — removes low-freq shaft noise and high-freq noise."""
    nyq = fs / 2
    b, a = sp_signal.butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return sp_signal.filtfilt(b, a, sig).astype(np.float32)