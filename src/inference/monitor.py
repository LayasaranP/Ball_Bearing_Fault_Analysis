"""
Real-time bearing fault monitoring.

This module provides streaming inference
using the trained CNN model.
"""

import numpy as np

from configs.config import *

from src.data.preprocessing import bandpass_filter


class BearingMonitor:
    """
    Wraps a trained 1D CNN model for streaming inference.
    Feed raw signal chunks; get fault predictions back.
    """

    def __init__(self, model, threshold=0.7):
        self.model     = model
        self.threshold = threshold          # min confidence to report a fault
        self.buffer    = np.array([], dtype=np.float32)

    def ingest(self, new_samples: np.ndarray) -> list[dict]:
        """
        Push new amplitude samples into the buffer.
        Returns a list of predictions whenever a full window is available.
        """
        self.buffer = np.concatenate([self.buffer, new_samples])
        results = []

        while len(self.buffer) >= WIN_SIZE:
            win  = self.buffer[:WIN_SIZE]
            self.buffer = self.buffer[STRIDE:]            # advance by stride

            # Preprocess
            filt = bandpass_filter(win)
            norm = (filt - filt.mean()) / (filt.std() + 1e-8)
            inp  = norm.reshape(1, WIN_SIZE, 1)

            probs     = self.model.predict(inp, verbose=0)[0]
            class_idx = int(np.argmax(probs))
            confidence = float(probs[class_idx])

            results.append({
                "class_id":   class_idx,
                "class_name": CLASS_NAMES[class_idx],
                "confidence": confidence,
                "alert":      class_idx != 0 and confidence >= self.threshold,
                "probs":      {n: round(float(p), 3) for n, p in zip(CLASS_NAMES, probs)},
            })

        return results

