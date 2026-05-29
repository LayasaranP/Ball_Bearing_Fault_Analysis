"""
Data loading utilities.

This module contains helper functions for reading
bearing vibration signals from Excel files.
"""

import pandas as pd
import numpy as np


def load_signal(filepath: str) -> np.ndarray:
    """Read amplitude (2nd column) from an .xlsx file."""
    df = pd.read_excel(filepath, header=0)
    return df.iloc[:, 1].values.astype(np.float32)