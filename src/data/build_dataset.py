
import os
import glob
import numpy as np
from configs.config import CLASS_FOLDERS
from loader import load_signal
from windowing import sliding_windows, z_normalise
from preprocessing import bandpass_filter


def build_dataset(data_root: str):
    """
    Walk CLASS_FOLDERS, load every .xlsx, filter, window, normalise.
    Returns X (N, WIN_SIZE, 1)  and  y (N,) as int labels.
    """
    X_list, y_list = [], []

    for folder, label in CLASS_FOLDERS.items():
        folder_path = os.path.join(data_root, folder)
        files = glob.glob(os.path.join(folder_path, "*.xlsx"))
        if not files:
            print(f"[WARNING] No files found in {folder_path}")
            continue

        for fp in files:
            raw   = load_signal(fp)
            filt  = bandpass_filter(raw)
            wins  = sliding_windows(filt)
            norm  = z_normalise(wins)
            X_list.append(norm)
            y_list.extend([label] * len(norm))
            print(f"  {os.path.basename(fp):20s} → {len(norm)} windows  (class {label})")

    X = np.stack(np.concatenate(X_list, axis=0))[..., np.newaxis]  # (N, 256, 1)
    y = np.array(y_list, dtype=np.int32)
    return X, y