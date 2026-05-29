# Ball Bearing Fault Analysis

A machine learning pipeline for classifying rolling element bearing faults from vibration signals. The system uses signal processing, hand-crafted feature engineering, a 1D Convolutional Neural Network (CNN), and an XGBoost baseline to detect and classify bearing defects in real time.

---

## What It Does

This project takes raw vibration signals collected from bearings under various fault conditions and:

1. **Loads** `.xlsx` vibration recordings (time + amplitude)
2. **Filters** the signal with a Butterworth bandpass filter (500–6000 Hz) to remove shaft noise and high-frequency interference
3. **Segments** the filtered signal into overlapping windows (256 samples, 50% overlap)
4. **Normalises** each window to zero mean and unit variance
5. **Trains** two classifiers:
   - A **1D CNN** that learns features directly from the raw windowed signal
   - An **XGBoost** baseline that operates on 20 hand-crafted statistical and frequency-domain features
6. **Evaluates** both models with classification reports and confusion matrices
7. **Supports real-time monitoring** via a streaming `BearingMonitor` class

### Fault Classes

The system classifies bearings into **5 condition categories**:

| Class ID | Condition           | Training Data Folder                                      |
| -------- | ------------------- | --------------------------------------------------------- |
| 0        | Healthy             | `HEALTHY -12GM UNBALANCE - 1000-1500-2000RPM`             |
| 1        | Inner Race Fault    | `INNER RACE FAULT-12GM UNBALANCE - 1000-1500-2000RPM`     |
| 2        | Outer Race Fault    | `OUTERRACE FAULT-12GM UNBALANCE - 1000-1500-2000RPM`      |
| 3        | Cage Fault          | `CAGE FAULT-12GM UNBALANCE - 1000-1500-2000RPM`           |
| 4        | Ball Fault          | `BALL FAULT-12GM UNBALANCE - 1000-1500-2000RPM`           |

> **Note:** The current `src/configs/config.py` only maps 4 classes (missing Ball Fault). You must update `CLASS_FOLDERS` and `CLASS_NAMES` to include all 5 classes before training on the full dataset.

---

## How It Works

### Signal Processing Pipeline

```
Raw .xlsx Signal
       ↓
Bandpass Filter (Butterworth, 500–6000 Hz, order 4)
       ↓
Sliding Window Segmentation (256 samples, stride 128)
       ↓
Z-score Normalization (per window)
       ↓
┌──────────────────┬───────────────────────┐
│   1D CNN Path    │    XGBoost Path       │
│  (raw windows)   │  (20 features/window) │
└──────────────────┴───────────────────────┘
       ↓                      ↓
Fault Classification    Fault Classification
```

### 1D CNN Architecture

The CNN receives a normalized window of shape `(256, 1)` and outputs softmax probabilities over the fault classes:

```
Input (256 × 1)
    ↓
Conv1D(64 filters, kernel=16) → BatchNorm → ReLU → MaxPool(2)
    ↓
Conv1D(128 filters, kernel=8) → BatchNorm → ReLU → MaxPool(2)
    ↓
Conv1D(256 filters, kernel=4) → BatchNorm → ReLU
    ↓
GlobalAveragePooling1D
    ↓
Dense(128, ReLU) → Dropout(0.4)
    ↓
Dense(n_classes, Softmax)
```

Training uses:
- **Optimizer:** Adam (lr = 1e-3)
- **Loss:** Sparse categorical cross-entropy
- **Callbacks:** EarlyStopping (patience 10), ReduceLROnPlateau (factor 0.5, patience 5)
- **Data split:** 70% train / 15% validation / 15% test (stratified)

### XGBoost Feature Engineering

Each window is transformed into a **20-dimensional feature vector** consisting of:

| Category             | Features                                                                        |
| -------------------- | ------------------------------------------------------------------------------- |
| **Time-domain**      | RMS, Peak, Kurtosis, Skewness, Crest Factor, Shape Factor, Impulse Factor, P2P, Std, Mean Abs |
| **Frequency-domain** | FFT band energies (0–500, 500–2k, 2k–4k, 4k–6k, 6k+ Hz), Dominant frequency, Frequency ratio, HF ratio |
| **Envelope**         | Hilbert envelope RMS, Envelope kurtosis                                         |

XGBoost configuration: 300 estimators, max depth 6, learning rate 0.05, subsample 0.8.

### Real-Time Monitoring

The `BearingMonitor` class provides streaming inference. It maintains an internal buffer and produces predictions whenever a full window (256 samples) is available:

```python
from src.inference.monitor import BearingMonitor

monitor = BearingMonitor(trained_model, threshold=0.7)
predictions = monitor.ingest(new_signal_chunk)

for p in predictions:
    if p["alert"]:
        print(f"🚨 FAULT: {p['class_name']} ({p['confidence']*100:.1f}%)")
    else:
        print(f"✓ OK: {p['class_name']} ({p['confidence']*100:.1f}%)")
```

Each prediction returns:
```python
{
    "class_id":   1,
    "class_name": "Inner Race",
    "confidence": 0.96,
    "alert":      True,    # True if fault detected with confidence ≥ threshold
    "probs":      {"Healthy": 0.02, "Inner Race": 0.96, "Outer Race": 0.01, "Cage Fault": 0.01}
}
```

---

## Project Structure

```text
Ball Bearing Fault Analysis/
│
├── main.py                          # Entry point — trains CNN + XGBoost, evaluates both
├── realtime_inference.py            # Demo script for BearingMonitor streaming inference
├── requirements.txt                 # Python dependencies
├── pyproject.toml                   # Project metadata
├── .python-version                  # Python 3.12
├── .gitignore
├── README.md
│
├── src/                             # Source package
│   ├── __init__.py
│   │
│   ├── configs/
│   │   └── config.py                # Global settings: FS, WIN_SIZE, STRIDE, CLASS_FOLDERS, etc.
│   │
│   ├── data/
│   │   ├── loader.py                # load_signal() — reads amplitude from .xlsx files
│   │   ├── preprocessing.py         # bandpass_filter() — Butterworth bandpass filter
│   │   ├── windowing.py             # sliding_windows(), z_normalise()
│   │   └── build_dataset.py         # build_dataset() — orchestrates full data pipeline
│   │
│   ├── features/
│   │   └── feature_extraction.py    # extract_features(), build_feature_dataset()
│   │
│   ├── models/
│   │   └── cnn_model.py             # build_cnn() — defines the 1D CNN architecture
│   │
│   ├── training/
│   │   ├── train_cnn.py             # train_cnn() — compiles & fits the CNN
│   │   └── train_xgboost.py         # train_xgboost() — trains XGBoost classifier
│   │
│   ├── evaluation/
│   │   ├── metrics.py               # evaluate_model() — classification report + confusion matrix
│   │   └── training_history.py      # plot_training_history() — loss/accuracy curves
│   │
│   └── inference/
│       └── monitor.py               # BearingMonitor class — streaming fault detection
│
└── training_data/                   # Vibration recordings (120 .xlsx files per class)
    ├── HEALTHY -12GM UNBALANCE - 1000-1500-2000RPM/
    ├── INNER RACE FAULT-12GM UNBALANCE - 1000-1500-2000RPM/
    ├── OUTERRACE FAULT-12GM UNBALANCE - 1000-1500-2000RPM/
    ├── CAGE FAULT-12GM UNBALANCE - 1000-1500-2000RPM/
    └── BALL FAULT-12GM UNBALANCE - 1000-1500-2000RPM/
```

### Dataset Format

Each `.xlsx` file contains two columns:

| Column   | Description                      |
| -------- | -------------------------------- |
| Column 0 | Time (seconds)                   |
| Column 1 | Vibration amplitude              |

The dataset contains **600 recordings total** (120 per fault class), captured at 1000, 1500, and 2000 RPM with 12 gm unbalance.

---

## How to Use

### 1. Prerequisites

- Python ≥ 3.12
- pip

### 2. Clone & Install

```bash
git clone <repository-url>
cd "Ball Bearing Fault Analysis"
```

Create a virtual environment:

```bash
# Linux / macOS
python -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Prepare Training Data

Place your `.xlsx` vibration files in `training_data/` organized by fault type. The folder names must match the keys defined in `src/configs/config.py` → `CLASS_FOLDERS`.

> **Important:** Update `CLASS_FOLDERS` in `src/configs/config.py` to match your actual folder names before training. The current config expects folder names like `healthy/`, `inner_race/`, etc., but the actual training data uses longer descriptive names.

### 4. Configure Parameters

Edit `src/configs/config.py` to adjust:

```python
FS          = 12800   # Sampling frequency (Hz)
WIN_SIZE    = 256     # Window length (samples)
STRIDE      = 128     # Step size (50% overlap)
BATCH_SIZE  = 32      # Training batch size
EPOCHS      = 50      # Max training epochs
LR          = 1e-3    # Initial learning rate
```

### 5. Train Models

Run the main training pipeline:

```bash
python main.py
```

This will:
1. Load all `.xlsx` files from `training_data/`, apply bandpass filtering, windowing, and normalization
2. Split data into 70/15/15 train/val/test sets (stratified)
3. Train the 1D CNN with EarlyStopping and learning rate scheduling
4. Evaluate CNN on the test set — prints classification report, saves confusion matrix
5. Extract hand-crafted features and train XGBoost baseline
6. Evaluate XGBoost on the test set

**Outputs:**
- `bearing_fault_cnn.keras` — Trained CNN model
- `training_history.png` — Loss and accuracy curves
- `confusion_matrix_1D_CNN.png` — CNN confusion matrix
- `confusion_matrix_XGBoost.png` — XGBoost confusion matrix

### 6. Real-Time Inference

After training, use the `BearingMonitor` for streaming fault detection:

```python
from tensorflow.keras.models import load_model
from src.inference.monitor import BearingMonitor

# Load trained model
model = load_model("bearing_fault_cnn.keras")

# Create monitor with fault alert threshold
monitor = BearingMonitor(model, threshold=0.7)

# Feed new vibration samples (as numpy array)
predictions = monitor.ingest(new_signal_samples)

for p in predictions:
    status = "🚨 FAULT" if p["alert"] else "✓ OK"
    print(f"{status}  |  {p['class_name']} ({p['confidence']*100:.1f}%)")
```

---

## Configuration Reference

| Parameter       | Default | Description                          |
| --------------- | ------- | ------------------------------------ |
| `FS`            | 12800   | Sampling frequency in Hz             |
| `WIN_SIZE`      | 256     | Sliding window size in samples       |
| `STRIDE`        | 128     | Window step size (50% overlap)       |
| `BATCH_SIZE`    | 32      | Training batch size                  |
| `EPOCHS`        | 50      | Maximum training epochs              |
| `LR`            | 1e-3    | Initial Adam learning rate           |
| `CLASS_FOLDERS` | dict    | Maps folder names → integer labels   |
| `CLASS_NAMES`   | list    | Human-readable class labels          |

---

## Dependencies

| Package      | Minimum Version | Purpose                        |
| ------------ | --------------- | ------------------------------ |
| numpy        | ≥ 1.24.0        | Numerical computing            |
| pandas       | ≥ 2.0.0         | Data loading                   |
| openpyxl     | ≥ 3.1.0         | Excel file parsing             |
| scipy        | ≥ 1.10.0        | Signal processing & statistics |
| scikit-learn | ≥ 1.3.0         | Train/test split, metrics      |
| xgboost      | ≥ 2.0.0         | XGBoost classifier             |
| tensorflow   | ≥ 2.15.0        | 1D CNN model                   |
| matplotlib   | ≥ 3.7.0         | Plotting                       |
| seaborn      | ≥ 0.12.0        | Confusion matrix heatmaps      |

---

## Evaluation Metrics

The system evaluates models using:

- **Accuracy** — Overall correct predictions
- **Precision** — Per-class positive predictive value
- **Recall** — Per-class sensitivity
- **F1-score** — Harmonic mean of precision and recall
- **Confusion matrix** — Visualized as a heatmap and saved as PNG

---

## Troubleshooting

### TensorFlow GPU Not Detected

Verify your CUDA installation:

```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

### Excel File Read Errors

Ensure `openpyxl` is installed:

```bash
pip install openpyxl
```

### Memory Issues

Reduce `WIN_SIZE` and `BATCH_SIZE` in `src/configs/config.py`.

### Import Errors

If you see `ModuleNotFoundError`, ensure you are running from the project root directory and that each subdirectory under `src/` has an `__init__.py` file.

---

## Known Issues

1. **Missing `__init__.py` files** — Subdirectories under `src/` (`configs/`, `data/`, `features/`, `models/`, `training/`, `evaluation/`, `inference/`) are missing `__init__.py` files, which prevents Python from recognizing them as packages.
2. **Import path mismatches** — Some internal modules use bare imports (e.g., `from configs.config import ...`) instead of fully qualified paths (e.g., `from src.configs.config import ...`).
3. **`CLASS_FOLDERS` mismatch** — The config maps 4 classes with short folder names, but the actual `training_data/` directory contains 5 classes with long descriptive names. Update the config before training.
4. **`realtime_inference.py`** — Contains a hardcoded Colab path (`/content/IR111.xlsx`) and imports a module object instead of a trained model.

---

## License

This project is licensed under the MIT License.
