"""
Global configuration settings for the bearing fault classification system.

This module stores:
- Signal processing parameters
- Training hyperparameters
- Dataset class mappings
"""

# ─────────────────────────────────────────────
# 0.  CONFIGURATION
# ─────────────────────────────────────────────
FS          = 12800          # Sampling frequency (Hz)
WIN_SIZE    = 256            # Sliding window length (samples)
STRIDE      = 128            # Step size  (50 % overlap)
BATCH_SIZE  = 32
EPOCHS      = 50
LR          = 1e-3

# Map folder names → class labels
# Organise your data like:
#   data/
#     healthy/        HB1.xlsx, HB2.xlsx, ...
#     inner_race/     IR1.xlsx, IR2.xlsx, ...
#     outer_race/     OR1.xlsx, OR2.xlsx, ...
#     cage_fault/     CF1.xlsx, CF2.xlsx, ...
CLASS_FOLDERS = {
    "healthy":     0,
    "inner_race":  1,
    "outer_race":  2,
    "cage_fault":  3,
}
CLASS_NAMES = ["Healthy", "Inner Race", "Outer Race", "Cage Fault"]
