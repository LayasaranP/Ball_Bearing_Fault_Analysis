"""
Model evaluation utilities.

This module computes classification metrics
and visualizes confusion matrices.
"""

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

import seaborn as sns
import matplotlib.pyplot as plt
from configs.config import *


def evaluate_model(y_true, y_pred, title="Model"):

    """
    Evaluate classification performance.

    Args:
        y_true:
            Ground truth labels.

        y_pred:
            Predicted labels.

        class_names:
            Human-readable class names.
    """
    
    print(f"\n{'='*50}")
    print(f"  {title}  —  Test Results")
    print(f"{'='*50}")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Confusion Matrix — {title}")
    plt.ylabel("True label"); plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(f"confusion_matrix_{title.replace(' ','_')}.png", dpi=150)
    plt.show()