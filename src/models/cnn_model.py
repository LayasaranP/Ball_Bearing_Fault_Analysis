"""
1D CNN model architecture.

This module defines the deep learning model
used for bearing fault classification.
"""

from tensorflow.keras import layers
from tensorflow.keras import models
from configs.config import WIN_SIZE


def build_cnn(input_len=WIN_SIZE, n_classes=4):
    """
    Lightweight 1D CNN for bearing fault classification.
    Architecture:
      Conv(64,16) → BN → ReLU → MaxPool(2)
      Conv(128,8) → BN → ReLU → MaxPool(2)
      Conv(256,4) → BN → ReLU
      GlobalAvgPool → Dense(128) + Dropout(0.4) → Softmax(4)
    """

    inp = layers.Input(shape=(input_len, 1), name="vibration_input")

    x = layers.Conv1D(64, 16, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(128, 8, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(256, 4, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax", name="fault_class")(x)

    model = models.Model(inp, out, name="BearingFaultCNN")
    return model