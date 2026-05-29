"""
CNN training pipeline.

This module:
- Loads dataset
- Preprocesses signals
- Trains CNN model
- Saves trained model
"""

from configs.config import *

from src.models.cnn_model import build_cnn
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


def train_cnn(X_train, y_train, X_val, y_val):

    n_classes = len(CLASS_NAMES)
    model = build_cnn(WIN_SIZE, n_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True, monitor="val_accuracy"),
        ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )
    return model, history