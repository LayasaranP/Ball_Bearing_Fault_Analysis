"""
XGBoost training module.

This module provides utilities for training
an XGBoost classifier for bearing fault
classification using hand-crafted features.
"""

from xgboost import XGBClassifier


def train_xgboost(X_feat_train, y_train, X_feat_val, y_val):
    """
    Train an XGBoost classifier for bearing fault classification.

    The model is trained using hand-crafted statistical
    and frequency-domain features extracted from
    vibration signal windows.

    Model Features:
    - Gradient boosted decision trees
    - Multi-class classification
    - Validation monitoring
    - Regularized ensemble learning

    Args:
        X_feat_train:
            Training feature matrix of shape
            (N_samples, N_features).

        y_train:
            Training labels.

        X_feat_val:
            Validation feature matrix.

        y_val:
            Validation labels.

    Returns:
        XGBClassifier:
            Trained XGBoost model.

    Example:
        >>> model = train_xgboost(
        ...     X_train,
        ...     y_train,
        ...     X_val,
        ...     y_val
        ... )

    Notes:
        - Uses multi-class log loss evaluation.
        - Validation performance is printed every 50 rounds.
        - Random seed is fixed for reproducibility.
    """

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
    )
    xgb.fit(
        X_feat_train,
        y_train,
        eval_set=[(X_feat_val, y_val)],
        verbose=50,
    )
    return xgb
