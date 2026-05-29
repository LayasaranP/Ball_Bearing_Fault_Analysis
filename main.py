from src.data import build_dataset
from src.features import build_feature_dataset
from src.models import train_cnn, train_xgboost
from src.utils import plot_training_history, evaluate_model
from sklearn.model_selection import train_test_split
import numpy as np

if __name__ == "__main__":

    DATA_ROOT = "training_data"  # Path to the root directory containing the dataset

    print("── Step 1: Load & preprocess dataset ──")
    X, y = build_dataset(DATA_ROOT)
    print(f"\nTotal windows: {len(X)}  |  Shape: {X.shape}  |  Classes: {np.bincount(y)}")

    # ── Train / Val / Test split (stratified) ──
    X_tmp,  X_test,  y_tmp,  y_test  = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val   = train_test_split(X_tmp, y_tmp, test_size=0.176, stratify=y_tmp, random_state=42)
    # 0.176 of 0.85 ≈ 0.15 overall → gives 70 / 15 / 15 split

    print(f"\nTrain: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    # ── Train 1D CNN ──
    print("\n── Step 2: Train 1D CNN ──")
    cnn_model, history = train_cnn(X_train, y_train, X_val, y_val)
    plot_training_history(history)

    cnn_preds = np.argmax(cnn_model.predict(X_test), axis=1)
    evaluate_model(y_test, cnn_preds, "1D CNN")
    cnn_model.save("bearing_fault_cnn.keras")
    print("CNN model saved → bearing_fault_cnn.keras")

    # ── Train XGBoost baseline ──
    print("\n── Step 3: Train XGBoost baseline ──")
    X_feat_train, _ = build_feature_dataset(X_train, y_train)
    X_feat_val,   _ = build_feature_dataset(X_val,   y_val)
    X_feat_test,  _ = build_feature_dataset(X_test,  y_test)

    xgb_model = train_xgboost(X_feat_train, y_train, X_feat_val, y_val)
    xgb_preds = xgb_model.predict(X_feat_test)
    evaluate_model(y_test, xgb_preds, "XGBoost")