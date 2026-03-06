"""
train_deep_model.py
-------------------
Builds, trains, and evaluates a Keras deep-learning model to predict
worker suitability scores. Saves the model in the native Keras format.
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")           # headless – no display required
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

# TensorFlow / Keras
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress verbose TF logs
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH       = "data/workers.csv"
DL_MODEL_PATH   = "models/dl_model.keras"
SCALER_PATH     = "models/dl_scaler.joblib"
ENCODER_PATH    = "models/dl_label_encoder.joblib"
os.makedirs("models", exist_ok=True)

NUMERICAL_FEATURES   = ["experience_yrs", "rating", "price_per_hr",
                         "distance_km", "completed_jobs", "available"]
CATEGORICAL_FEATURE  = "service_type"
TARGET               = "suitability_score"


# ── Reproducibility ────────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)


def load_and_preprocess(path: str):
    df = pd.read_csv(path)
    print(f"📂  Loaded {len(df)} records")

    # Encode service_type
    le = LabelEncoder()
    df["service_type_enc"] = le.fit_transform(df[CATEGORICAL_FEATURE])

    all_features = NUMERICAL_FEATURES + ["service_type_enc"]
    X = df[all_features].values.astype(np.float32)
    y = df[TARGET].values.astype(np.float32)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, le


def build_model(input_dim: int) -> keras.Model:
    """Residual-style MLP with dropout and L2 regularisation."""
    inp = keras.Input(shape=(input_dim,), name="features")

    # Block 1
    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)

    # Block 2
    x = layers.Dense(64, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.2)(x)

    # Block 3
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.1)(x)

    # Output – single suitability score
    out = layers.Dense(1, activation="linear", name="suitability")(x)

    model = keras.Model(inputs=inp, outputs=out)
    return model


def plot_history(history, save_path="models/dl_training_history.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Deep Learning – Training History", fontsize=14, fontweight="bold")

    axes[0].plot(history.history["loss"],     label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["mae"],     label="Train MAE")
    axes[1].plot(history.history["val_mae"], label="Val MAE")
    axes[1].set_title("Mean Absolute Error")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"📈  Training plot saved to '{save_path}'")


def train():
    # 1. Data
    X, y, scaler, le = load_and_preprocess(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"🔀  Train: {len(X_train)}  |  Test: {len(X_test)}")

    # 2. Build
    model = build_model(X_train.shape[1])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=3e-3),
        loss="mse",
        metrics=["mae"],
    )
    model.summary()

    # 3. Callbacks
    cb_list = [
        callbacks.EarlyStopping(monitor="val_loss", patience=20,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=8, min_lr=1e-5, verbose=1),
        callbacks.ModelCheckpoint(DL_MODEL_PATH, monitor="val_loss",
                                  save_best_only=True, verbose=0),
    ]

    # 4. Train
    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=200,
        batch_size=32,
        callbacks=cb_list,
        verbose=1,
    )

    # 5. Evaluate
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    preds = model.predict(X_test, verbose=0).flatten()
    r2    = r2_score(y_test, preds)

    print(f"\n{'─'*45}")
    print(f"  Deep Learning Model Evaluation")
    print(f"  Test MSE  : {test_loss:.4f}")
    print(f"  Test MAE  : {test_mae:.4f}")
    print(f"  Test RMSE : {test_loss**0.5:.4f}")
    print(f"  Test R²   : {r2:.4f}")
    print(f"{'─'*45}")

    # 6. Plot
    plot_history(history)

    # 7. Save artefacts
    model.save(DL_MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(le, ENCODER_PATH)
    print(f"\n💾  Keras model  → '{DL_MODEL_PATH}'")
    print(f"💾  Scaler       → '{SCALER_PATH}'")
    print(f"💾  LabelEncoder → '{ENCODER_PATH}'")
    print("\n✅  Deep learning training complete!")


if __name__ == "__main__":
    train()
