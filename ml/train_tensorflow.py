import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

FEATURE_COLS = [
    "exercise_id",
    "l_shoulder_angle",
    "r_shoulder_angle",
    "l_elbow_angle",
    "r_elbow_angle",
    "l_hip_angle",
    "r_hip_angle",
    "shoulder_y_diff_norm",
    "mean_conf",
]
TARGET_COL = "label"


def train_model(
    csv_path="data/processed_angles.csv",
    model_out="models/kine_classifier.keras",
    scaler_out="models/scaler.json",
    epochs=45,
    batch_size=32,
):
    df = pd.read_csv(csv_path).dropna()
    if len(df) < 20:
        raise ValueError(
            f"Seulement {len(df)} lignes dans {csv_path}. Ajoute davantage de vidéos ou de données avant d'entraîner."
        )

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8

    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std

    model = keras.Sequential([
        layers.Input(shape=(len(FEATURE_COLS),)),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.15),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        )
    ]

    model.fit(
        X_train_norm,
        y_train,
        validation_data=(X_val_norm, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(X_val_norm, y_val, verbose=0)
    print(f"Résultat validation -> loss: {val_loss:.4f} | accuracy: {val_acc:.4f}")

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_out)

    scaler_data = {
        "features": FEATURE_COLS,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    with open(scaler_out, "w", encoding="utf-8") as f:
        json.dump(scaler_data, f, indent=2)

    print(f"Modèle enregistré dans {model_out} et scaler dans {scaler_out}")


if __name__ == "__main__":
    train_model()