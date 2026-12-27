"""TensorFlow / Keras MLP implementation with Early Stopping."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class TensorFlowTrainer:
    """Manages TensorFlow/Keras model training and evaluation."""

    def __init__(
        self,
        in_features: int = 10,
        lr: float = 1e-3,
        batch_size: int = 32,
        epochs: int = 200,
        patience: int = 15,
        dropout_p: float = 0.1,
        random_state: int = 42,
        standardize_target: bool = False,
    ):
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is not installed. Install tensorflow to use TensorFlowTrainer.")

        self.in_features = in_features
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.dropout_p = dropout_p
        self.random_state = random_state
        self.standardize_target = bool(standardize_target)
        self.target_mean_: float | None = None
        self.target_scale_: float = 1.0

        tf.keras.utils.set_random_seed(random_state)
        self.model = self._build_model()
        self.history_records: List[Dict[str, float]] = []

    def _transform_target(self, y: np.ndarray) -> np.ndarray:
        values = np.asarray(y, dtype=np.float32)
        if self.standardize_target:
            return (values - self.target_mean_) / self.target_scale_
        return values

    def _inverse_target(self, y: np.ndarray) -> np.ndarray:
        if self.standardize_target:
            return y * self.target_scale_ + self.target_mean_
        return y

    def _build_model(self) -> keras.Model:
        model = keras.Sequential([
            layers.Input(shape=(self.in_features,)),
            layers.Dense(16, activation="relu"),
            layers.Dropout(self.dropout_p),
            layers.Dense(8, activation="relu"),
            layers.Dropout(self.dropout_p),
            layers.Dense(1, activation="linear"),
        ])
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.lr),
            loss="mean_squared_error",
        )
        return model

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> TensorFlowTrainer:
        y_tr_raw = np.asarray(y_train, dtype=np.float32).reshape(-1, 1)
        y_val_raw = np.asarray(y_val, dtype=np.float32).reshape(-1, 1)
        if self.standardize_target:
            self.target_mean_ = float(np.mean(y_tr_raw))
            scale = float(np.std(y_tr_raw))
            self.target_scale_ = scale if scale > 0.0 else 1.0
        else:
            self.target_mean_ = 0.0
            self.target_scale_ = 1.0

        y_tr_scaled = self._transform_target(y_tr_raw)
        y_val_scaled = self._transform_target(y_val_raw)
        scale_squared = float(self.target_scale_ ** 2)

        early_stopping = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=self.patience,
            restore_best_weights=True,
            mode="min",
        )

        hist = self.model.fit(
            X_train,
            y_tr_scaled,
            validation_data=(X_val, y_val_scaled),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[early_stopping],
            verbose=0,
        )

        for ep, (tr, val) in enumerate(zip(hist.history["loss"], hist.history["val_loss"]), start=1):
            self.history_records.append({
                "epoch": ep,
                "train_mse": float(tr) * scale_squared,
                "val_mse": float(val) * scale_squared,
            })

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = self.model.predict(X, verbose=0)
        return self._inverse_target(np.asarray(preds, dtype=np.float64).ravel())

    def predict_mc_dropout(
        self, X: np.ndarray, n_samples: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return MC-dropout mean and SD in original target units."""
        if (
            isinstance(n_samples, (bool, np.bool_))
            or not isinstance(n_samples, (int, np.integer))
            or n_samples < 1
        ):
            raise ValueError("n_samples must be a positive integer.")
        X_arr = np.asarray(X, dtype=np.float32)
        samples = np.asarray(
            [self.model(X_arr, training=True).numpy().ravel() for _ in range(int(n_samples))],
            dtype=np.float64,
        )
        mean_pred = self._inverse_target(np.mean(samples, axis=0))
        std_pred = np.std(samples, axis=0) * self.target_scale_
        return mean_pred, std_pred
