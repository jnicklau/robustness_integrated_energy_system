import mlflow
import mlflow.keras
from mlflow.models.signature import ModelSignature
from mlflow.types import TensorSpec
from mlflow.models import infer_signature

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import Callback

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import numpy as np

# ===== MLflow setup =====
mlflow.set_tracking_uri("http://127.0.0.1:8080")
mlflow.set_experiment("wine_nn_gridsearch")

# ===== Dataset =====

# Load Wine dataset
X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===== Hyperparameter grid =====
hidden_units_grid = [16, 32]
learning_rate_grid = [0.01, 0.001]
epochs = 30
batch_size = 16

# ===== MLflow callback for logging metrics per epoch =====
class MLflowLoggingCallback(Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            for key, value in logs.items():
                mlflow.log_metric(key, value, step=epoch)

# ===== Grid search =====
for hidden_units in hidden_units_grid:
    for lr in learning_rate_grid:
        with mlflow.start_run(run_name=f"NN_h{hidden_units}_lr{lr}"):

            # --- Build model ---
            model = tf.keras.Sequential([
                layers.Input(shape=(X_train.shape[1],)),
                layers.Dense(hidden_units, activation="relu"),
                layers.Dense(8, activation="relu"),
                layers.Dense(len(set(y)), activation="softmax")
            ])
            optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
            model.compile(
                optimizer=optimizer,
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )

            # --- Train with MLflow callback ---
            model.fit(
                X_train,
                y_train,
                validation_split=0.2,
                epochs=epochs,
                batch_size=batch_size,
                verbose=0,
                callbacks=[MLflowLoggingCallback()]
            )

            # --- Input example for signature ---
            input_example = X_train[:5]  # small batch
            preds_example = model.predict(input_example)

            # --- Infer the model signature
            signature = infer_signature(X_train, model.predict(X_train))

            # --- Evaluate on test set ---
            loss, acc = model.evaluate(X_test, y_test, verbose=0)

            # --- Log hyperparameters and metrics ---
            mlflow.log_param("hidden_units", hidden_units)
            mlflow.log_param("learning_rate", lr)
            mlflow.log_param("epochs", epochs)
            mlflow.log_param("batch_size", batch_size)
            mlflow.log_metric("test_accuracy", acc)

            # --- Log model with signature and input example ---
            mlflow.keras.log_model(
                model,
                "model",
                signature=signature,
                # input_example=input_example
            )

            print(f"Logged model NN_h{hidden_units}_lr{lr} with test accuracy {acc:.4f}")
