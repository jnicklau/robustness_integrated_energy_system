import mlflow
import mlflow.sklearn
import mlflow.keras
from mlflow.models import infer_signature

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow.keras import layers

# Point MLflow to your tracking server
mlflow.set_tracking_uri("http://127.0.0.1:8080")
mlflow.set_experiment("wine_classification")

# Load Wine dataset
X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 1) Random Forest
# -------------------------------
with mlflow.start_run(run_name="RandomForest"):
    clf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Infer the model signature
    # eg. input and output schema
    signature = infer_signature(X_train, clf.predict(X_train))

    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 5)
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(clf, "model", signature=signature,
                             input_example=X_train[:5])

# -------------------------------
# 2) Small Neural Net (MLP)
# -------------------------------
with mlflow.start_run(run_name="NeuralNet-MLP"):
    model = tf.keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(len(set(y)), activation="softmax")
    ])

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        X_train, y_train,
        epochs=50, batch_size=16,
        verbose=0, validation_split=0.2
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)

    # Infer the model signature
    signature = infer_signature(X_train, model.predict(X_train))

    mlflow.log_param("epochs", 50)
    mlflow.log_param("batch_size", 16)
    mlflow.log_metric("test_accuracy", acc)
    mlflow.keras.log_model(model, "model", signature=signature, 
                           input_example=X_train[:5])

# -------------------------------
# 3) Support Vector Machine (SVM)
# -------------------------------
with mlflow.start_run(run_name="SVM"):
    svm = SVC(kernel="rbf", C=1, gamma="scale", probability=True, random_state=42)
    svm.fit(X_train, y_train)
    y_pred = svm.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # infer the model signature
    signature = infer_signature(X_train, svm.predict(X_train))

    mlflow.log_param("kernel", "rbf")
    mlflow.log_param("C", 1)
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(svm, "model", signature=signature,
                             input_example=X_train[:5])

