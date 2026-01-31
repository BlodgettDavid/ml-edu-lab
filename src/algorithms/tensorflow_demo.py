import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# Dataset loaders
from ..data_loaders.mnist_loader import load_mnist_dataset
from ..data_loaders.imdb_loader import load_imdb_dataset
from ..data_loaders.iris_loader import load_iris_dataset

# Artifact utilities
from ..utils.artifact_utils import (
    extract_timestamp_from_filename,
    build_confusion_path,
    build_curves_path,
    load_metadata,
    prepare_artifact_dirs,
    save_log_and_plot
)

# Metrics (used only during training)
from sklearn.metrics import ConfusionMatrixDisplay



def run_mnist_demo_tensorflow(
    dataset="mnist",
    epochs=5,
    batch_size=128,
    dropout=0.0,
    depth=1,
    output_dir="artifacts",
):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    models_dir, plots_dir, logs_dir = prepare_artifact_dirs(output_dir)

    model_path = os.path.join(models_dir, f"mnist_tensorflow_model_{timestamp}.keras")
    curves_path = os.path.join(plots_dir, f"mnist_tensorflow_curves_{timestamp}.png")
    cm_path = os.path.join(plots_dir, f"mnist_tensorflow_confusion_{timestamp}.png")

    # Load MNIST
    (x_train, y_train), (x_test, y_test) = load_mnist_dataset()
    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    # Build model (simple MLP on flattened pixels)
    model = models.Sequential()
    model.add(layers.Flatten(input_shape=(28, 28, 1)))
    for _ in range(depth):
        model.add(layers.Dense(128, activation="relu"))
        if dropout > 0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(10, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_test, y_test),
        verbose=2,
    )

    # Save model
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # Accuracy/loss curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Accuracy: MNIST (TensorFlow)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Loss: MNIST (TensorFlow)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(curves_path)
    plt.close()
    print(f"Curves plot saved to {curves_path}")

    # Final evaluation
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    # Confusion matrix
    y_pred_probs = model.predict(x_test, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title(f"Confusion Matrix: MNIST (TensorFlow, depth={depth}, dropout={dropout})")
    plt.savefig(cm_path)
    plt.close()
    print(f"Confusion matrix saved to {cm_path}")


    save_log_and_plot(
    framework="tensorflow",
    dataset="mnist",
    accuracy=float(test_acc),
    epochs=epochs,
    batch_size=batch_size,
    dropout=dropout,
    depth=depth,
    confusion_matrix_path=cm_path,
    curves_path=curves_path,
    logs_dir=logs_dir,
    )

    return {
        "framework": "tensorflow",
        "dataset": dataset,
        "accuracy": float(test_acc),
        "loss": float(test_loss),
        "epochs": epochs,
        "batch_size": batch_size,
        "dropout": dropout,
        "depth": depth,
        "model_path": model_path,
        "curves_path": curves_path,
        "confusion_matrix_path": cm_path,
        "timestamp": timestamp,
    }


def _build_imdb_cnn(
    vocab_size=20000,
    embed_dim=128,
    num_filters=128,
    kernel_size=5,
    hidden_dim=128,
    num_classes=2,
    depth=2,
    dropout=0.3,
    maxlen=500,
):
    """
    CNN-based text classifier for IMDB.

    Mirrors the PyTorch ImdbCNN:
    - Embedding
    - Conv1D stack (depth layers)
    - GlobalMaxPooling1D
    - Dense -> Dropout -> Dense
    """
    inputs = layers.Input(shape=(maxlen,), dtype="int32")
    x = layers.Embedding(vocab_size, embed_dim, input_length=maxlen)(inputs)

    for _ in range(depth):
        x = layers.Conv1D(
            filters=num_filters,
            kernel_size=kernel_size,
            padding="same",
            activation="relu",
        )(x)

    x = layers.GlobalMaxPooling1D()(x)

    if dropout > 0:
        x = layers.Dropout(dropout)(x)

    x = layers.Dense(hidden_dim, activation="relu")(x)

    if dropout > 0:
        x = layers.Dropout(dropout)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_imdb_demo_tensorflow(
    epochs=3,
    batch_size=64,
    dropout=0.0,
    depth=1,
    output_dir="artifacts",
):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    models_dir, plots_dir, logs_dir = prepare_artifact_dirs(output_dir)

    model_path = os.path.join(models_dir, f"imdb_tensorflow_model_{timestamp}.keras")
    plot_path = os.path.join(plots_dir, f"imdb_tensorflow_confusion_{timestamp}.png")

    # Load IMDB (already split)
    X_train, X_test, y_train, y_test = load_imdb_dataset()

    vocab_size = 20000
    maxlen = 500

    # Pad sequences
    X_train = tf.keras.preprocessing.sequence.pad_sequences(X_train, maxlen=maxlen)
    X_test = tf.keras.preprocessing.sequence.pad_sequences(X_test, maxlen=maxlen)

    # Build CNN model
    model = _build_imdb_cnn(
        vocab_size=vocab_size,
        embed_dim=128,
        num_filters=128,
        kernel_size=5,
        hidden_dim=128,
        num_classes=2,
        depth=depth,
        dropout=dropout,
        maxlen=maxlen,
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        verbose=2,
    )

    # Save model
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # Final evaluation
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

    # Confusion matrix
    y_pred_probs = model.predict(X_test, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title(f"Confusion Matrix: IMDB (TensorFlow CNN, depth={depth}, dropout={dropout})")
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot saved to {plot_path}")
    

    save_log_and_plot(
    framework="tensorflow",
    dataset="imdb",
    accuracy=test_acc,
    loss=test_loss,
    epochs=epochs,
    batch_size=batch_size,
    dropout=dropout,
    depth=depth,
    plot_path=plot_path,
    logs_dir=logs_dir,
    )

    return {
    "framework": "tensorflow",
    "dataset": "imdb",
    "accuracy": float(test_acc),
    "loss": float(test_loss),
    "epochs": epochs,
    "batch_size": batch_size,
    "dropout": dropout,
    "depth": depth,
    "model_path": model_path,
    "confusion_matrix_path": plot_path,
    "timestamp": timestamp,
    }


def run_iris_demo_tensorflow(
    epochs=50,
    batch_size=16,
    depth=1,
    dropout=0.0,
    output_dir="artifacts",
):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    models_dir, plots_dir, logs_dir = prepare_artifact_dirs(output_dir)

    model_path = os.path.join(models_dir, f"iris_tensorflow_model_{timestamp}.keras")
    plot_path = os.path.join(plots_dir, f"iris_tensorflow_confusion_{timestamp}.png")

    # Load dataset
    X, y, _, _ = load_iris_dataset()

    # Train/test split
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build model (functional API)
    inputs = tf.keras.Input(shape=(4,))
    x = inputs

    for _ in range(depth):
        x = tf.keras.layers.Dense(16, activation="relu")(x)
        if dropout > 0:
            x = tf.keras.layers.Dropout(dropout)(x)

    outputs = tf.keras.layers.Dense(3, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Train model
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=0,
    )

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)

    # Save model
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # Confusion matrix
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title(f"Confusion Matrix: Iris (TensorFlow, depth={depth}, dropout={dropout})")
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot saved to {plot_path}")

    save_log_and_plot(
    framework="tensorflow",
    dataset="iris",
    accuracy=acc,
    loss=loss,
    epochs=epochs,
    batch_size=batch_size,
    dropout=dropout,
    depth=depth,
    plot_path=plot_path,
    logs_dir=logs_dir,
    )

    return {
    "framework": "tensorflow",
    "dataset": "iris",
    "accuracy": float(acc),
    "loss": float(loss),
    "epochs": epochs,
    "batch_size": batch_size,
    "dropout": dropout,
    "depth": depth,
    "model_path": model_path,
    "confusion_matrix_path": plot_path,
    "timestamp": timestamp,
    }


def run_tensorflow_demo(dataset="mnist", **kwargs):
    if dataset == "iris":
        kwargs.setdefault("epochs", 50)
        kwargs.setdefault("batch_size", 16)
        kwargs.setdefault("depth", 1)
        kwargs.setdefault("dropout", 0.0)
        return run_iris_demo_tensorflow(**kwargs)

    if dataset == "imdb":
        kwargs.setdefault("epochs", 3)
        kwargs.setdefault("batch_size", 64)
        kwargs.setdefault("depth", 1)
        kwargs.setdefault("dropout", 0.0)
        return run_imdb_demo_tensorflow(**kwargs)

    if dataset == "mnist":
        kwargs.setdefault("epochs", 5)
        kwargs.setdefault("batch_size", 128)
        kwargs.setdefault("depth", 1)
        kwargs.setdefault("dropout", 0.0)
        return run_mnist_demo_tensorflow(**kwargs)

    raise ValueError(f"Unsupported dataset: {dataset}")



def load_tensorflow_model(model_path: str, dataset: str) -> dict:
    """
    Unified TensorFlow evaluation loader.
    Loads a saved .keras model, runs inference, computes accuracy,
    loads metadata, and returns a unified result dictionary.
    """

    # -------------------------
    # Load model
    # -------------------------
    model = tf.keras.models.load_model(model_path)

    # -------------------------
    # Load dataset
    # -------------------------
    if dataset == "mnist":
        (_, _), (x_test, y_test) = load_mnist_dataset()
    elif dataset == "iris":
        X, y, _, _ = load_iris_dataset()
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        x_test, y_test = X_test, y_test
    elif dataset == "imdb":
        _, x_test, _, y_test = load_imdb_dataset()
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    # -------------------------
    # Run inference
    # -------------------------
    probs = model.predict(x_test)
    preds = np.argmax(probs, axis=1)

    accuracy = np.mean(preds == y_test)

    # -------------------------
    # Extract timestamp
    # -------------------------
    timestamp = extract_timestamp_from_filename(model_path)

    # -------------------------
    # Build artifact paths
    # -------------------------
    confusion_path = build_confusion_path(dataset, "tensorflow", timestamp)
    curves_path = build_curves_path(dataset, "tensorflow", timestamp)

    # -------------------------
    # Load metadata JSON
    # -------------------------
    metadata = load_metadata(dataset, "tensorflow", timestamp)

    # -------------------------
    # Build unified return dictionary
    # -------------------------
    return {
        "framework": "tensorflow",
        "dataset": dataset,
        "accuracy": float(accuracy),
        "prediction": int(preds[0]),
        "probability": float(np.max(probs[0])),
        "timestamp": timestamp,
        "confusion_matrix_path": confusion_path,
        "curves_path": curves_path,
        "epochs": metadata.get("epochs"),
        "batch_size": metadata.get("batch_size"),
        "depth": metadata.get("depth"),
        "dropout": metadata.get("dropout"),
    }

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run TensorFlow demo")
    parser.add_argument("--dataset", choices=["mnist", "imdb", "iris"], default="mnist")

    # No defaults here — let dispatcher apply dataset-specific defaults
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--depth", type=int)

    parser.add_argument("--output_dir", default="artifacts")
    args = parser.parse_args()

    # Build kwargs only for values the user explicitly provided
    kwargs = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "dropout": args.dropout,
        "depth": args.depth,
        "output_dir": args.output_dir,
    }

    # Remove None so dispatcher defaults can apply
    kwargs = {k: v for k, v in kwargs.items() if v is not None}

    print(f"Running TensorFlow demo for dataset: {args.dataset}")
    run_tensorflow_demo(dataset=args.dataset, **kwargs)