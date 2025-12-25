import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from src.data_loaders import load_mnist_dataset, load_imdb_dataset
from src.utils import save_log_and_plot
from datetime import datetime


#def run_imdb_demo_tensorflow(epochs=5, batch_size=128, dropout_rate=0.0,
#                             depth=1, output_dir="artifacts"):



def run_mnist_demo_tensorflow(dataset="mnist", epochs=5, batch_size=128, dropout_rate=0.0,
                        depth=1, output_dir="artifacts"):
    # Ensure artifact subdirs
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        
    models_dir = os.path.join(output_dir, "models")
    plots_dir = os.path.join(output_dir, "plots")
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    model_path = os.path.join(models_dir, f"mnist_tensorflow_model_{timestamp}.keras")
    plot_path = os.path.join(plots_dir, f"mnist_tensorflow_curves_{timestamp}.png")

    # Load MNIST
    (x_train, y_train), (x_test, y_test) = load_mnist_dataset()
    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    # Build model
    model = models.Sequential()
    model.add(layers.Flatten(input_shape=(28, 28, 1)))
    for _ in range(depth):
        model.add(layers.Dense(128, activation="relu"))
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(10, activation="softmax"))

    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    # Train
    history = model.fit(x_train, y_train,
                        epochs=epochs,
                        batch_size=batch_size,
                        validation_data=(x_test, y_test),
                        verbose=2)
    # Save model
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # Save plot
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Accuracy: MNIST (TensorFlow)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Loss: MNIST (TensorFlow)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot saved to {plot_path}")

    # Final evaluation
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    # Unified artifact pipeline
    save_log_and_plot(
        dataset="mnist",
        framework="tensorflow",
        accuracy=test_acc,
        loss=test_loss,
        epochs=epochs,
        batch_size=batch_size,
        dropout=dropout_rate,
        depth=depth,
        plot_path=plot_path,
        logs_dir=logs_dir
    )

    return model, test_acc


def run_imdb_demo_tensorflow(epochs=3, batch_size=64, dropout_rate=0.0,
                             depth=1, output_dir="artifacts"):
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")

    # Ensure artifact subdirs
    models_dir = os.path.join(output_dir, "models")
    plots_dir = os.path.join(output_dir, "plots")
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    model_path = os.path.join(models_dir, f"imdb_tensorflow_model_{timestamp}.keras")
    plot_path = os.path.join(plots_dir, f"imdb_tensorflow_confusion_{timestamp}.png")

    # Load IMDB dataset
    X_train, X_test, y_train, y_test = load_imdb_dataset()

    vocab_size = 20000
    maxlen = 500

    # Pad sequences for uniform length
    X_train = tf.keras.preprocessing.sequence.pad_sequences(X_train, maxlen=maxlen)
    X_test = tf.keras.preprocessing.sequence.pad_sequences(X_test, maxlen=maxlen)

    # Build model
    model = models.Sequential()
    model.add(layers.Embedding(vocab_size, 128, input_length=maxlen))
    model.add(layers.Flatten())
    for _ in range(depth):
        model.add(layers.Dense(128, activation="relu"))
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(2, activation="softmax"))

    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    # Train
    history = model.fit(X_train, y_train,
                        epochs=epochs,
                        batch_size=batch_size,
                        validation_data=(X_test, y_test),
                        verbose=2)

    # Save model
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # Save plot (accuracy/loss curves)
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Accuracy: IMDB (TensorFlow)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Loss: IMDB (TensorFlow)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot saved to {plot_path}")

    # Final evaluation
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

    # Unified artifact pipeline
    save_log_and_plot(
        dataset="imdb",
        framework="tensorflow",
        accuracy=test_acc,
        loss=test_loss,
        epochs=epochs,
        batch_size=batch_size,
        dropout=dropout_rate,
        depth=depth,
        plot_path=plot_path,
        logs_dir=logs_dir
    )

    return model, test_acc

def run_tensorflow_demo(dataset="mnist", **kwargs):
    if dataset == "mnist":
        return run_mnist_demo_tensorflow(**kwargs)
    elif dataset == "imdb":
        return run_imdb_demo_tensorflow(**kwargs)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run TensorFlow demo")
    parser.add_argument("--dataset", choices=["mnist", "imdb"], default="mnist")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--output_dir", default="artifacts")
    args = parser.parse_args()

    print(f"Running TensorFlow demo for dataset: {args.dataset}")
    run_tensorflow_demo(dataset=args.dataset,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        dropout_rate=args.dropout,
                        depth=args.depth,
                        output_dir=args.output_dir)