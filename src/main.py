import os
import sys
import argparse


# CLI inference helpers (single‑sample inference)
from src.utils.inference_utils import load_model, run_inference as run_sample_inference

# Training / evaluation demos + model loaders
from src.algorithms.sklearn_demo import run_sklearn_demo, load_sklearn_model
from src.algorithms.tensorflow_demo import run_tensorflow_demo, load_tensorflow_model
from src.algorithms.pytorch_demo import run_pytorch_demo, load_pytorch_model

# Dataset loaders for inference
from src.data_loaders.iris_loader import load_iris_dataset
from src.data_loaders.mnist_loader import load_mnist_dataset
from src.data_loaders.imdb_loader import load_imdb_dataset



from src.utils.artifact_utils import (
    prepare_artifact_dirs,
    load_metadata,
    extract_timestamp_from_filename,
)


def run_demo(
    framework,
    dataset,
    epochs=0,
    batch_size=0,
    depth=0,
    dropout=0.0,
    output_dir="artifacts",
    test_size=None,
    random_state=None
):
    """
    Unified dispatcher for GUI and programmatic demo execution.
    """

    # Ensure artifact directories exist
    prepare_artifact_dirs(output_dir)

    # --- sklearn ---
    if framework == "sklearn":
        return run_sklearn_demo(
            dataset=dataset,
            test_size=test_size,
            random_state=random_state,
            output_dir=output_dir
        )

    # --- TensorFlow ---
    elif framework == "tensorflow":
        return run_tensorflow_demo(
            dataset=dataset,
            epochs=epochs,
            batch_size=batch_size,
            depth=depth,
            dropout=dropout,
            output_dir=output_dir
        )

    # --- PyTorch ---
    elif framework == "pytorch":
        return run_pytorch_demo(
            dataset=dataset,
            epochs=epochs,
            batch_size=batch_size,
            depth=depth,
            dropout=dropout,
            output_dir=output_dir
        )

    else:
        raise ValueError(f"Unsupported framework: {framework}")


def print_demo_summary(result):
    print("\n=== Demo Summary ===")
    print(f"Framework: {result['framework']}")
    print(f"Dataset:   {result['dataset']}")
    print(f"Accuracy:  {result['accuracy']:.4f}")
    print(f"Model:     {result['model_path']}")
    print(f"Plot:      {result['plot_path']}")
    print(f"Timestamp: {result['timestamp']}")
    print("====================\n")


def cli_inference(args):
    """Run inference from the command line."""
    model = load_model(args.model)
    input_values = [float(x) for x in args.input.split(",")]
    prediction = run_sample_inference(model, input_values)
    print(f"Prediction: {prediction}")

def evaluate_model(model_path: str):
    """
    Unified dispatcher for loading and evaluating saved models.
    Detects framework + dataset from filename and routes to correct loader.
    Returns a unified result dictionary for the GUI.
    """

    filename = os.path.basename(model_path).lower()

    # --- Detect framework ---
    if "sklearn" in filename:
        framework = "sklearn"
    elif "tensorflow" in filename:
        framework = "tensorflow"
    elif "pytorch" in filename:
        framework = "pytorch"
    else:
        raise ValueError(f"Cannot detect framework from filename: {filename}")

    # --- Detect dataset ---
    if "iris" in filename:
        dataset = "iris"
    elif "mnist" in filename:
        dataset = "mnist"
    elif "imdb" in filename:
        dataset = "imdb"
    else:
        raise ValueError(f"Cannot detect dataset from filename: {filename}")

    # --- Route to correct loader ---
    if framework == "sklearn":
        return load_sklearn_model(model_path, dataset)

    if framework == "tensorflow":
        return load_tensorflow_model(model_path, dataset)

    if framework == "pytorch":
        return load_pytorch_model(model_path, dataset)

    raise ValueError(f"Unsupported framework: {framework}")


def run_inference(model_path: str) -> dict:
    """
    Batch inference for the GUI.
    Loads the model directly (not via evaluation loaders),
    loads the correct test set, runs predictions, and returns
    a unified inference dictionary.
    """

    import numpy as np
    from datetime import datetime
    import joblib
    import torch
    import tensorflow as tf

    filename = os.path.basename(model_path).lower()

    # --- Detect framework ---
    if "sklearn" in filename:
        framework = "sklearn"
    elif "tensorflow" in filename:
        framework = "tensorflow"
    elif "pytorch" in filename:
        framework = "pytorch"
    else:
        raise ValueError(f"Cannot detect framework from filename: {filename}")

    # --- Detect dataset ---
    if "iris" in filename:
        dataset = "iris"
    elif "mnist" in filename:
        dataset = "mnist"
    elif "imdb" in filename:
        dataset = "imdb"
    else:
        raise ValueError(f"Cannot detect dataset from filename: {filename}")

    # ============================================================
    #  SKLEARN
    # ============================================================
    if framework == "sklearn":
        model = joblib.load(model_path)

        if dataset == "iris":
            X, y, _, _ = load_iris_dataset()
            X_test, y_test = X, y

        elif dataset == "mnist":
            (_, _), (X_test, y_test) = load_mnist_dataset()
            X_test = X_test.reshape(len(X_test), -1)

        elif dataset == "imdb":
            _, X_test, _, y_test = load_imdb_dataset()

        preds = model.predict(X_test)

    # ============================================================
    #  TENSORFLOW
    # ============================================================
    elif framework == "tensorflow":
        model = tf.keras.models.load_model(model_path)

        if dataset == "mnist":
            (_, _), (X_test, y_test) = load_mnist_dataset()
            X_test = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

        elif dataset == "iris":
            X, y, _, _ = load_iris_dataset()
            from sklearn.model_selection import train_test_split
            _, X_test, _, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

        elif dataset == "imdb":
            _, X_test, _, y_test = load_imdb_dataset()
            X_test = tf.keras.preprocessing.sequence.pad_sequences(X_test, maxlen=500)

        probs = model.predict(X_test, verbose=0)
        preds = np.argmax(probs, axis=1)

    # ============================================================
    #  PYTORCH
    # ============================================================
    elif framework == "pytorch":
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # --- Rebuild model architecture from metadata ---
        # We reuse the evaluation loader ONLY to reconstruct the model,
        # not for test data or predictions.
        loaded_eval = load_pytorch_model(model_path, dataset)
        # But we ignore its predictions and metadata.

        model = loaded_eval  # load_pytorch_model returns a dict? No — it returns dict, not model.

        # Actually load_pytorch_model returns a dict, not the model.
        # So we reconstruct manually:

        # Reconstruct model based on dataset
        if dataset == "mnist":
            class SimpleCNN(torch.nn.Module):
                def __init__(self, depth=1, dropout=0.0):
                    super().__init__()
                    layers = []
                    in_channels = 1
                    out_channels = 16

                    for _ in range(depth):
                        layers.append(torch.nn.Conv2d(in_channels, out_channels, 3, padding=1))
                        layers.append(torch.nn.ReLU())
                        if dropout > 0:
                            layers.append(torch.nn.Dropout2d(dropout))
                        in_channels = out_channels

                    self.conv_stack = torch.nn.Sequential(*layers)
                    self.fc = torch.nn.Linear(out_channels * 28 * 28, 10)

                def forward(self, x):
                    x = self.conv_stack(x)
                    x = x.view(x.size(0), -1)
                    return self.fc(x)

            # Load metadata
            meta = load_metadata("mnist", "pytorch", extract_timestamp_from_filename(model_path))
            depth = meta["depth"]
            dropout = meta["dropout"]

            model = SimpleCNN(depth=depth, dropout=dropout)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            model.eval()

            (_, _), (X_test, y_test) = load_mnist_dataset()
            X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
            y_test = torch.tensor(y_test, dtype=torch.long)

            with torch.no_grad():
                logits = model(X_test.to(device))
                preds = logits.argmax(dim=1).cpu().numpy()

        elif dataset == "iris":
            # Load scaler
            scaler_path = model_path.replace("_model_", "_scaler_").replace(".pt", ".pkl")
            scaler = joblib.load(scaler_path)

            X, y, _, _ = load_iris_dataset()
            X = scaler.transform(X)

            from sklearn.model_selection import train_test_split
            _, X_test, _, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            X_test = torch.tensor(X_test, dtype=torch.float32)
            y_test = torch.tensor(y_test, dtype=torch.long)

            # Rebuild model
            meta = load_metadata("iris", "pytorch", extract_timestamp_from_filename(model_path))
            depth = meta["depth"]
            dropout = meta["dropout"]

            layers = []
            input_dim = 4
            hidden_dim = 32
            for i in range(depth):
                layers.append(torch.nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
                layers.append(torch.nn.ReLU())
                if dropout > 0:
                    layers.append(torch.nn.Dropout(dropout))
            layers.append(torch.nn.Linear(hidden_dim, 3))
            model = torch.nn.Sequential(*layers)

            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            model.eval()

            with torch.no_grad():
                logits = model(X_test.to(device))
                preds = logits.argmax(dim=1).cpu().numpy()

        elif dataset == "imdb":
            # -------------------------
            # Load metadata
            # -------------------------
            meta = load_metadata("imdb", "pytorch", extract_timestamp_from_filename(model_path))
            depth = meta["depth"]
            dropout = meta["dropout"]

            # -------------------------
            # Rebuild the IMDB CNN
            # -------------------------
            class ImdbCNN(torch.nn.Module):
                def __init__(
                    self,
                    vocab_size=20000,
                    embed_dim=128,
                    num_filters=128,
                    kernel_size=5,
                    hidden_dim=128,
                    num_classes=2,
                    depth=2,
                    dropout=0.3,
                ):
                    super().__init__()

                    self.embedding = torch.nn.Embedding(vocab_size, embed_dim)

                    conv_layers = []
                    in_channels = embed_dim

                    for _ in range(depth):
                        conv_layers.append(
                            torch.nn.Conv1d(
                                in_channels=in_channels,
                                out_channels=num_filters,
                                kernel_size=kernel_size,
                                padding="same",
                            )
                        )
                        conv_layers.append(torch.nn.ReLU())
                        in_channels = num_filters

                    self.conv_stack = torch.nn.Sequential(*conv_layers)
                    self.pool = torch.nn.AdaptiveMaxPool1d(1)

                    self.classifier = torch.nn.Sequential(
                        torch.nn.Dropout(dropout) if dropout > 0 else torch.nn.Identity(),
                        torch.nn.Linear(num_filters, hidden_dim),
                        torch.nn.ReLU(),
                        torch.nn.Dropout(dropout) if dropout > 0 else torch.nn.Identity(),
                        torch.nn.Linear(hidden_dim, num_classes),
                    )

                def forward(self, x):
                    x = self.embedding(x)          # (batch, seq_len, embed_dim)
                    x = x.transpose(1, 2)          # (batch, embed_dim, seq_len)
                    x = self.conv_stack(x)         # (batch, num_filters, seq_len)
                    x = self.pool(x).squeeze(-1)   # (batch, num_filters)
                    return self.classifier(x)

            # Instantiate model with metadata
            model = ImdbCNN(
                vocab_size=20000,
                embed_dim=128,
                num_filters=128,
                kernel_size=5,
                hidden_dim=128,
                num_classes=2,
                depth=depth,
                dropout=dropout,
            )

            # -------------------------
            # Load weights
            # -------------------------
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            model.eval()

            # -------------------------
            # Load IMDB test set
            # -------------------------
            _, X_test, _, y_test = load_imdb_dataset()
            X_test = torch.tensor(X_test, dtype=torch.long)
            y_test = torch.tensor(y_test, dtype=torch.long)

            # -------------------------
            # Run inference
            # -------------------------
            with torch.no_grad():
                logits = model(X_test.to(device))
                preds = logits.argmax(dim=1).cpu().numpy()

            y_test = y_test.cpu().numpy()


    # ============================================================
    #  Compute accuracy
    # ============================================================
    # Ensure y_test is numpy
    if isinstance(y_test, torch.Tensor):
        y_test = y_test.cpu().numpy()

    accuracy = float(np.mean(preds == y_test))

    return {
        "framework": framework,
        "dataset": dataset,
        "accuracy": accuracy,
        "num_samples": int(len(y_test)),
        "num_correct": int(np.sum(preds == y_test)),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def main():
    # Ensure artifact directories exist
    prepare_artifact_dirs("artifacts")

    parser = argparse.ArgumentParser(description="ML Education Lab CLI")

    # Inference arguments
    parser.add_argument("--inference", action="store_true",
                        help="Run inference using a saved model")
    parser.add_argument("--model", type=str,
                        help="Path to the saved model file")
    parser.add_argument("--input", type=str,
                        help="Comma-separated input values for inference")

    # Framework + dataset (shared by demos AND training)
    parser.add_argument(
        "--framework",
        choices=["sklearn", "tensorflow", "pytorch"],
        default="sklearn",
        help="Framework to use"
    )
    parser.add_argument(
        "--dataset",
        choices=["iris", "mnist", "imdb"],
        default="iris",
        help="Dataset to use"
    )

    # Other modes
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate args and directories but do not run the demo")
    parser.add_argument("--gui", action="store_true",
                        help="Launch the Streamlit GUI")
    parser.add_argument("--train", action="store_true",
                        help="Train a model using the specified framework and dataset")

    
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=0,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=0,
                        help="Batch size for training")
    parser.add_argument("--depth", type=int, default=0,
                        help="Model depth (number of layers)")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="Dropout rate for training")

    args = parser.parse_args()

    # ---------------------------------------------------------
    # PRIORITY 1: GUI MODE
    # ---------------------------------------------------------
    if args.gui:
        import streamlit.web.cli as stcli
        sys.argv = ["streamlit", "run", "src/visualize/app.py"]
        return stcli.main()

    
    #PRIORITY 2: INFERENCE MODE
    # Inference mode works for now but assumes load_model() is fully framework‑agnostic.
    elif args.inference:
        if not args.model or not args.input:
            print("Error: --model and --input are required for inference.")
            return 1
        cli_inference(args)
        return 0

    # ---------------------------------------------------------
    # PRIORITY 3: TRAINING MODE
    # ---------------------------------------------------------
    # TODO: Replace demo calls with real training functions in Step 6
    elif args.train:
        if args.framework == "sklearn":
            run_sklearn_demo(args.dataset)

        elif args.framework == "pytorch":
            run_pytorch_demo(args.dataset)

        elif args.framework == "tensorflow":
            run_tensorflow_demo(args.dataset)

        return 0

    # ---------------------------------------------------------
    # PRIORITY 4: DEMO MODE (FALLBACK)
    # ---------------------------------------------------------
    else:
        print(f"Running {args.framework} demo on {args.dataset} dataset...")

        if args.dry_run:
            print("Dry run: directories ensured and arguments validated.")
            print(f"  Directories: logs/, models/, plots/")
            print(f"  Framework: {args.framework}")
            print(f"  Dataset: {args.dataset}")
            return 0

        try:
            if args.framework == "sklearn":
                result = run_sklearn_demo(dataset=args.dataset)
            elif args.framework == "tensorflow":
                result = run_tensorflow_demo(dataset=args.dataset)
            elif args.framework == "pytorch":
                result = run_pytorch_demo(dataset=args.dataset)
            else:
                raise ValueError(f"Unsupported framework: {args.framework}")

            print_demo_summary(result)

        except Exception as exc:
            print(f"Error running demo: {exc}", file=sys.stderr)
            return 2

        print("Demo complete. Check logs/ and models/ for outputs.")
        return 0

if __name__ == "__main__":
    sys.exit(main())