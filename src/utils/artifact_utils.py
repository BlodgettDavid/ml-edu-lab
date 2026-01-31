import os
import json
from .io_utils import save_log
from datetime import datetime

# if these aren't already imported in artifact_utils.py, make sure they are:
# from .whatever import save_log            # wherever save_log is defined
# from .artifact_utils import extract_timestamp_from_filename  # if same file, no import needed


def save_log_and_plot(
    dataset,
    framework,
    accuracy,
    loss=None,
    epochs=None,
    batch_size=None,
    dropout=None,
    depth=None,
    plot_path=None,
    confusion_matrix_path=None,
    curves_path=None,
    logs_dir="logs",          # caller (sklearn / TF / PyTorch) can override
    log_file="results.log",   # central text log
):
    """
    Unified artifact pipeline for all ML demos.

    Responsibilities:
    - Write a standardized text log line to `log_file`
    - Write a JSON metadata file (read later by load_metadata)
    """

    # -------------------------
    # 1. Build log message (text line)
    # -------------------------
    message_parts = [
        f"dataset={dataset}",
        f"framework={framework}",
        f"acc={accuracy:.4f}",
    ]
    if loss is not None:
        message_parts.append(f"loss={loss:.4f}")
    if epochs is not None:
        message_parts.append(f"epochs={epochs}")
    if batch_size is not None:
        message_parts.append(f"batch_size={batch_size}")
    if dropout is not None:
        message_parts.append(f"dropout={dropout}")
    if depth is not None:
        message_parts.append(f"depth={depth}")

    message = " | ".join(message_parts)

    # Ensure logs_dir exists
    os.makedirs(logs_dir, exist_ok=True)

    # Write log entry into chosen logs_dir
    save_log(message, log_dir=logs_dir, log_file=log_file)

    # -------------------------
    # 2. Derive timestamp
    # -------------------------
    # Prefer to extract from any artifact path that encodes it consistently.
    timestamp = None
    for path in (confusion_matrix_path, curves_path, plot_path):
        if path:
            try:
                timestamp = extract_timestamp_from_filename(path)
                break
            except Exception:
                # If extraction fails, we just fall back to "now"
                pass

    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")

    # -------------------------
    # 3. Build metadata dictionary
    # -------------------------
    metadata = {
        "dataset": dataset,
        "framework": framework,
        "accuracy": float(accuracy),
        "loss": float(loss) if loss is not None else None,
        "epochs": epochs,
        "batch_size": batch_size,
        "dropout": dropout,
        "depth": depth,
        "timestamp": timestamp,
        # Artifact paths (if present)
        "confusion_matrix_path": confusion_matrix_path,
        "curves_path": curves_path,
        "plot_path": plot_path,
    }

    # -------------------------
    # 4. Save metadata JSON
    # -------------------------
    # Filename pattern must match what load_metadata expects.
    # Example: mnist_tensorflow_2025-01-11_013000_123456.json
    json_filename = f"{dataset}_{framework}_{timestamp}.json"
    json_path = os.path.join(logs_dir, json_filename)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    # -------------------------
    # 5. Confirm plot saved (if caller already wrote it)
    # -------------------------
    if plot_path is not None:
        print(f"Plot saved to {plot_path}")
    if confusion_matrix_path is not None:
        print(f"Confusion matrix saved to {confusion_matrix_path}")
    if curves_path is not None:
        print(f"Curves plot saved to {curves_path}")

    return message


def prepare_artifact_dirs(output_dir="artifacts"):
    models_dir = os.path.join(output_dir, "models")
    plots_dir = os.path.join(output_dir, "plots")
    logs_dir = os.path.join(output_dir, "logs")

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    return models_dir, plots_dir, logs_dir

def extract_timestamp_from_filename(path: str) -> str:
    base = os.path.basename(path)
    parts = base.split("_")
    # timestamp is last THREE parts: YYYY-MM-DD, HHMMSS, RANDOM
    return f"{parts[-3]}_{parts[-2]}_{parts[-1].split('.')[0]}"

def build_confusion_path(dataset: str, framework: str, timestamp: str) -> str:
    return f"artifacts/plots/{dataset}_{framework}_confusion_{timestamp}.png"

def build_curves_path(dataset: str, framework: str, timestamp: str) -> str:
    path = f"artifacts/plots/{dataset}_{framework}_curves_{timestamp}.png"
    return path if os.path.exists(path) else None



def load_metadata(dataset: str, framework: str, timestamp: str) -> dict:
    path = f"artifacts/logs/{dataset}_{framework}_{timestamp}.json"
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)
    
def list_models(models_dir="artifacts/models"):
    if not os.path.exists(models_dir):
        return []

    valid_exts = (".pt", ".pkl", ".h5", ".keras")

    files = []
    for f in os.listdir(models_dir):
        # Only include true model files
        if "_model_" in f and f.endswith(valid_exts):
            files.append(os.path.join(models_dir, f))

    return sorted(files)