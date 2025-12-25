import os
from src.utils import save_log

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
    logs_dir="logs",          # NEW: allow caller to override log directory
    log_file="results.log"    # optional: allow custom log file name
):  
    """
    Unified artifact pipeline for all ML demos.
    Saves plot (if provided) and writes a standardized log entry.
    """

    # Build log message
    message_parts = [
        f"dataset={dataset}",
        f"framework={framework}",
        f"acc={accuracy:.4f}"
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

    # Write log entry into chosen logs_dir
    save_log(message, log_dir=logs_dir, log_file=log_file)

    # Confirm plot saved
    if plot_path is not None:
        print(f"Plot saved to {plot_path}")

    return message