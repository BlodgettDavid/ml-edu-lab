"""
Unified inference utilities for scikit-learn, PyTorch, and TensorFlow models.

This module provides two core capabilities:
1. load_model()  – Load a saved model based on file extension.
2. run_inference() – Run prediction on a single input sample.

These functions are used by both the CLI (main.py) and the Streamlit GUI.
"""

import torch
import tensorflow as tf
import joblib
import numpy as np
from pathlib import Path


def load_model(model_path: str):
    """
    Load a saved model based on its file extension.

    Supported formats:
        - .pt     → PyTorch
        - .keras  → TensorFlow / Keras
        - .pkl    → scikit-learn (joblib)

    Parameters
    ----------
    model_path : str
        Path to the saved model file.

    Returns
    -------
    model : object
        Loaded model instance.
    """
    model_path = Path(model_path)

    if model_path.suffix == ".pt":
        return torch.load(model_path, map_location="cpu")

    elif model_path.suffix == ".keras":
        return tf.keras.models.load_model(model_path)

    elif model_path.suffix == ".pkl":
        return joblib.load(model_path)

    else:
        raise ValueError(f"Unsupported model format: {model_path.suffix}")


def run_inference(model, input_data):
    """
    Run inference for scikit-learn, PyTorch, or TensorFlow models.

    Parameters
    ----------
    model : object
        Loaded model instance.
    input_data : list or array-like
        A single input sample (e.g., Iris features, MNIST pixel vector).

    Returns
    -------
    prediction : int, float, or array
        Model prediction for the input sample.
    """

    # --- scikit-learn ---
    if hasattr(model, "predict"):
        return model.predict([input_data])[0]

    # --- PyTorch ---
    if isinstance(model, torch.nn.Module):
        model.eval()
        with torch.no_grad():
            x = torch.tensor(input_data).float().unsqueeze(0)
            output = model(x)
            return output.argmax().item()

    # --- TensorFlow / Keras ---
    if isinstance(model, tf.keras.Model):
        x = np.array([input_data])
        output = model.predict(x, verbose=0)
        return np.argmax(output, axis=1)[0]

    raise ValueError("Unsupported model type for inference")