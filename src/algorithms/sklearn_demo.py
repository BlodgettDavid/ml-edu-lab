"""
Dataset Classification Notes (for Students)

scikit-learn's LogisticRegression is *natively* a binary classifier, but it
automatically extends to multi-class problems using one of two strategies:

1. One-vs-Rest (OvR) – the default for most solvers
   - Trains one binary classifier per class.
   - Each classifier predicts “this class vs. all others.”
   - Final prediction is the class with the highest score.

2. Multinomial (Softmax Regression) – used when solver='lbfgs', 'newton-cg',
   'sag', or 'saga' and multi_class='auto'
   - Trains a single model with a softmax output layer.
   - Produces a probability distribution over all classes.

Dataset Types in This Project:
- Iris: 3-class classification (NOT binary)
- MNIST: 10-class classification (NOT binary)
- IMDB: 2-class sentiment classification (binary)

scikit-learn handles all three datasets automatically:
- IMDB uses true binary logistic regression.
- Iris and MNIST trigger OvR or multinomial softmax depending on the solver.

This behavior is intentional and pedagogically useful:
students see where logistic regression succeeds (Iris) and where it struggles
(MNIST, IMDB), motivating the transition to neural networks.
"""


import os
import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Dataset loaders
from ..data_loaders.mnist_loader import load_mnist_dataset
from ..data_loaders.imdb_loader import load_imdb_dataset
from ..data_loaders.iris_loader import load_iris_dataset

# Artifact utilities
from ..utils.artifact_utils import (
    save_log_and_plot,      # training
    load_metadata,          # evaluation
    build_confusion_path,   # evaluation
    build_curves_path,       # evaluation
    extract_timestamp_from_filename
)



def run_sklearn_demo(
    dataset,
    test_size=0.2,
    random_state=42,
    output_dir="artifacts"
):
    """
    Unified sklearn demo with user‑controlled test_size and random_state.
    Produces:
      - trained LogisticRegression model
      - confusion matrix plot
      - unified result dictionary
    """

    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    from datetime import datetime

    # -----------------------------------------
    # Load dataset
    # -----------------------------------------
    if dataset == "iris":
        from src.data_loaders.iris_loader import load_iris_dataset
        X, y, _, _ = load_iris_dataset()
    elif dataset == "mnist":
        from src.data_loaders.mnist_loader import load_mnist_dataset
        (X_train, y_train), (X_test, y_test) = load_mnist_dataset()
        # Flatten images for sklearn
        X = X_train.reshape(len(X_train), -1)
        y = y_train
    elif dataset == "imdb":
        from src.data_loaders.imdb_loader import load_imdb_dataset

        # Loader returns: X_train, X_test, y_train, y_test
        X_train, X_test, y_train, y_test = load_imdb_dataset()

        # For sklearn, we only use the training portion
        X = X_train
        y = y_train
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    # -----------------------------------------
    # Train/test split with user parameters
    # -----------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # -----------------------------------------
    # Train model
    # -----------------------------------------
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    # -----------------------------------------
    # Evaluate
    # -----------------------------------------
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # -----------------------------------------
    # Artifact paths
    # -----------------------------------------
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")

    model_path = os.path.join(output_dir, "models", f"{dataset}_sklearn_model_{timestamp}.pkl")
    plot_path = os.path.join(output_dir, "plots", f"{dataset}_sklearn_confusion_{timestamp}.png")

    # Save model
    import joblib
    joblib.dump(model, model_path)

    # Save confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion Matrix ({dataset}, sklearn)")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(plot_path)
    plt.close()

    save_log_and_plot( dataset=dataset, framework="sklearn", accuracy=acc, loss=None, epochs=None, batch_size=None, dropout=None, depth=None, plot_path=plot_path, logs_dir=os.path.join(output_dir, "logs"), )

    # -----------------------------------------
    # Unified return dictionary
    # -----------------------------------------
    return {
    "framework": "sklearn",
    "dataset": dataset,
    "accuracy": float(acc),
    "model_path": model_path,
    "confusion_matrix_path": plot_path,
    "timestamp": timestamp,
    }

def load_sklearn_model(model_path: str, dataset: str) -> dict:
    """
    Load a saved sklearn model, run evaluation on the test set,
    load artifacts, and return a unified result dictionary.
    """

    # -------------------------
    # 1. Load the saved model
    # -------------------------
    model = joblib.load(model_path)

    # -------------------------
    # 2. Load the correct dataset
    # -------------------------
    if dataset == "iris":
        X, y, _, _ = load_iris_dataset()
        # sklearn will do its own split, so we evaluate on full dataset
        X_test, y_test = X, y

    elif dataset == "mnist":
        (X_train, y_train), (X_test, y_test) = load_mnist_dataset()
        # flatten for sklearn
        X_test = X_test.reshape(len(X_test), -1)

    elif dataset == "imdb":
        X_train, X_test, y_train, y_test = load_imdb_dataset()
        # sklearn uses only training portion for fitting, but evaluation uses test set

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    # -------------------------
    # 3. Run inference
    # -------------------------
    y_pred = model.predict(X_test)

    # Probability (if available)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        # take max probability for each sample
        y_proba = np.max(proba, axis=1)
    else:
        y_proba = None

    # -------------------------
    # 4. Compute accuracy
    # -------------------------
    accuracy = accuracy_score(y_test, y_pred)

    # -------------------------
    # 5. Load metadata + artifacts
    # -------------------------
    timestamp = extract_timestamp_from_filename(model_path)

    metadata = load_metadata(dataset, "sklearn", timestamp)
    confusion_path = build_confusion_path(dataset, "sklearn", timestamp)
    curves_path = build_curves_path(dataset, "sklearn", timestamp)  # MNIST only

    # -------------------------
    # 6. Unified return dictionary
    # -------------------------
    return {
        "framework": "sklearn",
        "dataset": dataset,
        "accuracy": accuracy,
        "loss": None,  # sklearn has no loss
        "epochs": metadata.get("epochs"),
        "batch_size": metadata.get("batch_size"),
        "dropout": metadata.get("dropout"),
        "depth": metadata.get("depth"),
        "model_path": model_path,
        "confusion_matrix_path": confusion_path,
        "curves_path": curves_path,
        "timestamp": timestamp,
        "prediction": y_pred[0],      # first sample prediction
        "probability": y_proba[0] if y_proba is not None else None,
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run sklearn demo")
    parser.add_argument("--dataset", choices=["mnist", "iris", "imdb"], default="mnist")
    parser.add_argument("--output_dir", default="artifacts")
    args = parser.parse_args()

    print(f"Running sklearn demo for dataset: {args.dataset}")
    run_sklearn_demo(dataset=args.dataset, output_dir=args.output_dir)