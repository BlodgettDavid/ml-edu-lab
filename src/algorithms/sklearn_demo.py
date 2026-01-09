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
from datetime import datetime
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

# Correct relative imports
from ..data_loaders.mnist_loader import load_mnist_dataset
from ..data_loaders.imdb_loader import load_imdb_dataset
from ..data_loaders.iris_loader import load_iris_dataset

from ..utils.artifact_utils import save_log_and_plot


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

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run sklearn demo")
    parser.add_argument("--dataset", choices=["mnist", "iris", "imdb"], default="mnist")
    parser.add_argument("--output_dir", default="artifacts")
    args = parser.parse_args()

    print(f"Running sklearn demo for dataset: {args.dataset}")
    run_sklearn_demo(dataset=args.dataset, output_dir=args.output_dir)