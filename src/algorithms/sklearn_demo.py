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


def run_sklearn_demo(dataset="mnist", output_dir="artifacts"):
    if dataset == "mnist":
        return run_mnist_demo_sklearn(output_dir)
    elif dataset == "iris":
        return run_iris_demo_sklearn(output_dir)
    elif dataset == "imdb":
        return run_imdb_demo_sklearn(output_dir)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

def run_iris_demo_sklearn(output_dir="artifacts"):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")

    from ..utils.artifact_utils import prepare_artifact_dirs
    models_dir, plots_dir, logs_dir = prepare_artifact_dirs(output_dir)

    # Load Iris dataset
    X, y, feature_names, target_names = load_iris_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Logistic Regression
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    # Save confusion matrix plot
    plot_path = os.path.join(plots_dir, f"iris_sklearn_confusion_{timestamp}.png")
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Confusion Matrix: Iris (sklearn)")
    plt.savefig(plot_path)
    plt.close()

    # Save model
    model_path = os.path.join(models_dir, f"iris_sklearn_model_{timestamp}.pkl")
    joblib.dump(clf, model_path)

    # Save log
    save_log_and_plot(
        dataset="iris",
        framework="sklearn",
        accuracy=test_acc,
        loss=None,
        epochs=None,
        batch_size=None,
        plot_path=plot_path,
        logs_dir=logs_dir
    )

    # NEW: structured return object
    result = {
        "framework": "sklearn",
        "dataset": "iris",
        "accuracy": test_acc,
        "model_path": model_path,
        "plot_path": plot_path,
        "timestamp": timestamp
    }

    return result



def run_mnist_demo_sklearn(output_dir="artifacts"):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")

    from ..utils.artifact_utils import prepare_artifact_dirs
    models_dir, plots_dir, logs_dir = prepare_artifact_dirs(output_dir)

    # Construct artifact paths
    plot_path = os.path.join(plots_dir, f"mnist_sklearn_confusion_{timestamp}.png")
    model_path = os.path.join(models_dir, f"mnist_sklearn_model_{timestamp}.pkl")

    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = load_mnist_dataset()
    x_train = x_train.reshape(len(x_train), -1) / 255.0
    x_test = x_test.reshape(len(x_test), -1) / 255.0

    # Train Logistic Regression
    clf = LogisticRegression(max_iter=1000)
    clf.fit(x_train, y_train)

    # Evaluate
    y_pred = clf.predict(x_test)
    test_acc = accuracy_score(y_test, y_pred)

    # Save confusion matrix plot
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Confusion Matrix: MNIST (sklearn)")
    plt.savefig(plot_path)
    plt.close()

    # Save model
    joblib.dump(clf, model_path)

    # Save log
    save_log_and_plot(
        dataset="mnist",
        framework="sklearn",
        accuracy=test_acc,
        loss=None,
        epochs=None,
        batch_size=None,
        plot_path=plot_path,
        logs_dir=logs_dir
    )

    # NEW: structured return object
    result = {
        "framework": "sklearn",
        "dataset": "mnist",
        "accuracy": test_acc,
        "model_path": model_path,
        "plot_path": plot_path,
        "timestamp": timestamp
    }

    return result


def run_imdb_demo_sklearn(output_dir="artifacts"):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")

    from ..utils.artifact_utils import prepare_artifact_dirs
    models_dir, plots_dir, logs_dir = prepare_artifact_dirs(output_dir)

    # Loader already returns train/test splits
    X_train, X_test, y_train, y_test = load_imdb_dataset()

    # Flatten padded sequences so LogisticRegression can handle them
    X_train = X_train.reshape(len(X_train), -1)
    X_test = X_test.reshape(len(X_test), -1)

    # Train Logistic Regression
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    # Save confusion matrix plot
    plot_path = os.path.join(plots_dir, f"imdb_sklearn_confusion_{timestamp}.png")
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Confusion Matrix: IMDB (sklearn)")
    plt.savefig(plot_path)
    plt.close()

    # Save model
    model_path = os.path.join(models_dir, f"imdb_sklearn_model_{timestamp}.pkl")
    joblib.dump(clf, model_path)

    # Save log
    save_log_and_plot(
        dataset="imdb",
        framework="sklearn",
        accuracy=test_acc,
        loss=None,
        epochs=None,
        batch_size=None,
        plot_path=plot_path,
        logs_dir=logs_dir
    )

    # NEW: structured return object
    result = {
        "framework": "sklearn",
        "dataset": "imdb",
        "accuracy": test_acc,
        "model_path": model_path,
        "plot_path": plot_path,
        "timestamp": timestamp
    }
    return result



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run sklearn demo")
    parser.add_argument("--dataset", choices=["mnist", "iris", "imdb"], default="mnist")
    parser.add_argument("--output_dir", default="artifacts")
    args = parser.parse_args()

    print(f"Running sklearn demo for dataset: {args.dataset}")
    run_sklearn_demo(dataset=args.dataset, output_dir=args.output_dir)