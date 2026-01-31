import os
import sys
import argparse


# NEW: import inference utilities
from src.utils.inference_utils import load_model, run_inference

# Correct imports for demos
from src.algorithms.sklearn_demo import run_sklearn_demo
from src.algorithms.tensorflow_demo import run_tensorflow_demo
from src.algorithms.pytorch_demo import run_pytorch_demo
from src.utils.artifact_utils import prepare_artifact_dirs

#for the evaluetion
import os
from .algorithms.sklearn_demo import load_sklearn_model
from .algorithms.tensorflow_demo import load_tensorflow_model
from .algorithms.pytorch_demo import load_pytorch_model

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
    prediction = run_inference(model, input_values)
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