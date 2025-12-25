import os
import sys
import argparse

# NEW: import inference utilities
from utils.inference_utils import load_model, run_inference

# Existing imports for demos
from src.algorithms import run_sklearn_demo, run_tensorflow_demo, run_pytorch_demo


def cli_inference(args):
    """Run inference from the command line."""
    model = load_model(args.model)
    input_values = [float(x) for x in args.input.split(",")]
    prediction = run_inference(model, input_values)
    print(f"Prediction: {prediction}")


def main():
    # create artifact dirs only
    os.makedirs("artifacts/logs", exist_ok=True)
    os.makedirs("artifacts/models", exist_ok=True)
    os.makedirs("artifacts/plots", exist_ok=True)
    os.makedirs("artifacts/data", exist_ok=True)


    parser = argparse.ArgumentParser(description="ML Education Lab CLI")

    # NEW: inference arguments
    parser.add_argument("--inference", action="store_true",
                        help="Run inference using a saved model")
    parser.add_argument("--model", type=str,
                        help="Path to the saved model file")
    parser.add_argument("--input", type=str,
                        help="Comma-separated input values for inference")

    # Existing arguments
    parser.add_argument(
        "--framework",
        choices=["sklearn", "tensorflow", "pytorch"],
        default="sklearn",
        help="Choose which framework demo to run (default: sklearn)"
    )
    parser.add_argument(
        "--dataset",
        choices=["iris", "mnist", "imdb"],
        default="iris",
        help="Choose which dataset to use (default: iris)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate args and directories but do not run the demo"
    )

    args = parser.parse_args()

    # NEW: inference mode takes priority
    if args.inference:
        if not args.model or not args.input:
            print("Error: --model and --input are required for inference.")
            return 1
        cli_inference(args)
        return 0

    # Existing demo logic
    print(f"Running {args.framework} demo on {args.dataset} dataset...")

    if args.dry_run:
        print("Dry run: directories ensured and arguments validated.")
        print(f"  Directories: logs/, models/, plots/")
        print(f"  Framework: {args.framework}")
        print(f"  Dataset: {args.dataset}")
        return 0

    try:
        if args.framework == "sklearn":
            clf, acc = run_sklearn_demo(dataset=args.dataset)
            print(f"Model returned from demo: {clf}")
            print(f"Accuracy returned from demo: {acc:.2f}")

        elif args.framework == "tensorflow":
            if args.dataset != "mnist":
                raise ValueError("TensorFlow demo currently supports MNIST only")
            run_tensorflow_demo(dataset=args.dataset)

        elif args.framework == "pytorch":
            if args.dataset != "mnist":
                raise ValueError("PyTorch demo currently supports MNIST only")
            run_pytorch_demo(dataset=args.dataset)

    except Exception as exc:
        print(f"Error running demo: {exc}", file=sys.stderr)
        return 2

    print("Demo complete. Check logs/ and models/ for outputs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())