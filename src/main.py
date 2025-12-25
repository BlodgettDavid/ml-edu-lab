import os
import sys
import argparse
from src.algorithms import run_sklearn_demo, run_tensorflow_demo, run_pytorch_demo

def main():
    # create artifact dirs only
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    parser = argparse.ArgumentParser(description="ML Education Lab CLI")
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

    print(f"Running {args.framework} demo on {args.dataset} dataset...")

    if args.dry_run:
        print("Dry run: directories ensured and arguments validated.")
        print(f"  Directories: logs/, models/, plots/")
        print(f"  Framework: {args.framework}")
        print(f"  Dataset: {args.dataset}")
        return 0

    try:
        if args.framework == "sklearn":
            # sklearn supports all three datasets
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
