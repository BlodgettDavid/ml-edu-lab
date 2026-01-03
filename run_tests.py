import subprocess
import sys

# -----------------------------------------
# Helper to run a command and stream output
# -----------------------------------------
def run(cmd):
    print(f"\n=== Running: {cmd} ===\n")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"\nCommand failed with exit code {result.returncode}\n")


# -----------------------------------------
# Test definitions (mirroring your .bat file)
# -----------------------------------------

def sklearn_iris():
    run("python -m src.algorithms.sklearn_demo --dataset iris")

def sklearn_mnist():
    run("python -m src.algorithms.sklearn_demo --dataset mnist")

def sklearn_imdb():
    run("python -m src.algorithms.sklearn_demo --dataset imdb")


def pytorch_iris():
    run("python -m src.algorithms.pytorch_demo --dataset iris --epochs 1 --batch_size 16 --depth 1")

def pytorch_mnist():
    run("python -m src.algorithms.pytorch_demo --dataset mnist --epochs 1 --batch_size 64 --depth 1")

def pytorch_imdb():
    run("python -m src.algorithms.pytorch_demo --dataset imdb --epochs 1 --batch_size 64 --depth 1")


def tensorflow_iris():
    run("python -m src.algorithms.tensorflow_demo --dataset iris --epochs 1 --batch_size 16 --depth 1")

def tensorflow_mnist():
    run("python -m src.algorithms.tensorflow_demo --dataset mnist --epochs 1 --batch_size 64 --depth 1")

def tensorflow_imdb():
    run("python -m src.algorithms.tensorflow_demo --dataset imdb --epochs 1 --batch_size 64 --depth 1")


# -----------------------------------------
# Framework → Dataset mapping
# -----------------------------------------

FRAMEWORKS = {
    "1": ("Scikit-learn", {
        "1": ("iris", sklearn_iris),
        "2": ("mnist", sklearn_mnist),
        "3": ("imdb", sklearn_imdb),
        "4": ("all", lambda: [sklearn_iris(), sklearn_mnist(), sklearn_imdb()])
    }),
    "2": ("PyTorch", {
        "1": ("iris", pytorch_iris),
        "2": ("mnist", pytorch_mnist),
        "3": ("imdb", pytorch_imdb),
        "4": ("all", lambda: [pytorch_iris(), pytorch_mnist(), pytorch_imdb()])
    }),
    "3": ("TensorFlow", {
        "1": ("iris", tensorflow_iris),
        "2": ("mnist", tensorflow_mnist),
        "3": ("imdb", tensorflow_imdb),
        "4": ("all", lambda: [tensorflow_iris(), tensorflow_mnist(), tensorflow_imdb()])
    }),
}


# -----------------------------------------
# Interactive menu
# -----------------------------------------

def main():
    print("\n============================================")
    print("   ML-EDU-LAB: Cross-Platform Test Runner")
    print("============================================\n")

    print("Select a framework:")
    print("  1) Scikit-learn")
    print("  2) PyTorch")
    print("  3) TensorFlow")
    print("  4) Run ALL frameworks")
    print("  5) Exit\n")

    choice = input("Enter choice (1-5): ").strip()

    if choice == "5":
        sys.exit(0)

    if choice == "4":
        print("\nRunning ALL frameworks on ALL datasets...\n")
        for fw_key, (fw_name, datasets) in FRAMEWORKS.items():
            print(f"\n=== {fw_name} ===")
            datasets["4"][1]()  # run "all"
        return

    if choice not in FRAMEWORKS:
        print("Invalid choice.")
        return

    fw_name, datasets = FRAMEWORKS[choice]
    print(f"\nSelected framework: {fw_name}\n")

    print("Select dataset:")
    print("  1) iris")
    print("  2) mnist")
    print("  3) imdb")
    print("  4) Run ALL datasets\n")

    ds_choice = input("Enter choice (1-4): ").strip()

    if ds_choice not in datasets:
        print("Invalid dataset choice.")
        return

    ds_name, test_fn = datasets[ds_choice]
    print(f"\nRunning {fw_name} tests on {ds_name}...\n")
    test_fn()


if __name__ == "__main__":
    main()
