# ML Education Lab

## 1. Overview
The **ML Education Lab** is a reproducible, cross-framework machine learning education environment designed to help students explore core ML workflows across **scikit-learn**, **PyTorch**, and **TensorFlow**.

The project provides a clean, consistent, and transparent pipeline that demonstrates:
* Loading and exploring datasets
* Training models across multiple frameworks
* Generating timestamped artifacts (models, plots, logs)
* Evaluating results
* Running inference
* Visualizing data and model behavior

All training scripts follow a unified architecture and produce artifacts inside the artifacts/ directory.

---

## 2. Project Structure
```
ml-edu-lab/
│
├── artifacts/                # Timestamped models, plots, logs (auto-generated)
│   ├── models/
│   ├── plots/
│   └── logs/
│
├── src/
│   ├── algorithms/           # Training demos (sklearn, PyTorch, TensorFlow)
│   ├── data_loaders/         # Iris, MNIST, IMDB loaders
│   ├── utils/                # Shared helpers (timestamping, logging, paths)
│   ├── visualize/            # GUI (Streamlit app will live here)
│   └── main.py               # Entry point for CLI or GUI launcher
│
├── run_tests.py              # Cross-platform interactive test runner
├── requirements.txt          # Reproducible environment
└── README.md                 # Project documentation
```

---

## 3. Running Training Scripts
All frameworks share a unified CLI interface. 

### Scikit-learn
```bash
python -m src.algorithms.sklearn_demo --dataset mnist
python -m src.algorithms.sklearn_demo --dataset iris
python -m src.algorithms.sklearn_demo --dataset imdb
```

### PyTorch
```bash
python -m src.algorithms.pytorch_demo --dataset mnist --epochs 5 --batch_size 128 --depth 2
python -m src.algorithms.pytorch_demo --dataset imdb --epochs 5 --batch_size 128 --depth 2
python -m src.algorithms.pytorch_demo --dataset iris --epochs 5 --batch_size 32 --depth 2
```

### TensorFlow
```bash
python -m src.algorithms.tensorflow_demo --dataset mnist --epochs 5 --batch_size 128 --depth 2
python -m src.algorithms.tensorflow_demo --dataset imdb --epochs 5 --batch_size 128 --depth 2
python -m src.algorithms.tensorflow_demo --dataset iris --epochs 5 --batch_size 32 --depth 2
```

---

## 4. Artifact Architecture
Every training run produces a clean set of artifacts inside the artifacts/ directory:
* models/ — saved model files
* plots/ — accuracy/loss curves or confusion matrices
* logs/ — append‑only experiment log (results.log)

---

## 5. Cross Platform Test Runner
```bash
python -m src.main --gui
```

---

## 6. Inference & GUI (Upcoming)
### a) Unified Inference Script
A single entry point to load models and run predictions.

### b) Streamlit GUI
Launched via:
```bash
python src/main.py
```

---

## 7. Installation
```bash
# Create and activate environment
python -m venv .venv
source .venv/bin/activate # Use .venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt
```

---

## 8. Goals
* Understand ML workflows end‑to‑end.
* Compare frameworks in a consistent environment.
* Build intuition through hands‑on experimentation.

---

## 9. Dataset Types and Logic

| Dataset | Type | Classes | Binary? |
| :--- | :--- | :--- | :--- |
| Iris | Tabular | 3 | ❌ No |
| MNIST | Images | 10 | ❌ No |
| IMDB | Text | 2 | ✅ Yes |

### Why This Matters
Logistic regression performs well on Iris but struggles on MNIST/IMDB, demonstrating why model capacity and Deep Learning matter.