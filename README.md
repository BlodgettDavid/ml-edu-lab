# ML Education Lab

## 1. Overview
This project is a **reproducible, cross-framework machine learning education lab** designed to help students explore core ML workflows across **scikit-learn, PyTorch, and TensorFlow**. The goal is to provide a clean, consistent, and fully transparent pipeline that demonstrates:

* Loading and exploring datasets
* Training models across multiple frameworks
* Generating timestamped artifacts (models, plots, logs)
* Evaluating results
* Running inference
* Visualizing data and model behavior

All training scripts follow a unified architecture and produce artifacts inside the `artifacts/` directory, making it easy for learners to compare frameworks and understand how ML systems behave end-to-end.

---

## 2. Project Structure
```text
ml-edu-lab/
│
├── artifacts/                # Timestamped models, plots, logs (auto-generated)
│   ├── models/
│   ├── plots/
│   ├── logs/
│   └── data/
│
├── src/
│   ├── algorithms/           # Training demos (sklearn, PyTorch, TensorFlow)
│   ├── data_loaders/         # Iris, MNIST, IMDB loaders
│   ├── utils/                # Shared helpers (timestamping, logging, paths)
│   ├── visualize/            # GUI (Streamlit app will live here)
│   └── main.py               # Entry point for CLI or GUI launcher
│
├── run_tests.bat             # Developer smoke-test script
├── requirements.txt          # Reproducible environment
└── README.md                 # Project documentation

## 3. Running Training Scripts
Each framework provides a consistent CLI interface. Use the following commands:

### Scikit-learn
```bash
python -m src.algorithms.sklearn_demo --dataset mnist
python -m src.algorithms.sklearn_demo --dataset iris
python -m src.algorithms.sklearn_demo --dataset imdb


### PyTorch
```bash
python -m src.algorithms.pytorch_demo mnist --epochs 5 --batch_size 128 --depth 2
python -m src.algorithms.pytorch_demo imdb --epochs 5 --batch_size 128 --depth 2

### TensorFlow
```bash
python -m src.algorithms.tensorflow_demo --dataset mnist --epochs 5 --batch_size 128 --conv_depth 2
python -m src.algorithms.tensorflow_demo --dataset imdb --epochs 5 --batch_size 128

## 4. Artifact Architecture
Every training run produces a clean set of artifacts inside the `artifacts/` directory. This reinforces reproducibility and helps students understand the experiment lifecycle.

**Example filenames:**
* `mnist_pytorch_model_2025-12-24_04-18-22.pt`
* `imdb_tensorflow_confusion_2025-12-24_04-19-10.png`
* `results.log` (append-only)

## 5. Inference & GUI (Upcoming)
Two major enhancements are planned to complete the educational experience:

### 1️⃣ Unified Inference Script
A single entry point that will:
* Load timestamped models.
* Run predictions on new samples.
* Print results to screen.
* Optionally log inference events.

### 2️⃣ Streamlit GUI
A visual interface that will live in `src/visualize/app.py` and be launched through:
```bash
python src/main.py

## 6. Developer Tools
A smoke-test script is included for maintainers to validate the environment:
```bash
run_tests.bat


## 7. Installation
Create a virtual environment and install dependencies:

```bash
# Create the environment
python -m venv .venv

# Activate the environment (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt


### Section 8: Goals

```markdown
## 8. Goals
This project is designed to help students and educators:

* **Understand** ML workflows end-to-end.
* **Compare** frameworks in a consistent environment.
* **Explore** datasets visually.
* **Build intuition** through hands-on experimentation.
* **Learn** reproducible ML practices.
* **Understand** artifact pipelines and model lifecycle.

It also serves as a foundation for more advanced curriculum modules.