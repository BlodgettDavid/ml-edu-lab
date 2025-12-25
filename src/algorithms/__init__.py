 # src/algorithms/__init__.py

from .sklearn_demo import run_sklearn_demo
from .tensorflow_demo import run_tensorflow_demo   # dispatcher you’ll add in tensorflow_demo.py
from .pytorch_demo import run_pytorch_demo

__all__ = [
    "run_sklearn_demo",
    "run_tensorflow_demo",
    "run_pytorch_demo",
]