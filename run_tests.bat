@echo off
REM Activate virtual environment (adjust path if different)
call .venv\Scripts\activate

echo === PyTorch - MNIST smoke tests ===
python -m src.algorithms.pytorch_demo mnist --epochs 1 --batch_size 64 --depth 1
python -m src.algorithms.pytorch_demo mnist --epochs 1 --batch_size 128 --depth 2
python -m src.algorithms.pytorch_demo mnist --epochs 5 --batch_size 128 --depth 2 --dropout 0.3

echo.
echo === PyTorch - IMDB tests ===
python -m src.algorithms.pytorch_demo imdb --epochs 1 --batch_size 64 --depth 1
python -m src.algorithms.pytorch_demo imdb --epochs 1 --batch_size 128 --depth 2
python -m src.algorithms.pytorch_demo imdb --epochs 5 --batch_size 128 --depth 2 --dropout 0.3
python -m src.algorithms.pytorch_demo imdb --epochs 10 --batch_size 256 --depth 3 --dropout 0.5

echo.
echo === TensorFlow - MNIST tests ===
python -m src.algorithms.tensorflow_demo --dataset mnist --epochs 1 --batch_size 64 --conv_depth 1
python -m src.algorithms.tensorflow_demo --dataset mnist --epochs 1 --batch_size 128 --conv_depth 2
python -m src.algorithms.tensorflow_demo --dataset mnist --epochs 5 --batch_size 128 --conv_depth 2 --dropout 0.3

echo.
echo === TensorFlow - IMDB tests ===
python -m src.algorithms.tensorflow_demo --dataset imdb --epochs 1 --batch_size 64 --dense_depth 1
python -m src.algorithms.tensorflow_demo --dataset imdb --epochs 1 --batch_size 128 --dense_depth 2
python -m src.algorithms.tensorflow_demo --dataset imdb --epochs 5 --batch_size 128 --dense_depth 2 --dropout 0.3

echo.
echo All tests finished.
pause