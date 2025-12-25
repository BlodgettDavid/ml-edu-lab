import os
from datetime import datetime
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from src.data_loaders import load_mnist_dataset, load_imdb_dataset
from src.utils import save_log_and_plot

# -------------------------------
# MNIST Model
# -------------------------------
class SimpleNN(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=128, num_classes=10):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

def run_mnist_demo_pytorch(output_dir="artifacts"):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    models_dir, plots_dir, logs_dir = [os.path.join(output_dir, d) for d in ["models","plots","logs"]]
    for d in [models_dir, plots_dir, logs_dir]: os.makedirs(d, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_mnist_dataset()
    x_train = torch.tensor(x_train.reshape(len(x_train), -1)/255.0, dtype=torch.float32)
    x_test  = torch.tensor(x_test.reshape(len(x_test), -1)/255.0, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test  = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)

    model = SimpleNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train
    for epoch in range(5):
        for xb, yb in train_loader:
            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

    # Evaluate
    with torch.no_grad():
        preds = model(x_test).argmax(dim=1).numpy()
    test_acc = accuracy_score(y_test.numpy(), preds)

    # Confusion matrix plot
    plot_path = os.path.join(plots_dir, f"mnist_pytorch_confusion_{timestamp}.png")
    ConfusionMatrixDisplay.from_predictions(y_test.numpy(), preds)
    plt.title("Confusion Matrix: MNIST (PyTorch)")
    plt.savefig(plot_path)
    plt.close()

    # Save model
    model_path = os.path.join(models_dir, f"mnist_pytorch_model_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)

    save_log_and_plot(
    dataset="mnist",
    framework="pytorch",
    accuracy=test_acc,
    loss=None,
    epochs=5,
    batch_size=64,
    plot_path=plot_path,
    logs_dir=logs_dir
    )

    return model, test_acc

# -------------------------------
# IMDB Model
# -------------------------------
class ImdbNN(nn.Module):
    def __init__(self, vocab_size=20000, embed_dim=128, hidden_dim=128, num_classes=2):
        super(ImdbNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.fc1 = nn.Linear(embed_dim*500, hidden_dim)  # 500 = maxlen
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = x.view(x.size(0), -1)  # flatten
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

def run_imdb_demo_pytorch(output_dir="artifacts"):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    models_dir, plots_dir, logs_dir = [os.path.join(output_dir, d) for d in ["models","plots","logs"]]
    for d in [models_dir, plots_dir, logs_dir]: os.makedirs(d, exist_ok=True)

    X_train, X_test, y_train, y_test = load_imdb_dataset()
    X_train = torch.tensor(X_train, dtype=torch.long)
    X_test  = torch.tensor(X_test, dtype=torch.long)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test  = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)

    model = ImdbNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(3):  # fewer epochs for scaffold
        for xb, yb in train_loader:
            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        preds = model(X_test).argmax(dim=1).numpy()
    test_acc = accuracy_score(y_test.numpy(), preds)

    plot_path = os.path.join(plots_dir, f"imdb_pytorch_confusion_{timestamp}.png")
    ConfusionMatrixDisplay.from_predictions(y_test.numpy(), preds)
    plt.title("Confusion Matrix: IMDB (PyTorch)")
    plt.savefig(plot_path)
    plt.close()

    model_path = os.path.join(models_dir, f"imdb_pytorch_model_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)

    save_log_and_plot("imdb","pytorch",test_acc,None,3,64,plot_path,logs_dir)

    save_log_and_plot(
    dataset="imdb",
    framework="pytorch",
    accuracy=test_acc,
    loss=None,
    epochs=3,
    batch_size=64,
    plot_path=plot_path,
    logs_dir=logs_dir
    )

    return model, test_acc

# -------------------------------
# Dispatcher & CLI
# -------------------------------
def run_pytorch_demo(dataset="mnist", output_dir="artifacts"):
    if dataset == "mnist":
        return run_mnist_demo_pytorch(output_dir)
    elif dataset == "imdb":
        return run_imdb_demo_pytorch(output_dir)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run PyTorch demo")
    parser.add_argument("--dataset", choices=["mnist","imdb"], default="mnist")
    parser.add_argument("--output_dir", default="artifacts")
    args = parser.parse_args()

    print(f"Running PyTorch demo for dataset: {args.dataset}")
    run_pytorch_demo(args.dataset, args.output_dir)