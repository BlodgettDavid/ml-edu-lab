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


# ============================================================
# MNIST — Dynamic MLP (depth + dropout)
# ============================================================
def run_mnist_demo_pytorch(output_dir, epochs, batch_size, depth, dropout):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    models_dir, plots_dir, logs_dir = [
        os.path.join(output_dir, d) for d in ["models", "plots", "logs"]
    ]
    for d in [models_dir, plots_dir, logs_dir]:
        os.makedirs(d, exist_ok=True)

    # Load MNIST
    (x_train, y_train), (x_test, y_test) = load_mnist_dataset()
    x_train = torch.tensor(x_train.reshape(len(x_train), -1) / 255.0, dtype=torch.float32)
    x_test  = torch.tensor(x_test.reshape(len(x_test), -1) / 255.0, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test  = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True
    )

    # Build dynamic MLP
    layers = []
    input_dim = 784
    hidden_dim = 128

    for i in range(depth):
        layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))

    layers.append(nn.Linear(hidden_dim, 10))
    model = nn.Sequential(*layers)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train
    for epoch in range(epochs):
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

    # Confusion matrix
    plot_path = os.path.join(plots_dir, f"mnist_pytorch_confusion_{timestamp}.png")
    ConfusionMatrixDisplay.from_predictions(y_test.numpy(), preds)
    plt.title(f"Confusion Matrix: MNIST (PyTorch, depth={depth}, dropout={dropout})")
    plt.savefig(plot_path)
    plt.close()

    # Save model
    model_path = os.path.join(models_dir, f"mnist_pytorch_model_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)

    # Log
    save_log_and_plot(
        dataset="mnist",
        framework="pytorch",
        accuracy=test_acc,
        loss=None,
        epochs=epochs,
        batch_size=batch_size,
        plot_path=plot_path,
        logs_dir=logs_dir
    )

    return model, test_acc


class EarlyStopping:
    """
    Early stopping utility for PyTorch training loops.

    NOTE: We monitor validation loss because it is a smooth, reliable signal
    of generalization. Alternatives include:
    - Monitoring validation accuracy (more interpretable but noisier).
    - No early stopping at all (simpler, but wastes compute and often overfits IMDB).
    """
    def __init__(self, patience=2, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, val_loss):
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs > self.patience:
                self.should_stop = True
        return self.should_stop


class ImdbCNN(nn.Module):
    """
    CNN-based text classifier for IMDB.

    Why CNN?
    - Captures local n-gram patterns (e.g., "not good", "very boring").
    - Fast to train and easy to explain.
    - Preserves word order over short windows.

    Alternatives:
    - LSTM/BiLSTM: better long-range modeling but slower and more complex.
    - Transformer encoder: state-of-the-art but too heavy for an introductory demo.
    - MLP on flattened embeddings: simplest, but loses word order and performs poorly.
    """
    def __init__(
        self,
        vocab_size=20000,
        embed_dim=128,
        num_filters=128,
        kernel_size=5,
        hidden_dim=128,
        num_classes=2,
        depth=2,
        dropout=0.3,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        conv_layers = []
        in_channels = embed_dim

        # depth = number of Conv1D layers
        for _ in range(depth):
            conv_layers.append(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=num_filters,
                    kernel_size=kernel_size,
                    padding="same",
                )
            )
            conv_layers.append(nn.ReLU())
            in_channels = num_filters

        self.conv_stack = nn.Sequential(*conv_layers)
        self.pool = nn.AdaptiveMaxPool1d(1)

        # NOTE: One hidden dense layer is a balanced choice.
        # Alternatives:
        # - More dense layers: more expressive but more parameters.
        # - No dense layer: simpler but slightly worse accuracy.
        self.classifier = nn.Sequential(
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(num_filters, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        x = self.embedding(x)         # (batch, seq_len, embed_dim)
        x = x.transpose(1, 2)         # (batch, embed_dim, seq_len)
        x = self.conv_stack(x)        # (batch, num_filters, seq_len)
        x = self.pool(x).squeeze(-1)  # (batch, num_filters)
        return self.classifier(x)



def train_imdb_cnn(
    model,
    train_loader,
    val_loader,
    epochs=5,
    lr=0.001,
    patience=2,
    device="cpu",
):
    """
    Unified training loop with:
    - Early stopping
    - ReduceLROnPlateau learning-rate scheduling

    Why ReduceLROnPlateau?
    - Adapts LR based on validation loss.
    Alternatives:
    - StepLR: simpler but less adaptive.
    - CosineAnnealingLR: elegant but harder to explain to beginners.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
   

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1,
    )

    early_stopper = EarlyStopping(patience=patience)

    best_state = None
    best_val_loss = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)

        avg_train_loss = total_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * xb.size(0)
                correct += (logits.argmax(dim=1) == yb).sum().item()

        avg_val_loss = val_loss / len(val_loader.dataset)
        val_acc = correct / len(val_loader.dataset)

        scheduler.step(avg_val_loss)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"val_acc={val_acc:.4f}"
        )

        # Track best model
        if best_val_loss is None or avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = model.state_dict()

        # Early stopping
        if early_stopper.step(avg_val_loss):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model



def run_imdb_demo_pytorch(output_dir, epochs, batch_size, depth, dropout):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    models_dir, plots_dir, logs_dir = [
        os.path.join(output_dir, d) for d in ["models", "plots", "logs"]
    ]
    for d in [models_dir, plots_dir, logs_dir]:
        os.makedirs(d, exist_ok=True)

    # Load IMDB
    X_train, X_test, y_train, y_test = load_imdb_dataset()

    X_train = torch.tensor(X_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.long)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    # Clean, readable train/val split (Option A)
    from sklearn.model_selection import train_test_split
    X_train_part, X_val, y_train_part, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )

    train_loader = DataLoader(
        TensorDataset(X_train_part, y_train_part),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )

    # Build CNN model
    model = ImdbCNN(
        vocab_size=20000,
        embed_dim=128,
        num_filters=128,
        kernel_size=5,
        hidden_dim=128,
        num_classes=2,
        depth=depth,
        dropout=dropout,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Train with early stopping + LR scheduling
    model = train_imdb_cnn(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=0.001,
        patience=2,
        device=device,
    )

    # Final evaluation
    model.to(device)
    with torch.no_grad():
        logits = model(X_test.to(device))
        preds = logits.argmax(dim=1).cpu().numpy()
        y_true = y_test.numpy()

    test_acc = accuracy_score(y_true, preds)

    # Confusion matrix
    plot_path = os.path.join(plots_dir, f"imdb_pytorch_confusion_{timestamp}.png")
    ConfusionMatrixDisplay.from_predictions(y_true, preds)
    plt.title(f"Confusion Matrix: IMDB (PyTorch CNN, depth={depth}, dropout={dropout})")
    plt.savefig(plot_path)
    plt.close()

    # Save model
    model_path = os.path.join(models_dir, f"imdb_pytorch_cnn_model_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)

    # Log
    save_log_and_plot(
        dataset="imdb",
        framework="pytorch",
        accuracy=test_acc,
        loss=None,
        epochs=epochs,
        batch_size=batch_size,
        plot_path=plot_path,
        logs_dir=logs_dir,
    )

    return model, test_acc

# ============================================================
# IRIS — Dynamic MLP (depth + dropout) with Early Stopping + LR Scheduling
# ============================================================
def run_iris_demo_pytorch(output_dir, epochs, batch_size, depth, dropout):
    from sklearn.model_selection import train_test_split
    from src.data_loaders import load_iris_dataset

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    models_dir, plots_dir, logs_dir = [
        os.path.join(output_dir, d) for d in ["models", "plots", "logs"]
    ]
    for d in [models_dir, plots_dir, logs_dir]:
        os.makedirs(d, exist_ok=True)

    # Load Iris
    # Load Iris
    X, y, _, _ = load_iris_dataset()

    # Standardize features (critical for PyTorch stability)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Single split ONLY — train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test  = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test  = torch.tensor(y_test, dtype=torch.long)

    # Use TEST SET as validation set (same as TensorFlow)
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False
    )

    # -------------------------------
    # Build dynamic MLP
    # -------------------------------
    layers = []
    input_dim = 4
    hidden_dim = 32

    for i in range(depth):
        layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))

    layers.append(nn.Linear(hidden_dim, 3))
    model = nn.Sequential(*layers)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # -------------------------------
    # LR scheduler + Early stopping
    # -------------------------------
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    early_stopper = EarlyStopping(patience=5)
    best_state = None
    best_val_loss = float("inf")

    # -------------------------------
    # Training loop
    # -------------------------------
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)

        avg_train_loss = total_loss / len(train_loader.dataset)

        # Validation (using test set)
        model.eval()
        val_loss = 0.0
        correct = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * xb.size(0)
                correct += (logits.argmax(dim=1) == yb).sum().item()

        avg_val_loss = val_loss / len(val_loader.dataset)
        val_acc = correct / len(val_loader.dataset)

        scheduler.step(avg_val_loss)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"val_acc={val_acc:.4f}"
        )

        # Track best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = model.state_dict()

        # Early stopping
        if early_stopper.step(avg_val_loss):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    # -------------------------------
    # Final evaluation
    # -------------------------------
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1).numpy()
    test_acc = accuracy_score(y_test.numpy(), preds)

    # Confusion matrix
    plot_path = os.path.join(plots_dir, f"iris_pytorch_confusion_{timestamp}.png")
    ConfusionMatrixDisplay.from_predictions(y_test.numpy(), preds)
    plt.title(f"Confusion Matrix: Iris (PyTorch, depth={depth}, dropout={dropout})")
    plt.savefig(plot_path)
    plt.close()

    # Save model
    model_path = os.path.join(models_dir, f"iris_pytorch_model_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)

    # Log
    save_log_and_plot(
        dataset="iris",
        framework="pytorch",
        accuracy=test_acc,
        loss=None,
        epochs=epochs,
        batch_size=batch_size,
        plot_path=plot_path,
        logs_dir=logs_dir
    )

    return model, test_acc



# ============================================================
# Dispatcher & CLI
# ============================================================
def run_pytorch_demo(dataset, output_dir, epochs, batch_size, depth, dropout):
    if dataset == "mnist":
        return run_mnist_demo_pytorch(output_dir, epochs, batch_size, depth, dropout)
    elif dataset == "imdb":
        return run_imdb_demo_pytorch(output_dir, epochs, batch_size, depth, dropout)
    elif dataset == "iris":
        return run_iris_demo_pytorch(output_dir, epochs, batch_size, depth, dropout)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run PyTorch demo")

    parser.add_argument("--dataset", choices=["mnist", "imdb", "iris"], default="mnist")
    parser.add_argument("--output_dir", default="artifacts")

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)

    args = parser.parse_args()

    print(f"Running PyTorch demo for dataset: {args.dataset}")
    run_pytorch_demo(
        dataset=args.dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        depth=args.depth,
        dropout=args.dropout
    )