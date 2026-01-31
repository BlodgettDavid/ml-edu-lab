import os
from datetime import datetime
import matplotlib.pyplot as plt

import joblib
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

from ..data_loaders.mnist_loader import load_mnist_dataset
from ..data_loaders.imdb_loader import load_imdb_dataset
from ..data_loaders.iris_loader import load_iris_dataset

from ..utils.artifact_utils import prepare_artifact_dirs, save_log_and_plot


def load_pytorch_model(model_path, dataset):
    """
    Unified PyTorch evaluation loader.
    Mirrors load_tensorflow_model and load_sklearn_model.
    """

    import torch
    import numpy as np
    from sklearn.metrics import accuracy_score
    from sklearn.preprocessing import StandardScaler

    # -----------------------------------------
    # Detect device
    # -----------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -----------------------------------------
    # Load metadata JSON (timestamp-based)
    # -----------------------------------------

    filename = os.path.basename(model_path)
    parts = filename.split("_")

    # Extract timestamp: last three underscore-separated parts
    date = parts[-3]                 # e.g., 2026-01-30
    time1 = parts[-2]                # e.g., 130244
    time2 = parts[-1].replace(".pt", "")  # e.g., 125470

    timestamp = f"{date}_{time1}_{time2}"

    
    # Detect dataset from model filename
    filename = os.path.basename(model_path)

    if "iris" in filename:
        prefix = "iris_pytorch"
    elif "mnist" in filename:
        prefix = "mnist_pytorch"
    elif "imdb" in filename:
        prefix = "imdb_pytorch"
    else:
        raise ValueError(f"Cannot determine dataset from model filename: {filename}")

    meta_path = os.path.join("artifacts", "logs", f"{prefix}_{timestamp}.json")
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    # -----------------------------------------
    # Dataset-specific model reconstruction
    # -----------------------------------------

    if dataset == "mnist":
        # Same architecture as training
        class SimpleCNN(nn.Module):
            def __init__(self, depth=1, dropout=0.0):
                super().__init__()
                layers = []
                in_channels = 1
                out_channels = 16

                for i in range(depth):
                    layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
                    layers.append(nn.ReLU())
                    if dropout > 0:
                        layers.append(nn.Dropout2d(dropout))
                    in_channels = out_channels

                self.conv_stack = nn.Sequential(*layers)
                self.fc = nn.Linear(out_channels * 28 * 28, 10)

            def forward(self, x):
                x = self.conv_stack(x)
                x = x.view(x.size(0), -1)
                return self.fc(x)

        model = SimpleCNN(
            depth=metadata["depth"],
            dropout=metadata["dropout"]
        )

        (_, _), (x_test, y_test) = load_mnist_dataset()
        x_test = torch.tensor(x_test, dtype=torch.float32).unsqueeze(1)
        y_test = torch.tensor(y_test, dtype=torch.long)

    elif dataset == "imdb":
        # Same architecture as training
        model = ImdbCNN(
            vocab_size=20000,
            embed_dim=128,
            num_filters=128,
            kernel_size=5,
            hidden_dim=128,
            num_classes=2,
            depth=metadata["depth"],
            dropout=metadata["dropout"],
        )

        _, x_test, _, y_test = load_imdb_dataset()
        x_test = torch.tensor(x_test, dtype=torch.long)
        y_test = torch.tensor(y_test, dtype=torch.long)

    elif dataset == "iris":
        # Rebuild the MLP
        layers = []
        input_dim = 4
        hidden_dim = 32
        depth = metadata["depth"]
        dropout = metadata["dropout"]

        for i in range(depth):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(hidden_dim, 3))
        model = nn.Sequential(*layers)

        # Load scaler
        scaler_path = model_path.replace("_model_", "_scaler_").replace(".pt", ".pkl")
        scaler = joblib.load(scaler_path)

        X, y, _, _ = load_iris_dataset()
        X = scaler.transform(X)

        from sklearn.model_selection import train_test_split
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        x_test = torch.tensor(X_test, dtype=torch.float32)
        y_test = torch.tensor(y_test, dtype=torch.long)

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    # -----------------------------------------
    # Load model weights
    # -----------------------------------------
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # -----------------------------------------
    # Run inference
    # -----------------------------------------
    with torch.no_grad():
        logits = model(x_test.to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

    accuracy = accuracy_score(y_test.numpy(), preds)

    # -----------------------------------------
    # Sample prediction
    # -----------------------------------------
    sample_idx = np.random.randint(0, len(preds))
    sample_pred = int(preds[sample_idx])
    sample_conf = float(np.max(probs[sample_idx]))

    # -----------------------------------------
    # Return unified dictionary
    # -----------------------------------------
    confusion_path = os.path.join(
    "artifacts",
    "plots",
    f"iris_pytorch_confusion_{timestamp}.png"
)

    
    
    return {
    "framework": "pytorch",
    "dataset": dataset,
    "accuracy": float(accuracy),
    "prediction": sample_pred,
    "probability": sample_conf,
    "timestamp": timestamp,

    # Training metadata
    "epochs": metadata.get("epochs"),
    "batch_size": metadata.get("batch_size"),
    "depth": metadata.get("depth"),
    "dropout": metadata.get("dropout"),

    # Artifact paths
    #"confusion_matrix_path": metadata.get("confusion_matrix_path"),
    "confusion_matrix_path": confusion_path,
    "curves_path": metadata.get("curves_path"),
    "plot_path": metadata.get("plot_path"),
    }


# ============================================================
# MNIST (PyTorch)
# ============================================================
def run_mnist_demo_pytorch(
    dataset="mnist",
    epochs=1,
    batch_size=64,
    dropout=0.0,
    depth=1,
    output_dir="artifacts",
):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")

    models_dir, plots_dir, logs_dir = prepare_artifact_dirs(output_dir)

    # -----------------------------
    # Load MNIST dataset
    # -----------------------------
    (x_train, y_train), (x_test, y_test) = load_mnist_dataset()

    x_train = torch.tensor(x_train, dtype=torch.float32).unsqueeze(1)
    x_test = torch.tensor(x_test, dtype=torch.float32).unsqueeze(1)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test),
        batch_size=batch_size,
        shuffle=False,
    )

    # -----------------------------
    # Define simple CNN model
    # -----------------------------
    class SimpleCNN(nn.Module):
        def __init__(self, depth=1, dropout=0.0):
            super().__init__()
            layers = []
            in_channels = 1
            out_channels = 16

            for i in range(depth):
                layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
                layers.append(nn.ReLU())
                if dropout > 0:
                    layers.append(nn.Dropout2d(dropout))
                in_channels = out_channels

            self.conv_stack = nn.Sequential(*layers)
            self.fc = nn.Linear(out_channels * 28 * 28, 10)

        def forward(self, x):
            x = self.conv_stack(x)
            x = x.view(x.size(0), -1)
            return self.fc(x)

    model = SimpleCNN(depth=depth, dropout=dropout)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # -----------------------------
    # Training loop (track loss/acc)
    # -----------------------------
    train_losses = []
    train_accuracies = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_x.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

        avg_loss = total_loss / len(train_loader.dataset)
        avg_acc = correct / total if total > 0 else 0.0

        train_losses.append(avg_loss)
        train_accuracies.append(avg_acc)

        print(f"Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | train_acc={avg_acc:.4f}")

    # -----------------------------
    # Evaluation
    # -----------------------------
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())

    test_acc = correct / total if total > 0 else 0.0
    test_loss = None  # not tracked separately

    # -----------------------------
    # Save confusion matrix plot
    # -----------------------------
    cm_path = os.path.join(plots_dir, f"mnist_pytorch_confusion_{timestamp}.png")
    ConfusionMatrixDisplay.from_predictions(all_labels, all_preds)
    plt.title("Confusion Matrix: MNIST (PyTorch)")
    plt.savefig(cm_path)
    plt.close()

    # -----------------------------
    # Save curves (loss + accuracy)
    # -----------------------------
    curves_path = os.path.join(plots_dir, f"mnist_pytorch_curves_{timestamp}.png")
    epochs_range = range(1, epochs + 1)

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_losses, marker="o")
    plt.title("Training Loss (PyTorch MNIST)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, train_accuracies, marker="o")
    plt.title("Training Accuracy (PyTorch MNIST)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.tight_layout()
    plt.savefig(curves_path)
    plt.close()

    # -----------------------------
    # Save model
    # -----------------------------
    model_path = os.path.join(models_dir, f"mnist_pytorch_model_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)

    # -----------------------------
    # Log
    # -----------------------------
    save_log_and_plot(
    dataset="mnist",
    framework="pytorch",
    accuracy=test_acc,
    loss=test_loss,
    epochs=epochs,
    batch_size=batch_size,
    dropout=dropout,
    depth=depth,
    confusion_matrix_path=cm_path,
    curves_path=curves_path,
    plot_path=curves_path,
    logs_dir=logs_dir,
    )


    # -----------------------------
    # Unified return dictionary
    # -----------------------------
    return {
    "framework": "pytorch",
    "dataset": "mnist",
    "accuracy": float(test_acc),
    "loss": test_loss,
    "epochs": epochs,
    "batch_size": batch_size,
    "dropout": dropout,
    "depth": depth,
    "model_path": model_path,
    "confusion_matrix_path": cm_path,
    "curves_path": curves_path,
    "plot_path": curves_path,   # FIXED
    "timestamp": timestamp,
    }


# ============================================================
# EarlyStopping utility
# ============================================================
class EarlyStopping:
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


# ============================================================
# IMDB (PyTorch CNN)
# ============================================================
class ImdbCNN(nn.Module):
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

        if best_val_loss is None or avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = model.state_dict()

        if early_stopper.step(avg_val_loss):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


def run_imdb_demo_pytorch(
    dataset="imdb",
    output_dir="artifacts",
    epochs=3,
    batch_size=64,
    depth=2,
    dropout=0.3,
):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")

    models_dir, plots_dir, logs_dir = prepare_artifact_dirs(output_dir)

    X_train, X_test, y_train, y_test = load_imdb_dataset()

    X_train = torch.tensor(X_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.long)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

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

    model = train_imdb_cnn(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=0.001,
        patience=2,
        device=device,
    )

    model.to(device)

    test_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False,
    )

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())

    y_true = all_labels
    preds = all_preds

    test_acc = accuracy_score(y_true, preds)
    test_loss = None  # not tracked separately

    # -----------------------------
    # Save confusion matrix plot
    # -----------------------------
    cm_path = os.path.join(plots_dir, f"imdb_pytorch_confusion_{timestamp}.png")
    ConfusionMatrixDisplay.from_predictions(y_true, preds)
    plt.title(f"Confusion Matrix: IMDB (PyTorch CNN, depth={depth}, dropout={dropout})")
    plt.savefig(cm_path)
    plt.close()

    # -----------------------------
    # No training curves yet for IMDB
    # -----------------------------
    curves_path = None
    plot_path = curves_path  # keep key for unification

    # -----------------------------
    # Save model
    # -----------------------------
    model_path = os.path.join(models_dir, f"imdb_pytorch_cnn_model_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)

    # -----------------------------
    # Log (same signature as MNIST)
    # -----------------------------
    save_log_and_plot(
        dataset="imdb",
        framework="pytorch",
        accuracy=test_acc,
        loss=test_loss,
        epochs=epochs,
        batch_size=batch_size,
        dropout=dropout,
        depth=depth,
        confusion_matrix_path=cm_path,
        curves_path=curves_path,
        plot_path=plot_path,
        logs_dir=logs_dir,
    )

    # -----------------------------
    # Unified return dictionary
    # -----------------------------
    return {
        "framework": "pytorch",
        "dataset": "imdb",
        "accuracy": float(test_acc),
        "loss": test_loss,
        "epochs": epochs,
        "batch_size": batch_size,
        "dropout": dropout,
        "depth": depth,
        "model_path": model_path,
        "confusion_matrix_path": cm_path,
        "curves_path": curves_path,
        "plot_path": plot_path,
        "timestamp": timestamp,
    }


# ============================================================
# Iris (PyTorch MLP)
# ============================================================
def run_iris_demo_pytorch(
    dataset="iris",
    output_dir="artifacts",
    epochs=50,
    batch_size=16,
    depth=1,
    dropout=0.0,
):

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")

    models_dir, plots_dir, logs_dir = prepare_artifact_dirs(output_dir)

    X, y, _, _ = load_iris_dataset()
    
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Save scaler
    scaler_path = os.path.join(
        output_dir,
        "models",
        f"iris_pytorch_scaler_{timestamp}.pkl"
    )
    joblib.dump(scaler, scaler_path)


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False,
    )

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

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    early_stopper = EarlyStopping(patience=5)
    best_state = None
    best_val_loss = float("inf")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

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

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = model.state_dict()

        if early_stopper.step(avg_val_loss):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        preds = model(X_test.to(device)).argmax(dim=1).cpu().numpy()
    test_acc = accuracy_score(y_test.numpy(), preds)
    test_loss = None  # not tracked separately

    plot_path = os.path.join(plots_dir, f"iris_pytorch_confusion_{timestamp}.png")
    ConfusionMatrixDisplay.from_predictions(y_test.numpy(), preds)
    plt.title(f"Confusion Matrix: Iris (PyTorch, depth={depth}, dropout={dropout})")
    plt.savefig(plot_path)
    plt.close()

    model_path = os.path.join(models_dir, f"iris_pytorch_model_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)

    save_log_and_plot(
        dataset="iris",
        framework="pytorch",
        accuracy=test_acc,
        loss=test_loss,
        epochs=epochs,
        batch_size=batch_size,
        dropout=dropout,
        depth=depth,
        plot_path=plot_path,
        logs_dir=logs_dir,
    )

    return {
        "framework": "pytorch",
        "dataset": "iris",
        "accuracy": float(test_acc),
        "loss": test_loss,
        "epochs": epochs,
        "batch_size": batch_size,
        "dropout": dropout,
        "depth": depth,
        "model_path": model_path,
        "confusion_matrix_path": plot_path,
        "timestamp": timestamp,
    }


# ============================================================
# Dispatcher & CLI
# ============================================================
def run_pytorch_demo(
    dataset="imdb",
    epochs=3,
    batch_size=64,
    depth=1,
    dropout=0.0,
    output_dir="artifacts",
):
    if dataset == "mnist":
        return run_mnist_demo_pytorch(
            dataset=dataset,
            epochs=epochs,
            batch_size=batch_size,
            depth=depth,
            dropout=dropout,
            output_dir=output_dir,
        )

    elif dataset == "imdb":
        return run_imdb_demo_pytorch(
            dataset=dataset,
            epochs=epochs,
            batch_size=batch_size,
            depth=depth,
            dropout=dropout,
            output_dir=output_dir,
        )

    elif dataset == "iris":
        return run_iris_demo_pytorch(
            dataset=dataset,
            epochs=epochs,
            batch_size=batch_size,
            depth=depth,
            dropout=dropout,
            output_dir=output_dir,
        )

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
        dropout=args.dropout,
    )