import os
import pandas as pd
from datetime import datetime

def save_log(message, log_dir="logs", log_file="results.log"):
    """
    Save a log message to a file and print it to console.
    Uses UTF-8 encoding for cross-platform compatibility.
    """
    os.makedirs(log_dir, exist_ok=True)
    entry = f"[{datetime.now()}] {message}"
    with open(os.path.join(log_dir, log_file), "a", encoding="utf-8") as f:
        f.write(entry + "\n")
    print(entry)


def load_csv_dataset(path):
    """
    Load a CSV dataset into a pandas DataFrame.
    
    Args:
        path (str): Path to the CSV file.
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    return pd.read_csv(path)