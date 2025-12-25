from sklearn.datasets import load_iris
import pandas as pd
import os

def main():
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)

    # Load iris dataset as a DataFrame
    iris = load_iris(as_frame=True)
    df = iris.frame

    # Save to data/iris.csv
    output_path = os.path.join("data", "iris.csv")
    df.to_csv(output_path, index=False)
    print(f"✅ iris.csv saved to {output_path}")

if __name__ == "__main__":
    main()