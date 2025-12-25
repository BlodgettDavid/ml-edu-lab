from sklearn.model_selection import train_test_split
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def load_iris_dataset(test_size=0.2, random_state=42):
    from sklearn.datasets import load_iris
    iris = load_iris()
    X, y = iris.data, iris.target
    return train_test_split(X, y, test_size=test_size, random_state=random_state)