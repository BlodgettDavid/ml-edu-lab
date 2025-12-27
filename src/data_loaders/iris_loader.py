# src/data_loaders/iris_loader.py

import os
# central TF log suppression
import src.config

def load_iris_dataset():
    from sklearn.datasets import load_iris
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    return X, y, feature_names, target_names