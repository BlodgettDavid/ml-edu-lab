# src/visualize/app.py

import sys 
import os

# Ensure project root is on the Python path 
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")) 
if ROOT_DIR not in sys.path: sys.path.append(ROOT_DIR)

# central TF log suppression
import src.config

import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.data_loaders.iris_loader import load_iris_dataset
from src.data_loaders.mnist_loader import load_mnist_dataset
from src.data_loaders.imdb_loader import load_imdb_dataset

from src.data_loaders.imdb_full_loader import load_imdb_full


def explore_imdb():
    st.subheader("IMDB Movie Reviews Dataset")

    # Load dataset using your new full loader
    (X_train, y_train), (X_test, y_test), word_index = load_imdb_full()

    st.write("### Training set size")
    st.write(f"Reviews: {len(X_train)}, Labels: {len(y_train)}")

    st.write("### Test set size")
    st.write(f"Reviews: {len(X_test)}, Labels: {len(y_test)}")

    # Class distribution
    st.write("### Sentiment distribution (training set)")
    class_counts = pd.Series(y_train).value_counts().sort_index()
    class_counts.index = ["Negative (0)", "Positive (1)"]
    st.bar_chart(class_counts)

    # -----------------------------
    # Correct Keras IMDB decoding
    # -----------------------------

    # Keras reserves:
    # 0 = <PAD>, 1 = <START>, 2 = <UNK>, 3 = <UNUSED>
    # So we must shift the word index by +3
    word_index = {k: (v + 3) for k, v in word_index.items()}
    word_index["<PAD>"] = 0
    word_index["<START>"] = 1
    word_index["<UNK>"] = 2
    word_index["<UNUSED>"] = 3

    reverse_word_index = {value: key for key, value in word_index.items()}


    def decode_review(encoded_review):
        cleaned = [t for t in encoded_review if t not in (0, 1)]  # remove PAD (0) and START (1)
        return " ".join(reverse_word_index.get(i, "?") for i in cleaned)

    # -----------------------------
    # Show sample decoded reviews
    # -----------------------------
    st.write("### Sample decoded reviews")

    num_samples = st.slider("Number of reviews to display", 1, 5, 2)

    st.info(
    "<UNK> indicates a word that was not in the model’s 20,000‑word vocabulary.",
    icon="ℹ️"
    )

    for i in range(num_samples):
        st.write(f"**Review {i+1} — Label: {y_train[i]}**")

        # Show the *end* of the review (actual text), not the padded front
        decoded = decode_review(X_train[i][-200:])

        st.write(decoded)
        st.write("---")

def explore_iris():
    st.subheader("Iris Dataset")

    # Load dataset using your existing loader
    X, y, feature_names, target_names = load_iris_dataset()

    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    df["species"] = df["target"].apply(lambda i: target_names[i])

    st.write("### Preview of the dataset")
    st.dataframe(df.head())

    st.write("### Summary statistics")
    st.dataframe(df.describe())

    st.write("### Class distribution")
    st.bar_chart(df["species"].value_counts())

    st.write("### Pairplot")
    fig = sns.pairplot(df, hue="species", diag_kind="hist")
    st.pyplot(fig)


def explore_mnist():
    st.subheader("MNIST Dataset")

    # Load dataset
    (X_train, y_train), (X_test, y_test) = load_mnist_dataset()

    st.write("### Training set shape")
    st.write(f"Images: {X_train.shape}, Labels: {y_train.shape}")

    st.write("### Test set shape")
    st.write(f"Images: {X_test.shape}, Labels: {y_test.shape}")

    # Class distribution
    st.write("### Class distribution (training set)")
    class_counts = pd.Series(y_train).value_counts().sort_index()
    st.bar_chart(class_counts)

    # Sample images
    st.write("### Sample digits")
    num_samples = st.slider("Number of samples to display", 5, 25, 10)

    fig, axes = plt.subplots(1, num_samples, figsize=(num_samples * 2, 2))
    for i in range(num_samples):
        axes[i].imshow(X_train[i], cmap="gray")
        axes[i].axis("off")
        axes[i].set_title(str(y_train[i]))

    st.pyplot(fig)


def page_data_exploration():
    st.header("Data Exploration")

    st.subheader("Choose a dataset to explore")
    dataset_choice = st.selectbox(
        "Dataset",
        ["Iris (tabular)", "MNIST (images)", "IMDB (text)"]
    )

    if dataset_choice == "Iris (tabular)":
        explore_iris()
    elif dataset_choice == "MNIST (images)":
        explore_mnist()
    elif dataset_choice == "IMDB (text)":
        explore_imdb()


def page_train_model():
    st.header("Train a Model")
    st.write("Select dataset, framework, and hyperparameters.")

def page_evaluate_model():
    st.header("Evaluate Model")
    st.write("Load a saved model and view metrics.")

def page_inference():
    st.header("Run Inference")
    st.write("Upload data or enter values to get predictions.")

def page_dev_tests():
    st.header("Developer Smoke Tests")
    st.write("Run quick validation tests.")

def main():
    st.sidebar.title("ML Education Lab")
    page = st.sidebar.radio(
        "Choose a mode:",
        ["Data Exploration", "Train Model", "Evaluate Model", "Inference", "Developer Tests"]
    )

    if page == "Data Exploration":
        page_data_exploration()
    elif page == "Train Model":
        page_train_model()
    elif page == "Evaluate Model":
        page_evaluate_model()
    elif page == "Inference":
        page_inference()
    elif page == "Developer Tests":
        page_dev_tests()

if __name__ == "__main__":
    main()