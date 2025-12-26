# src/visualize/app.py

import streamlit as st

def page_data_exploration():
    st.header("Data Exploration")
    st.write("Explore Iris, MNIST, and IMDB datasets here.")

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