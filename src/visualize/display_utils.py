import streamlit as st

def display_results(result: dict):
    """
    Unified display function for evaluation results.
    Works for sklearn, TensorFlow, and PyTorch.
    """

    st.subheader("Model Evaluation Results")

    # -------------------------
    # Basic info
    # -------------------------
    st.write(f"**Framework:** {result['framework']}")
    st.write(f"**Dataset:** {result['dataset']}")
    st.write(f"**Accuracy:** {result['accuracy']:.4f}")
    st.write(f"**Timestamp:** {result['timestamp']}")

    # -------------------------
    # Prediction + Probability
    # -------------------------
    if "prediction" in result:
        st.write(f"**Sample Prediction:** {result['prediction']}")

    if result.get("probability") is not None:
        st.write(f"**Prediction Confidence:** {result['probability']:.4f}")

    st.markdown("---")

    # -------------------------
    # Metadata
    # -------------------------
    st.subheader("Training Metadata")

    st.write(f"**Epochs:** {result.get('epochs')}")
    st.write(f"**Batch Size:** {result.get('batch_size')}")
    st.write(f"**Model Depth:** {result.get('depth')}")
    st.write(f"**Dropout:** {result.get('dropout')}")

    st.markdown("---")

    # -------------------------
    # Confusion Matrix
    # -------------------------
    st.subheader("Confusion Matrix")
    st.image(result["confusion_matrix_path"])

    # -------------------------
    # Curves (MNIST only)
    # -------------------------
    if result.get("curves_path"):
        st.subheader("Training Curves")
        st.image(result["curves_path"])


def display_inference_results(result: dict):
    st.subheader("Inference Results")

    st.write(f"**Framework:** {result['framework']}")
    st.write(f"**Dataset:** {result['dataset']}")
    st.write(f"**Accuracy:** {result['accuracy']:.4f}")
    st.write(f"**Samples:** {result['num_samples']}")
    st.write(f"**Correct Predictions:** {result['num_correct']}")
    st.write(f"**Timestamp:** {result['timestamp']}")